"""Recorded Round 2 inference. Preserve the Round 1 HR and append independent SpO2."""
import argparse
import csv
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
REPORTS = STUDY.parent
DUAL = REPORTS / "od_dual_validation_20261130"
PUBLIC = REPORTS / "r2_two_routes_20261205"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run_round1(args, dest):
    release = args.release.resolve()
    common = ["--video", str(args.video.resolve()), "--output", str(dest)]
    if args.fold is not None:
        common.extend(["--fold", str(args.fold)])
    if args.dataset != "OD":
        cmd = [sys.executable, str(release / "predict_public.py"), "--dataset", args.dataset, *common]
        if args.clock:
            cmd.extend(["--clock", str(args.clock.resolve())])
        subprocess.run(cmd, check=True)
        return
    addon = DUAL / "pr/od_pr_addon.zip"
    if digest(addon) != read(DUAL / "pr/ADDON_CHECKS.json")["addon_sha256"]:
        raise ValueError("Frozen OD refinement package failed its checksum.")
    if args.source_bitrate is not None:
        common.extend(["--source-bitrate", str(args.source_bitrate)])
    with tempfile.TemporaryDirectory() as work, zipfile.ZipFile(addon) as bundle:
        for name in ("predict_od.py", "native_heads.py"):
            (Path(work) / name).write_bytes(bundle.read(name))
        subprocess.run([sys.executable, str(Path(work) / "predict_od.py"),
                        "--release", str(release), "--activity", args.activity, *common], check=True)


def public_colors(folder):
    with np.load(folder / "trace.npz", allow_pickle=False) as inp:
        times, valid, source_valid = inp["t"], inp["valid"], inp["source_valid"]
    crops = np.load(folder / "oval36.npy", mmap_mode="r", allow_pickle=False)
    if crops.shape != (len(times), 36, 36, 3):
        raise ValueError("Public ROI sequence and frame clock have different lengths.")
    times, first, indexes, counts = np.unique(times, return_index=True, return_inverse=True, return_counts=True)
    rgb = np.empty((len(times), 3))
    for start in range(0, len(times), 256):
        end = min(start + 256, len(times))
        stop = first[end] if end < len(times) else len(crops)
        frames = crops[first[start]:stop]
        if np.any(counts[start:end] != 1):
            merged = np.zeros((end-start, 36, 36, 3), dtype=np.float32)
            np.add.at(merged, indexes[first[start]:stop]-start, frames)
            frames = merged/counts[start:end,None,None,None]
        rgb[start:end] = frames.reshape(-1,6,6,6,6,3).mean((2,4),dtype=np.float32).astype(float).mean((1,2))
    valid = np.logical_and.reduceat(valid, first) & source_valid
    return times, rgb, valid


def public_outputs(folder, dataset, sha):
    head = read(folder / "result.json")
    front = read(folder / "frontend.json")
    if head["dataset"] != dataset or head["pipeline"] != "P4m R1" or front["source_sha256"] != sha:
        raise ValueError("Expected the Round 1 public P4m output for exactly this video and dataset.")
    inputs = load("r2_public_inputs", PUBLIC / "inputs.py")
    model = load("r2_public_oxygen", PUBLIC / "model.py")
    fitted = read(PUBLIC / "public_model.json")["deployment"]
    t, rgb, valid = public_colors(folder)
    output = []
    for row in head["windows"]:
        end = row["window_end_s"]
        feature = inputs.optical(t, rgb, valid, end)
        prediction = model.predict(fitted, pd.DataFrame([feature]))[0]
        output.append(dict(start_s=row["window_start_s"], end_s=end, hr_bpm=row["hr_bpm"],
                           hr_abstain=row["abstain"], spo2_pct=float(prediction),
                           oxygen_optical_support=bool(np.isfinite(feature["dc_rg"]))))
    return output


def od_oxygen(samples):
    import joblib
    sys.path.insert(0, str(DUAL / "o2"))
    sys.path.insert(0, str(STUDY / "od"))
    import o2
    from oxygen_reader import read as correct
    tail = load("r2_oxygen_tail", DUAL / "tail/run.py")
    confirmed = load("r2_prior_readout", REPORTS / "od_next_20261201/confirmed/readouts.py")
    context = load("r2_oxygen_legacy_context", REPORTS / "dev_followup_20261129/video_context/context.py")
    models = joblib.load(DUAL / "o2/portable.joblib")
    tails = joblib.load(DUAL / "tail/model.joblib")
    correction = read(STUDY / "od/od_oxygen_model.json")
    forest, impute, rates, threshold = models["legacy"][1]
    samples = iter(samples)
    rows = []
    updates = []
    first = None
    tick = 10
    for at, _, data in samples:
        rows.append((at, *data[:6]))
        while tick <= at:
            t, sites, _, face, oval, boxes, valid = map(np.asarray, zip(*(r for r in rows if r[0] <= tick)))
            horizon = "first" if tick == 10 else "last"
            features = o2.trace_features(t, boxes, oval, valid, tick)
            states, _ = o2.evaluate_matrix(models["extra"][horizon], features[None])
            n, risk = context.features(dict(t=t, boxes=boxes, rgb=np.repeat(oval[:,None],3,1),
                                face=valid, pixels=np.repeat(valid[:,None],3,1)), False)
            leaves = forest.apply(np.where(np.isfinite(risk), risk, impute)[None])[0]
            alert = n > 0 and np.mean([rate[key] for rate, key in zip(rates,leaves)]) > threshold
            start = states[0, o2.NAMES.index("states")] - 2*alert
            _, warning, value = tail.predict(tails[horizon], features[None], np.array([start]))
            if first is None:
                first = float(value[0])
            native = float(confirmed.oxygen_value(first, value[0], warning[0]))
            oxygen, adjusted = correct(correction, t, sites, face, tick, native, first)
            updates.append(dict(end_s=tick, spo2_pct=oxygen, oxygen_phase_applied=bool(adjusted)))
            tick += 5
            if tick > 30:
                return updates
    return updates


def saved_od_samples(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            at, size, sites, box, face, oval, obox, valid = json.loads(line)
            yield at, size, (np.asarray(sites,dtype=np.float32), np.asarray(box,dtype=float), face,
                             np.asarray(oval,dtype=float), np.asarray(obox,dtype=float), valid)


def assemble(args, output):
    output.mkdir()
    folder = args.round1_dir if args.round1_dir else output / "round1"
    if not args.round1_dir:
        run_round1(args, folder)
    source_sha = digest(args.video)
    if args.dataset == "OD":
        r1 = read(folder / "od_refined.json")
        if r1["video_sha256"] != source_sha or (args.activity and args.activity != r1["activity"]):
            raise ValueError("OD refinement receipt does not match the input video/activity.")
        if r1["abstain"] != (r1["correlated_family_guard"] is None):
            raise ValueError("Inconsistent Round 1 OD guard and abstention flag.")
        with tempfile.TemporaryDirectory() as work:
            features = Path(work) / "oxygen_features.jsonl.gz"
            executable = args.frontend_python or args.release / ".venv/frontend/bin/python"
            subprocess.run([str(executable), str(DUAL / "demo/frontend.py"), str(args.video),
                            "--output", str(features)], check=True)
            source = saved_od_samples(features)
            try:
                updates = od_oxygen(source)
            finally:
                source.close()
        rows = [dict(hr_bpm=r1["correlated_family_guard"], hr_abstain=r1["abstain"],
                     oxygen_end_s=updates[-1]["end_s"] if updates else None,
                     spo2_pct=updates[-1]["spo2_pct"] if updates else None)]
        metadata = dict(hr_model="OD joint + correlated_family_guard", hr_unit="recording",
                        oxygen_model="OD gated + conservative_phase", oxygen_updates=updates)
    else:
        rows = public_outputs(folder, args.dataset, source_sha)
        median = float(np.median([r["spo2_pct"] for r in rows])) if rows else None
        metadata = dict(hr_model="Round 1 six-source P4m", hr_unit="window",
                        oxygen_model="public optical ridge", recording_median_spo2_pct=median)
    final_r1 = args.round1_dir if args.round1_dir else args.output / "round1"
    result = dict(dataset=args.dataset, video_sha256=source_sha, round1_dir=str(final_r1.resolve()),
                  **metadata, outputs=rows)
    (output / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    with (output / "processed_output.csv").open("w", encoding="utf-8", newline="") as stream:
        keys = list(rows[0]) if rows else ["start_s","end_s","hr_bpm","hr_abstain","spo2_pct","oxygen_optical_support"]
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def predict(args):
    target = args.output.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(f"Choose a new output directory: {target}")
    with tempfile.TemporaryDirectory(prefix=f".{target.name}-", dir=target.parent) as stage:
        payload = Path(stage) / "complete"
        assemble(args, payload)
        if target.exists():
            raise FileExistsError(f"Another run created the output directory: {target}")
        payload.rename(target)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--video", required=True, type=Path)
    cli.add_argument("--dataset", required=True, choices=["OD","MCD","UBFC2"])
    cli.add_argument("--output", required=True, type=Path, help="New directory for this inference")
    cli.add_argument("--release", type=Path, default=REPORTS.parent)
    cli.add_argument("--frontend-python", type=Path, help="Override the OD oxygen Face Mesh interpreter")
    cli.add_argument("--activity", choices=["Resting","Task","Walking"], help="OD capture activity")
    cli.add_argument("--source-bitrate", type=float, help="Original OD capture bitrate, bits/s")
    cli.add_argument("--clock", type=Path, help="Source-bound R1 public acquisition-clock NPZ")
    cli.add_argument("--fold", type=int, choices=range(5), help="R1 checkpoint fold; omit for unseen subjects")
    cli.add_argument("--round1-dir", type=Path, help="Reuse a completed raw Round 1 run for this exact input")
    args = cli.parse_args()
    if args.dataset == "OD" and not args.activity and not args.round1_dir:
        cli.error("New OD runs require --activity.")
    if args.dataset != "OD" and (args.source_bitrate is not None or args.activity):
        cli.error("--activity and --source-bitrate apply to OD.")
    if args.dataset == "OD" and args.clock:
        cli.error("--clock applies to the public branch.")
    if args.round1_dir and (args.fold is not None or args.clock or args.source_bitrate is not None):
        cli.error("A completed Round 1 run already fixes its fold, clock and source bitrate.")
    if not args.video.is_file():
        cli.error("Input video is missing.")
    predict(args)
