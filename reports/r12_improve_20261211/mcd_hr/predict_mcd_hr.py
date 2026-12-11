"""Run frozen MCD research HR from a video or reuse its verified public Round-1 run."""

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
from blind_router import predict_blind
from reader import predict
from runtime_features import segments
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def target_files(run):
    files = [
        "request.json",
        "frontend.json",
        "trace.npz",
        "crop72.npy",
        "oval36.npy",
        "pulse_waves.npz",
        "result.json",
        "processed_output.csv",
    ]
    if (run / "spectra.npz").is_file():
        files.append("spectra.npz")
    return files


def from_round1(
    video,
    run,
    release,
    condition,
    outputs,
    allow_simulation=False,
    short_mask="frozen",
    target_box=None,
):
    req = json.loads((run / "request.json").read_text())
    front = json.loads((run / "frontend.json").read_text())
    result = json.loads((run / "result.json").read_text())
    if not (
        req["dataset"] == result["dataset"] == "MCD"
        and result["pipeline"] == "P4m R1"
        and req["fold"] is None
        and result["fold"] is None
    ):
        raise ValueError("Expected MCD deployment-mode Round-1 results.")
    if result["reader_sha256"] != sha(release / "models/public_p4m_r1.json"):
        raise ValueError("The cached Round-1 reader differs from the provided release.")
    if front["source_sha256"] != sha(video):
        raise ValueError("Cached Round-1 run is for a different source video.")
    if target_box is not None or condition == "C3" or "target_box" in req:
        if target_box is None:
            raise ValueError("Provide the initial target box for C3 / seeded caches.")
        box = list(map(float, target_box))
        if (
            front.get("target_box") != box
            or req.get("target_box") != box
            or front.get("guard_sha256") != sha(release / "runtime/frontend_guard_v2.py")
        ):
            raise ValueError(
                "The cache target seed or original C3 guard differs from the requested target."
            )
        receipt_file = run / "target_receipt.json"
        if not receipt_file.is_file():
            raise ValueError("The seeded cache has no tracking receipt.")
        if json.loads(receipt_file.read_text()) != {
            name: sha(run / name) for name in target_files(run)
        }:
            raise ValueError("The tracking or pulse files differ from their seeded-run receipt.")
    if front.get("simulated_condition") is not None and not allow_simulation:
        raise ValueError("Use raw Round-1 runs only at the public entry point.")
    if (
        condition == "C1"
        and not allow_simulation
        and "enhanced copy" not in front.get("frontend", "")
    ):
        raise ValueError(
            "For known C1, reuse an aided-face run or supply the source video for a new run."
        )
    sys.path.insert(0, str(release / "runtime"))
    from public_core import spectrum

    rows = result["windows"]
    select = [i for i, r in enumerate(rows) if not r["abstain"]]
    pred = []
    mode = condition
    fallback_rows = 0
    if select:
        start = np.array([rows[i]["window_start_s"] for i in select])
        base = np.array([rows[i]["hr_bpm"] for i in select])
        with np.load(run / "pulse_waves.npz") as wave:
            spectra = np.asarray(
                [[spectrum(a) for a in wave["window_" + str(i)][1:]] for i in select]
            )
        log = np.log(spectra.astype(float) + 1e-30)
        z = (log - log.mean(2, keepdims=True)) / log.std(2, keepdims=True)
        with np.load(run / "spectra.npz") as saved:
            rebuilt = np.concatenate([z[:, :3], z[:, 3:].mean(1, keepdims=True)], axis=1).transpose(
                1, 0, 2
            )
            if not np.array_equal(start, saved["start"]) or not np.allclose(
                rebuilt, saved["Z"], rtol=0, atol=2e-6
            ):
                raise ValueError("Raw pulse spectra disagree with the original P4m run.")
        with threadpool_limits(limits=1):
            if condition == "auto":
                bundle = joblib.load(HERE / "deployment_blind.joblib")
                pred, mode = predict_blind(bundle, start, base, spectra, standardized=False)
            else:
                bundle = joblib.load(HERE / "deployment_reader.joblib")
                roi = None
                if condition == "C1":
                    crop = np.load(run / "oval36.npy", mmap_mode="r")
                    cells = crop.reshape(len(crop), 6, 6, 6, 6, 3)
                    with np.load(run / "trace.npz") as trace:
                        roi = {
                            "t": trace["t"],
                            "valid": trace["valid"],
                            "box": trace["boxes"],
                            "blk": cells.mean((2, 4), dtype=np.float32),
                            "fill": (cells.max(-1) > 0).sum((2, 4)),
                        }
                pred = predict(bundle, start, base, spectra, condition=condition, roi=roi)
            if short_mask == "baseline" and mode == "C7":
                for indices in segments(start):
                    if len(indices) <= 3:
                        pred[indices] = base[indices]
                        fallback_rows += len(indices)
    lookup = dict(zip(select, map(float, pred)))
    combined = [
        {
            "window_start_s": row["window_start_s"],
            "window_end_s": row["window_end_s"],
            "baseline_bpm": row["hr_bpm"],
            "hr_bpm": lookup.get(i),
            "abstain": row["abstain"],
            "reason": row["reason"],
        }
        for i, row in enumerate(rows)
    ]
    with (outputs / "processed_output.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "window_start_s",
                "window_end_s",
                "baseline_bpm",
                "hr_bpm",
                "abstain",
                "reason",
            ],
        )
        writer.writeheader()
        writer.writerows(combined)
    receipt = {
        "source_sha256": front["source_sha256"],
        "baseline_reader_sha256": result["reader_sha256"],
        "condition_option": condition,
        "observed_route": mode,
        "planned": len(rows),
        "scored": len(pred),
        "candidate_sha256": sha(
            HERE
            / ("deployment_blind.joblib" if condition == "auto" else "deployment_reader.joblib")
        ),
        "input_frame_clock": front["clock"],
        "offline": True,
        "short_mask_policy": short_mask,
        "short_mask_fallback_rows": fallback_rows,
        "target_box": target_box,
    }
    (outputs / "result.json").write_text(json.dumps(receipt, indent=2))
    return combined, receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument(
        "--release",
        default=HERE.parents[2],
        type=Path,
        help="Round-1 release with bootstrapped CPU environments and assets.",
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--reuse-round1", type=Path, help="Completed, source-matched MCD deployment run."
    )
    parser.add_argument(
        "--clock",
        type=Path,
        help="Optional source-bound acquisition clock passed to Round 1 for a new run.",
    )
    parser.add_argument(
        "--condition",
        choices=["auto", "native", "C1", "C2", "C3", "C4", "C5", "C6", "C7"],
        default="auto",
    )
    parser.add_argument(
        "--target-box",
        type=float,
        nargs=4,
        metavar=("X0", "Y0", "X1", "Y1"),
        help="Initial face of the person being measured, in displayed video pixels.",
    )
    parser.add_argument(
        "--short-mask-policy",
        choices=["frozen", "baseline"],
        default="frozen",
        help="Optional development safeguard: retain P4m for mask-tagged stretches of at most three valid windows.",
    )
    a = parser.parse_args()
    if a.output.exists():
        parser.error("Output directory must be new.")
    if a.condition == "C3" and a.target_box is None:
        parser.error("C3 requires --target-box.")
    if a.target_box is not None and a.condition not in ("auto", "C3"):
        parser.error("A target box is supported with auto or C3.")
    if a.clock and a.reuse_round1:
        parser.error("Clock already comes from the reused run.")
    if not a.video.is_file() or not (a.release / "predict_public.py").is_file():
        parser.error("Video or Round-1 release missing.")
    a.output.mkdir(parents=True)
    run = a.reuse_round1 or a.output / "round1"
    if a.reuse_round1 is None:
        if a.condition == "C1" or a.target_box is not None:
            from run_dim_round1 import run as run_dim

            run_dim(a.video, run, a.release, a.clock, a.target_box)
        else:
            cmd = [
                sys.executable,
                str(a.release / "predict_public.py"),
                "--dataset",
                "MCD",
                "--video",
                str(a.video),
                "--output",
                str(run),
            ]
            if a.clock:
                cmd += ["--clock", str(a.clock)]
            subprocess.run(cmd, check=True)
    _, receipt = from_round1(
        a.video,
        run,
        a.release,
        a.condition,
        a.output,
        short_mask=a.short_mask_policy,
        target_box=a.target_box,
    )
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
