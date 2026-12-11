"""Run one recorded OD video through the research HR branch and (Round 2) oxygen branch."""

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from reader import estimate, load_assets, module

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run(args):
    video = args.video.resolve(strict=True)
    release = args.release.resolve(strict=True)
    reports = args.reports.resolve(strict=True)
    source_sha = digest(video)
    out = args.output.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    if bool(args.seed_box) != (args.condition == "C3"):
        raise ValueError("Specify --seed-box x0 y0 x1 y1 for C3, in displayed frame pixels.")
    if args.reuse_round1 and (args.source_bitrate is not None or args.source_capture_json):
        raise ValueError("A reused Round 1 cache already has fixed capture metadata.")
    capture = read(args.source_capture_json) if args.source_capture_json else None
    hr_reader = args.hr_reader.resolve(strict=True)
    frozen = module(
        "frozen_cli", reports / "r23_two_routes_followup_20261205/round2/predict_video.py"
    )
    with tempfile.TemporaryDirectory(dir=out.parent, prefix="od-r12-") as tmp:
        stage = Path(tmp) / "payload"
        stage.mkdir()
        root = args.reuse_round1.resolve(strict=True) if args.reuse_round1 else stage / "round1"
        if not args.reuse_round1:
            source_tools = module(
                "od_experiment_frontend", hr_reader.with_name("condition_round1.py")
            )
            if args.condition in ("C1", "C7"):
                source_tools.run(
                    video,
                    release,
                    root,
                    args.activity,
                    args.source_bitrate,
                    None,
                    args.condition,
                    source_capture=capture,
                )
            else:
                cmd = [
                    sys.executable,
                    str(release / "predict.py"),
                    "--video",
                    str(video),
                    "--activity",
                    args.activity,
                    "--output",
                    str(root),
                ]
                bitrate = args.source_bitrate
                if capture is not None:
                    capture = source_tools.capture_header(video, bitrate, capture)
                    bitrate = capture["source_bitrate"]
                if bitrate is not None:
                    cmd += ["--source-bitrate", str(bitrate)]
                if args.seed_box:
                    cmd += ["--frontend", "guarded", "--seed-box", *map(str, args.seed_box)]
                subprocess.run(cmd, check=True)
                if capture is not None:
                    front = read(root / "frontend.json")
                    front["received_stream"] = {k: front[k] for k in capture if k in front}
                    front.update(capture)
                    front["capture_class_low"] = bitrate < 4e6
                    (root / "frontend.json").write_text(json.dumps(front, indent=2))
                    subprocess.run(
                        [
                            str(release / ".venv/core/bin/python"),
                            str(release / "runtime/joint_core.py"),
                            str(root),
                        ],
                        check=True,
                    )
            pr = reports / "od_dual_validation_20261130/pr"
            addon = pr / "od_pr_addon.zip"
            if digest(addon) != read(pr / "ADDON_CHECKS.json")["addon_sha256"]:
                raise ValueError("Round 1 add-on checksum mismatch.")
            with zipfile.ZipFile(addon) as bundle:
                for name in ["predict_od.py", "native_heads.py"]:
                    (Path(tmp) / name).write_bytes(bundle.read(name))
            subprocess.run(
                [
                    str(release / ".venv/core/bin/python"),
                    str(Path(tmp) / "predict_od.py"),
                    "--release",
                    str(release),
                    "--stage",
                    "core",
                    "--output",
                    str(root),
                ],
                check=True,
            )
        receipt = read(root / "od_refined.json")
        if receipt["video_sha256"] != source_sha or receipt["activity"] != args.activity:
            raise ValueError("Cached OD source video or activity mismatch.")
        req = read(root / "request.json")
        expected_front = (
            "condition_" + args.condition.lower()
            if args.condition in ("C1", "C7")
            else ("guarded" if args.seed_box else "reference")
        )
        if req.get("fold") is not None or req.get("frontend") != expected_front:
            raise ValueError(
                "Expected a deployment-mode Round 1 cache with the tracker selected for this condition."
            )
        if req.get("seed_box") != args.seed_box:
            raise ValueError("Cached OD target box mismatch.")
        raw = subprocess.check_output(
            [sys.executable, str(hr_reader), "--run", str(root), "--release", str(release)],
            text=True,
        )
        hr = json.loads(raw)
        if hr["abstain"] != receipt["abstain"]:
            raise ValueError("HR coverage mismatch.")
        record = {
            "hr_bpm": hr["hr_bpm"],
            "hr_abstain": hr["abstain"],
            "hr_baseline_bpm": receipt["correlated_family_guard"],
        }
        if args.round == 2:
            trace = Path(tmp) / "oxygen.jsonl.gz"
            cmd = [
                str(release / ".venv/frontend/bin/python"),
                str(HERE / "video_front.py"),
                "--video",
                str(video),
                "--reports",
                str(reports),
                "--condition",
                args.condition,
                "--output",
                str(trace),
            ]
            if args.seed_box:
                cmd += ["--seed-box", *map(str, args.seed_box)]
            subprocess.run(cmd, check=True)
            samples = frozen.saved_od_samples(trace)
            try:
                oxygen = estimate(samples, load_assets(reports), args.condition, args.activity)
            finally:
                samples.close()
            record.update(
                spo2_pct=oxygen["estimate"] if oxygen else None,
                oxygen_end_s=oxygen["end_s"] if oxygen else None,
                spo2_baseline_pct=oxygen["base"] if oxygen else None,
            )
        result = dict(
            round=args.round,
            dataset="OD",
            video_sha256=source_sha,
            condition=args.condition,
            activity=args.activity,
            seed_box=args.seed_box,
            output=record,
        )
        (stage / "result.json").write_text(json.dumps(result, allow_nan=False, indent=2))
        with (stage / "processed_output.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=record)
            writer.writeheader()
            writer.writerow(record)
        if out.exists():
            raise FileExistsError(out)
        stage.rename(out)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ["video", "output"]:
        cli.add_argument("--" + name, required=True, type=Path)
    cli.add_argument(
        "--release",
        type=Path,
        default=HERE.parents[2],
        help="Root of the bootstrapped video release.",
    )
    cli.add_argument(
        "--reports",
        type=Path,
        default=HERE.parents[1],
        help="Directory containing the released OD readers.",
    )
    cli.add_argument("--hr-reader", type=Path, default=HERE.parent / "od_hr/predict.py")
    cli.add_argument("--reuse-round1", type=Path)
    cli.add_argument("--round", type=int, choices=[1, 2], default=2)
    cli.add_argument("--activity", choices=["Resting", "Task", "Walking"], required=True)
    cli.add_argument(
        "--condition",
        choices=["native", "C1", "C2", "C3", "C4", "C5", "C6", "C7", "unknown"],
        default="native",
        help="Condition already present in the input video.",
    )
    cli.add_argument(
        "--seed-box",
        nargs=4,
        type=float,
        metavar=("X0", "Y0", "X1", "Y1"),
        help="Required for C3. Initial target rectangle in display pixels.",
    )
    cli.add_argument("--source-bitrate", type=float)
    cli.add_argument(
        "--source-capture-json",
        type=Path,
        help="Optional original stream metadata for a transcoded input.",
    )
    run(cli.parse_args())
