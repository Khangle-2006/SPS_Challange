"""Run one recorded MCD video with the same six-source pulse readout in Rounds 1 and 2."""

import argparse
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(args):
    input_video = args.video.resolve(strict=True)
    release = args.release.resolve(strict=True)
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    if args.reuse_round1 and args.clock:
        raise ValueError("A source-matched cache already fixes the acquisition clock.")
    with tempfile.TemporaryDirectory(dir=output.parent, prefix="mcd-r12-") as tmp:
        stage = Path(tmp) / "payload"
        stage.mkdir()
        hr = stage / "pulse"
        hrcmd = [
            sys.executable,
            str(HERE / "mcd_hr/predict_mcd_hr.py"),
            "--video",
            str(input_video),
            "--release",
            str(release),
            "--output",
            str(hr),
            "--condition",
            args.condition,
        ]
        if args.target_box is not None:
            hrcmd.extend(["--target-box", *map(str, args.target_box)])
        if args.short_mask_policy != "frozen":
            hrcmd += ["--short-mask-policy", args.short_mask_policy]
        if args.reuse_round1:
            hrcmd += ["--reuse-round1", str(args.reuse_round1.resolve(strict=True))]
        elif args.clock:
            hrcmd += ["--clock", str(args.clock.resolve(strict=True))]
        subprocess.run(hrcmd, check=True)
        proof = json.loads((hr / "result.json").read_bytes())
        with (hr / "processed_output.csv").open() as f:
            rows = [
                {
                    "start_s": float(r["window_start_s"]),
                    "end_s": float(r["window_end_s"]),
                    "hr_bpm": float(r["hr_bpm"]) if r["hr_bpm"] else None,
                    "hr_abstain": r["abstain"].lower() == "true",
                    "hr_baseline_bpm": float(r["baseline_bpm"]) if r["baseline_bpm"] else None,
                }
                for r in csv.DictReader(f)
            ]
        for row in rows:
            if row["hr_abstain"] != (row["hr_bpm"] is None):
                raise ValueError("Pulse result and abstention flag disagree.")
        meta = {
            "round": args.round,
            "dataset": "MCD",
            "video_sha256": proof["source_sha256"],
            "scheduled_windows": len(rows),
            "condition": args.condition,
            "hr_route": proof["observed_route"],
        }
        if args.target_box is not None:
            meta["initial_target_box"] = args.target_box
        meta["short_mask_policy"] = proof.get("short_mask_policy", "frozen")
        if args.round == 2:
            folder = stage / "oxygen"
            root = args.reuse_round1.resolve() if args.reuse_round1 else hr / "round1"
            subprocess.run(
                [
                    sys.executable,
                    str(HERE / "mcd_oxygen/predict_mcd.py"),
                    "--video",
                    str(input_video),
                    "--release",
                    str(release),
                    "--round1-dir",
                    str(root),
                    "--round2",
                    str(
                        args.reports.resolve()
                        / "r23_two_routes_followup_20261205/round2/predict_video.py"
                    ),
                    "--output",
                    str(folder),
                ],
                check=True,
            )
            data = json.loads((folder / "result.json").read_bytes())
            if data["video_sha256"] != proof["source_sha256"] or len(data["outputs"]) != len(rows):
                raise ValueError("Oxygen receipt and pulse receipt disagree.")
            for row, oxygen in zip(rows, data["outputs"]):
                if (row["start_s"], row["end_s"], row["hr_abstain"]) != (
                    oxygen["start_s"],
                    oxygen["end_s"],
                    oxygen["hr_abstain"],
                ):
                    raise ValueError("Oxygen and pulse window clocks disagree.")
                row.update(
                    spo2_pct=oxygen["spo2_pct"],
                    spo2_baseline_pct=oxygen["uncorrected_spo2_pct"],
                    oxygen_optical_support=oxygen["oxygen_optical_support"],
                )
            meta["visit_median_spo2_pct"] = data["recording_median_spo2_pct"]
        (stage / "result.json").write_text(
            json.dumps({**meta, "windows": rows}, indent=2, allow_nan=False)
        )
        fields = ["start_s", "end_s", "hr_bpm", "hr_abstain", "hr_baseline_bpm"]
        if args.round == 2:
            fields += ["spo2_pct", "spo2_baseline_pct", "oxygen_optical_support"]
        with (stage / "processed_output.csv").open("w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=fields)
            wr.writeheader()
            wr.writerows(rows)
        if output.exists():
            raise FileExistsError(output)
        stage.rename(output)
    print(json.dumps(meta, allow_nan=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ["video", "output"]:
        cli.add_argument("--" + name, required=True, type=Path)
    cli.add_argument(
        "--release",
        type=Path,
        default=HERE.parents[1],
        help="Repository root containing the bootstrapped P4m environments.",
    )
    cli.add_argument(
        "--reports",
        type=Path,
        default=HERE.parent,
        help="Directory containing the released Round 2 oxygen code.",
    )
    cli.add_argument(
        "--reuse-round1",
        type=Path,
        help="Reuse the source-matched P4m deployment folder from a previous run (pulse/round1).",
    )
    cli.add_argument(
        "--clock", type=Path, help="Optional acquisition clock NPZ bound to the input video."
    )
    cli.add_argument("--round", type=int, choices=[1, 2], default=2)
    cli.add_argument(
        "--condition",
        choices=["auto", "native", "C1", "C2", "C3", "C4", "C5", "C6", "C7"],
        default="auto",
        help="Use a known condition on an already recorded video, or auto for spectral routing.",
    )
    cli.add_argument(
        "--target-box",
        nargs=4,
        type=int,
        metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
        help="Initial region of the designated face, in displayed input pixels. Required for C3.",
    )
    cli.add_argument("--short-mask-policy", choices=["frozen", "baseline"], default="frozen")
    args = cli.parse_args()
    if args.condition == "C3" and args.target_box is None:
        cli.error("C3 requires the initial box of the designated face.")
    if args.target_box is not None and args.condition not in ("C3", "auto"):
        cli.error("Use the initial target box with C3 or auto.")
    run(args)
