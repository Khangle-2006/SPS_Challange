"""Run P4m and the frozen MCD oxygen correction on one research video."""

import argparse
import csv
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import oxygen_restoration as ox


def main(args):
    video = args.video.resolve(strict=True)
    release = args.release.resolve(strict=True)
    source = args.round2.resolve(strict=True)
    spec = importlib.util.spec_from_file_location("r2_frozen", source)
    r2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(r2)
    target = args.output.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(target)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix="mcd-r2-") as tmp:
        stage = Path(tmp) / "payload"
        stage.mkdir()
        if args.round1_dir:
            if args.fold is not None or args.clock:
                raise ValueError("Existing HR cache fixes the fold and clock")
            root = args.round1_dir.resolve(strict=True)
        else:
            root = stage / "round1"
            cmd = [
                sys.executable,
                str(release / "predict_public.py"),
                "--dataset",
                "MCD",
                "--video",
                str(video),
                "--output",
                str(root),
            ]
            if args.clock:
                cmd.extend(["--clock", str(args.clock.resolve(strict=True))])
            if args.fold is not None:
                cmd.extend(["--fold", str(args.fold)])
            subprocess.run(cmd, check=True)
        sha = r2.digest(video)
        # The original reader checks video hash, dataset and P4m receipt and preserves abstentions.
        output = r2.public_outputs(root, "MCD", sha)
        t, rgb, v = r2.public_colors(root)
        params = ox.load()
        for row in output:
            row["uncorrected_spo2_pct"] = row["spo2_pct"]
            row["spo2_pct"], supported = ox.predict_window(params, t, rgb, v, row["end_s"])
            if supported != row["oxygen_optical_support"]:
                raise ValueError("The oxygen models disagree on available optical support.")
        meta = {
            "dataset": "MCD",
            "video_sha256": sha,
            "hr_model": "Round 1 six-source P4m",
            "oxygen_model": "MCD optical ridge with paired color correction",
            "windows": len(output),
            "recording_median_spo2_pct": float(np.median([r["spo2_pct"] for r in output]))
            if output
            else None,
            "outputs": output,
        }
        (stage / "result.json").write_text(json.dumps(meta, indent=2, allow_nan=False))
        with (stage / "processed_output.csv").open("w", newline="") as f:
            w = csv.DictWriter(
                f,
                fieldnames=[
                    "start_s",
                    "end_s",
                    "hr_bpm",
                    "hr_abstain",
                    "spo2_pct",
                    "oxygen_optical_support",
                    "uncorrected_spo2_pct",
                ],
            )
            w.writeheader()
            w.writerows(output)
        if target.exists():
            raise FileExistsError(target)
        stage.rename(target)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    for name in ["video", "release", "round2", "output"]:
        a.add_argument("--" + name, required=True, type=Path)
    a.add_argument("--clock", type=Path)
    a.add_argument("--fold", type=int, choices=range(5))
    a.add_argument("--round1-dir", type=Path)
    main(a.parse_args())
