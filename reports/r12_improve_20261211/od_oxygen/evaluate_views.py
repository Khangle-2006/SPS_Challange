"""Evaluate the OD oxygen branch on eight matched views and two C3 tracking choices."""

import argparse
import csv
import subprocess
import tempfile
from contextlib import closing
from pathlib import Path

from reader import estimate, load_assets, module

HERE = Path(__file__).resolve().parent
REPORTS = HERE.parents[1]


def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    assets = load_assets(REPORTS)
    frozen = module(
        "r2", REPORTS / "r23_two_routes_followup_20261205/round2/predict_video.py"
    )
    with tempfile.TemporaryDirectory(dir=args.output.parent) as work:
        traces = Path(work) / "traces"
        subprocess.run(
            [
                str(REPORTS.parent / ".venv/frontend/bin/python"),
                str(HERE / "simulate_views.py"),
                "--video",
                str(args.video),
                "--distractor",
                str(args.distractor),
                "--output",
                str(traces),
            ],
            check=True,
        )
        predictions = {}
        for tag in ["native", "C1", "C2", "C3", "C3_seed", "C4", "C5", "C6", "C7"]:
            with closing(
                frozen.saved_od_samples(traces / (tag + ".jsonl.gz"))
            ) as samples:
                result = estimate(samples, assets, tag.split("_")[0], args.activity)
            if result is None:
                raise ValueError(
                    f"{tag} has no supported endpoint at or after 10 seconds."
                )
            predictions[tag] = result

        rows = []
        for tag, result in predictions.items():
            if tag == "C3_seed":
                continue
            updated = predictions["C3_seed"] if tag == "C3" else result
            rows.append(
                {
                    "condition": tag,
                    "base": result["base"],
                    "candidate": updated["estimate"],
                    "end_s": updated["end_s"],
                }
            )
        path = Path(work) / "scores.csv"
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        if args.output.exists():
            raise FileExistsError(args.output)
        path.rename(args.output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--video", type=Path, required=True)
    cli.add_argument("--distractor", type=Path, required=True)
    cli.add_argument(
        "--activity", choices=["Resting", "Task", "Walking"], required=True
    )
    cli.add_argument("--output", type=Path, required=True)
    run(cli.parse_args())
