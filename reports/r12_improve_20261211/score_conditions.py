"""Score the Round 1/2 native and C1-C7 paired predictions.

Supply --pairs with one row per observation. Required CSV columns:
dataset,parameter,cohort,unit,condition,person,recording,ref,base,candidate.
Use HR in bpm or SpO2 in percentage points. For a window-level observation,
also supply tick (the unique window start within that recording). Blank
predictions or references are omitted from both readers' metrics.

Alternatively --research-dir reads the five original prediction exports
from an authorized experiment directory. Only summary statistics are saved.
"""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from score_round1 import repeated_loa


GROUP = ["dataset", "parameter", "cohort", "unit", "condition"]
IDENTITY = ["person", "recording"]
VALUES = ["ref", "base", "candidate"]
CONDITIONS = {"native", *(f"C{i}" for i in range(1, 8))}


def research_pairs(root):
    """Map the archived reader names to the two columns in the release table."""
    od_hr = pd.read_csv(root / "od_hr/exposure_predictions.csv")
    od_hr["recording"] = od_hr["key"].str.removeprefix("BTC_")
    od_hr = od_hr.rename(columns={"truth": "ref", "pred": "base", "half": "candidate"})

    od_oxygen = pd.read_csv(root / "od_oxygen/hold_pairs.csv")
    # The archived condition field describes acquisition. The view is the test input.
    od_oxygen["condition"] = od_oxygen["view"]
    od_oxygen["ref"] = od_oxygen["reference"]

    mcd_hr = pd.read_csv(root / "mcd_hr/selected_predictions.csv").rename(
        columns={"rec": "recording", "truth": "ref", "baseline": "base", "selected": "candidate"}
    )
    mcd_oxygen = pd.read_csv(root / "mcd_oxygen/scores2_visits.csv").rename(
        columns={"frozen": "base", "blind_all": "candidate"}
    )
    expanded = pd.read_csv(root / "mcd_oxygen/c3_joint_visits.csv")
    if set(expanded["condition"]) != {"C3"} or len(expanded) != 12 or expanded["recording"].duplicated().any():
        raise ValueError("The expanded C3 export needs one row for each of the 12 visits.")
    original = mcd_oxygen[mcd_oxygen["condition"] == "C3"]
    overlap = original.merge(expanded, on=IDENTITY, validate="1:1")
    if len(overlap) != 3 or len(original) != 3:
        raise ValueError("The expanded C3 export must contain the three original visits.")
    for column in VALUES:
        np.testing.assert_allclose(overlap[column + "_x"], overlap[column + "_y"], rtol=0, atol=1e-8)
    mcd_oxygen = pd.concat([mcd_oxygen[mcd_oxygen["condition"] != "C3"], expanded])

    parts = []
    for data, dataset, parameter, cohort, unit in [
        (od_hr, "OD", "HR", "development", "video"),
        (od_oxygen, "OD", "SpO2", "historical holdout", "video"),
        (mcd_hr, "MCD", "HR", "five person folds", "10-s window"),
        (mcd_oxygen, "MCD", "SpO2", "five person folds", "visit"),
    ]:
        if set(data["condition"]) != CONDITIONS:
            raise ValueError(f"{dataset} {parameter} requires native and all seven conditions.")
        fields = ["condition", *IDENTITY, *VALUES]
        if unit == "10-s window":
            fields.append("tick")
        parts.append(data[fields].assign(dataset=dataset, parameter=parameter, cohort=cohort, unit=unit))
    return pd.concat(parts, ignore_index=True)


def pooled_metrics(prediction, reference, person):
    error = prediction - reference
    if len(error) == person.nunique() and len(error) > 1:
        radius = 1.96 * error.std(ddof=1)
        lower, upper = error.mean() - radius, error.mean() + radius
    else:
        limits = repeated_loa(error, person)
        lower, upper = limits["loa_lower"], limits["loa_upper"]
    correlation = np.nan
    if prediction.nunique() > 1 and reference.nunique() > 1:
        correlation = prediction.corr(reference)
    return {
        "rmse": np.sqrt(np.mean(error**2)),
        "bias": error.mean(),
        "pearson_r": correlation,
        "loa_low": lower,
        "loa_high": upper,
    }


def summarize(group):
    paired = group.dropna(subset=VALUES)
    if paired.empty:
        raise ValueError("The group has no complete reference and prediction pairs.")
    errors = paired[["base", "candidate"]].sub(paired["ref"], axis=0).abs()
    per_person = errors.groupby(paired["person"]).mean()
    delta = per_person["candidate"] - per_person["base"]
    rng = np.random.default_rng(42)
    bootstrap = rng.choice(delta.to_numpy(), size=(10000, len(delta))).mean(axis=1)
    low, high = np.quantile(bootstrap, [0.025, 0.975])
    base = pooled_metrics(paired["base"], paired["ref"], paired["person"])
    return {
        "observations": len(paired),
        "recordings": paired["recording"].nunique(),
        "people": len(per_person),
        "base_mae": per_person["base"].mean(),
        "candidate_mae": per_person["candidate"].mean(),
        "delta": delta.mean(),
        "ci_low": low,
        "ci_high": high,
        **{"base_" + key: value for key, value in base.items()},
        **pooled_metrics(paired["candidate"], paired["ref"], paired["person"]),
        "reference_min": paired["ref"].min(),
        "reference_max": paired["ref"].max(),
    }


def score(pairs):
    missing = set(GROUP + IDENTITY + VALUES) - set(pairs)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if pairs.empty or pairs[GROUP + IDENTITY].isna().any().any():
        raise ValueError("Each observation requires a group, person and recording.")
    if not set(pairs["condition"]) <= CONDITIONS:
        raise ValueError("Conditions must be native or C1 through C7.")
    if not set(pairs["parameter"]) <= {"HR", "SpO2"}:
        raise ValueError("Expected HR or SpO2 in parameter.")
    if not np.isfinite(pairs[VALUES].dropna().to_numpy(dtype=float)).all():
        raise ValueError("Use finite observations or leave missing values blank.")
    windows = pairs["unit"].str.contains("window", case=False)
    distinct = GROUP + IDENTITY
    if windows.any():
        if "tick" not in pairs or pairs.loc[windows, "tick"].isna().any():
            raise ValueError("Window observations require a tick.")
        if pairs.loc[windows].duplicated(distinct + ["tick"]).any():
            raise ValueError("Duplicate window in a condition.")
    if pairs.loc[~windows].duplicated(distinct).any():
        raise ValueError("Duplicate recording in a condition.")
    rows = []
    for keys, panel in pairs.groupby(GROUP[:-1], sort=False):
        labels = dict(zip(GROUP[:-1], keys))
        for condition, group in panel.groupby("condition"):
            rows.append({**labels, "condition": condition, **summarize(group)})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--pairs", type=Path, help="Paired reader predictions and references in CSV format.")
    source.add_argument("--research-dir", type=Path, help="Directory holding the original research exports.")
    parser.add_argument("--output", type=Path, required=True, help="New summary CSV path.")
    args = parser.parse_args()
    if args.research_dir:
        pairs = research_pairs(args.research_dir)
    else:
        pairs = pd.read_csv(args.pairs, dtype={"person": str, "recording": str})
    result = score(pairs)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    result.to_csv(args.output, index=False, mode="x")
    print(result[GROUP + ["people", "base_mae", "candidate_mae"]].to_string(index=False))


if __name__ == "__main__":
    main()
