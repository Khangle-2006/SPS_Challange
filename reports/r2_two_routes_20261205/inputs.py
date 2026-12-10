"""Causal face-color features with spot, waveform, or absent oxygen references."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import detrend


HERE = Path(__file__).resolve().parent
REPORTS = HERE.parent
PUBLIC = REPORTS / "btc_to_public_20261125"
UBFC1 = REPORTS / "ubfc1_current_spo2_20261205"
FEATURES = ["dc_rg", "dc_bg", "ac_rg", "ac_bg", "pulse_rg", "pulse_bg"]
GRID = np.arange(200) / 20
FREQ = np.fft.rfftfreq(512, 1 / 20)
BAND = (FREQ >= 0.7) & (FREQ <= 3)


def optical(t, rgb_mean, valid, end):
    """Only frames in the 10 s ending at end; end and t must share a clock."""
    lo, hi = t.searchsorted(end - 10), t.searchsorted(end, side="right")
    ts, rgb = t[lo:hi], rgb_mean[lo:hi]
    keep = valid[lo:hi].astype(bool) & np.isfinite(rgb).all(axis=1) & (rgb > 1).all(axis=1)
    ts, rgb = ts[keep], rgb[keep]
    result = dict(n_valid=len(ts), **dict.fromkeys(FEATURES, np.nan))
    start = end - 10
    if len(ts) < 20 or np.diff(np.r_[start, ts, end]).max() > 0.3:
        return result
    x = np.column_stack([np.interp(start + GRID, ts, ch) for ch in rgb.T])
    dc = x.mean(axis=0)
    ac = detrend(x / dc, axis=0)
    psd = abs(np.fft.rfft(np.hanning(len(x))[:, None] * ac, n=512, axis=0)) ** 2
    s1, s2 = ac[:, 1] - ac[:, 2], ac[:, 1] + ac[:, 2] - 2 * ac[:, 0]
    pos = s1 + (s1.std() / max(s2.std(), 1e-10)) * s2
    power = abs(np.fft.rfft(np.hanning(len(x)) * pos, n=512)) ** 2
    peak = FREQ[BAND][np.argmax(power[BAND])]
    for names, values in ((FEATURES[0:2], dc),
                          (FEATURES[2:4], np.sqrt(psd[BAND].sum(axis=0))),
                          (FEATURES[4:6], np.sqrt(psd[abs(FREQ - peak) <= 0.1].sum(axis=0)))):
        r, g, b = np.log(np.maximum(values, 1e-10))
        result[names[0]], result[names[1]] = r - g, b - g
    return result


def read_trace(path, expected_sha):
    with path.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == expected_sha
    with np.load(path, allow_pickle=False) as data:
        t, rgb, valid = (data[key] for key in ("t", "rgb_mean", "valid"))
    assert t[0] == 0 and np.isfinite(t).all() and (np.diff(t) > 0).all()
    return t, rgb, valid


def native_rows():
    schedule = pd.read_csv(PUBLIC / "PUBLIC_NATIVE_WINDOWS.csv",
                           usecols=["dataset", "person", "rec", "fold", "exact_start_s"])
    hashes = json.loads((PUBLIC / "inputs/COMPLETE_INPUTS.json").read_bytes())["sha256"]
    mcd = pd.read_csv(REPORTS / "mcd_errata_20261030/db_curated.csv")
    mcd = mcd[mcd.camera.eq("FullHDwebcam")].set_index(["patient_id", "step"], verify_integrity=True)
    previous = pd.read_csv(REPORTS / "r2_public_p4m_20261205/oxygen/mcd_visits.csv").set_index("rec")
    assert len(previous) == 119
    for (ds, rec), windows in schedule.groupby(["dataset", "rec"], sort=True):
        key = f"{ds}_{rec}"
        t, rgb, ok = read_trace(PUBLIC / "inputs/traces" / (key + ".npz"), hashes[key]["traces"])
        person = windows.person.unique().item()
        pulse_fold = windows.fold.unique().item()
        fold, label, ref = pulse_fold, np.nan, "unscored"
        if ds == "MCD":
            subject, _, visit = rec.split("_")
            label_row = mcd.loc[int(subject), visit]
            fold, label, ref = int(label_row.official_fold), float(label_row.saturation), "visit_spot"
            assert label == previous.loc[rec, "reference_spo2_pct"]
        for start in windows.exact_start_s.sort_values():
            end = start + 10
            assert end <= t[-1] + 1e-8
            yield dict(dataset=ds, person=person, rec=rec, fold=fold, pulse_fold=pulse_fold,
                       end_s=end, target=label, session_target=label, reference_type=ref,
                       **optical(t, rgb, ok, end))


def ubfc1_rows(sensor_root):
    receipts = json.loads((REPORTS / "ubfc1_audit_20261020/audit.json").read_bytes())["records"]
    checks = pd.read_csv(UBFC1 / "by_tick.csv").query("sensor_offset_s == 0")
    checks = checks.set_index(["recording", "time_s"], verify_integrity=True).reference_pct
    clips = pd.read_csv(UBFC1 / "by_recording.csv").set_index("recording").reference_median_pct
    for i, record in enumerate(sorted(receipts, key=lambda a: a["recording_id"])):
        rec = record["recording_id"]
        trace = UBFC1 / "cache" / f"item{i:03}.npz"
        receipt = json.loads(trace.with_suffix(".json").read_bytes())
        assert receipt["id"] == rec
        t, rgb, ok = read_trace(trace, receipt["cache_sha256"])
        path = sensor_root / rec / "gtdump.xmp"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == record["files"]["gtdump.xmp"]["sha256"]
        sensor = np.loadtxt(path, delimiter=",")
        sensor_t = (sensor[:, 0] - sensor[0, 0]) / 1000
        oxygen = sensor[:, 2]
        valid = np.isfinite(oxygen) & (oxygen > 0) & (oxygen <= 100)
        assert (np.diff(sensor_t) > 0).all()
        session_target = float(np.median(oxygen[valid]))
        assert session_target == clips.loc[rec]
        for end in np.arange(10, int(t[-1]) + 1, 5):
            assert end <= sensor_t[-1]
            selected = valid & (sensor_t > end - 5) & (sensor_t <= end)
            target = float(np.median(oxygen[selected]))
            assert target == checks.loc[rec, end]
            yield dict(dataset="UBFC1", person=f"UBFC1:{rec}", rec=rec, fold=i % 5,
                       pulse_fold=np.nan, end_s=end, target=target, session_target=session_target,
                       reference_type="sensor_trailing_5s", **optical(t, rgb, ok, end))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ubfc1-reference-dir", type=Path,
                        default=REPORTS.parent / "tmp/ubfc1_reference_20261205")
    args = parser.parse_args()
    data = pd.DataFrame([*native_rows(), *ubfc1_rows(args.ubfc1_reference_dir)])
    assert data.dataset.value_counts().to_dict() == {"MCD": 1959, "UBFC1": 117, "UBFC2": 193}
    assert not data.duplicated(["dataset", "rec", "end_s"]).any()
    assert data.groupby(["dataset", "person"]).fold.nunique().max() == 1
    assert data.loc[data.dataset.eq("UBFC2"), ["target", "session_target"]].isna().all().all()
    dst = HERE / "public_features.csv"
    data.to_csv(dst.with_suffix(".tmp"), index=False)
    dst.with_suffix(".tmp").replace(dst)
    print(data.groupby("dataset").agg(recordings=("rec", "nunique"), ticks=("end_s", "size"),
                                      valid_optics=("dc_rg", "count"), labels=("target", "count")))


if __name__ == "__main__":
    main()
