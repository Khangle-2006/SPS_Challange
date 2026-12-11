"""Source-bound two-person MCD frontend using the original seeded identity guard."""

import json
import sys
from collections import Counter
from itertools import islice
from pathlib import Path

import numpy as np


def main():
    release, out = map(Path, sys.argv[1:])
    sys.path.insert(0, str(release / "runtime"))
    from common import sha
    from frontend_guard_v2 import Frontend
    from primitives import BTCVideo

    req = json.loads((out / "request.json").read_text())
    source = Path(req["video"])
    source_sha = sha(source)
    if req["clock"]:
        with np.load(req["clock"], allow_pickle=False) as z:
            fields = {"t", "source_valid", "window_start", "window_eligible", "source_sha256"}
            if set(z.files) != fields or str(z["source_sha256"]) != source_sha:
                raise ValueError("Wrong source clock or unexpected clock field.")
            t = z["t"]
            sv = z["source_valid"]
            windows = z["window_start"]
            eligible = z["window_eligible"]
        video = BTCVideo(source, t=t)
        clock = "source-bound acquisition clock"
        gen = islice(video, len(t))
    else:
        video = BTCVideo(source)
        t = video.t
        clock = "display PTS"
        gen = iter(video)
        sv = np.ones(len(np.unique(t)), bool)
        windows = np.arange(t[0], t[-1] - 10 + 1e-8, 10.0)
        eligible = np.ones(len(windows), bool)
    box = np.asarray(req["target_box"], float)
    if (
        box.shape != (4,)
        or not np.isfinite(box).all()
        or not (0 <= box[0] < box[2] <= video.w and 0 <= box[1] < box[3] <= video.h)
    ):
        raise ValueError("Target box must be a non-empty box within the displayed source image.")
    n = len(t)
    if (
        n < 2
        or not np.isfinite(t).all()
        or np.any(np.diff(t) < 0)
        or len(sv) != len(np.unique(t))
        or len(eligible) != len(windows)
    ):
        raise ValueError("Invalid source clock.")
    if n * (72 * 72 * 3 + 36 * 36 * 3) > 500_000_000:
        raise ValueError("Input exceeds public per-run crop limit.")
    a = np.lib.format.open_memmap(
        out / "crop72.npy", mode="w+", dtype="uint8", shape=(n, 72, 72, 3)
    )
    b = np.lib.format.open_memmap(
        out / "oval36.npy", mode="w+", dtype="uint8", shape=(n, 36, 36, 3)
    )
    good = np.zeros(n, bool)
    boxes = np.zeros((n, 4), np.int32)
    branches = Counter()
    static = True
    last = None
    count = 0
    guard = Frontend(seed_box=box)
    try:
        for i, frame in enumerate(gen):
            if last is not None and not np.array_equal(last, frame):
                static = False
            last = frame
            q = guard.step(frame, float(t[i]))
            good[i] = q["valid"]
            boxes[i] = q["box"]
            a[i] = q["crop72"]
            b[i] = q["oval36"]
            branches[q["trace"]["branch"]] += 1
            count += 1
    finally:
        guard.close()
        if hasattr(gen, "close"):
            gen.close()
    if count != n:
        raise ValueError(f"Expected {n} frames, decoded {count}.")
    a.flush()
    b.flush()
    np.savez_compressed(
        out / "trace.npz",
        t=t,
        source_valid=sv,
        valid=good,
        window_start=windows,
        window_eligible=eligible,
        boxes=boxes,
    )
    (out / "frontend.json").write_text(
        json.dumps(
            {
                "frontend": "seeded original C3 identity guard",
                "target_box": box.tolist(),
                "guard_sha256": sha(release / "runtime/frontend_guard_v2.py"),
                "size": [video.h, video.w],
                "frames": n,
                "valid_frames": int(good.sum()),
                "branches": dict(branches),
                "static_input": static,
                "source_sha256": source_sha,
                "clock": clock,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
