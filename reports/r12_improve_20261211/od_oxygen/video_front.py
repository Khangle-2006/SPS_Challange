"""Extract timestamped OD oxygen features from an observed video for the frozen reader."""

import argparse
import gzip
import importlib.util
import json
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np


def locate(mesh, image, width, height):
    result = mesh.process(image)
    if not result.multi_face_landmarks:
        return None
    return np.asarray(
        [[p.x * width, p.y * height] for p in result.multi_face_landmarks[0].landmark]
    )


def targeted(mesh, frame, box):
    lo, hi = box
    margin = 0.55 * (hi - lo)
    x, y = np.maximum(0, (lo - margin).astype(int))
    u, v = np.minimum(frame.shape[1::-1], np.ceil(hi + margin).astype(int))
    if u - x < 15 or v - y < 15:
        return None, box
    pts = locate(mesh, np.ascontiguousarray(frame[y:v, x:u]), u - x, v - y)
    if pts is None:
        return None, box
    pts += np.array([x, y])
    new = pts.min(0), pts.max(0)
    shift = np.abs((new[0] + new[1] - lo - hi) / 2) / np.maximum(hi - lo, 1)
    return (None, box) if shift.max() > 0.55 else (pts, new)


def dim_locator(frame):
    h, w = frame.shape[:2]
    scale = min(1.0, 640 / max(h, w))
    reduced = (
        cv2.resize(frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
        if scale < 1
        else frame
    )
    smoothed = cv2.GaussianBlur(reduced, (0, 0), 1.5)
    gain = np.clip(180 / max(float(np.percentile(smoothed[::4, ::4], 99)), 1), 1, 8)
    return cv2.convertScaleAbs(smoothed, alpha=gain)


def main(args):
    spec = importlib.util.spec_from_file_location(
        "od_frontend", args.reports / "od_dual_validation_20261130/demo/frontend.py"
    )
    fe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fe)
    cv2.setNumThreads(1)
    if mp.__version__ != "0.10.21":
        raise ValueError("This frontend was tested with MediaPipe 0.10.21.")
    tracker_box = np.asarray(args.seed_box).reshape(2, 2) if args.seed_box else None
    if args.condition == "C3" and tracker_box is None:
        raise ValueError("C3 needs a designated target box in the first displayed frame.")
    if tracker_box is not None and (
        args.condition != "C3" or (tracker_box[1] <= tracker_box[0]).any()
    ):
        raise ValueError("Expected C3 target x0 y0 x1 y1 in display pixels.")
    if args.condition in ["C1", "C3"]:
        mesh = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        with mesh, gzip.open(args.output, "wt") as out:
            stream = fe.frames(args.video, fe.ffmpeg_executable(None))
            try:
                for at, frame in stream:
                    if args.condition == "C3":
                        pts, tracker_box = targeted(mesh, frame, tracker_box)
                    else:
                        h, w = frame.shape[:2]
                        pts = locate(mesh, dim_locator(frame), w, h)
                    sites, pix, _, box, oval, obox = fe.geom.features(frame, pts)
                    valid = bool(pts is not None and (pix > 0).all() and np.isfinite(sites).all())
                    row = [
                        at,
                        frame.shape[0] * frame.shape[1],
                        fe.serialize(sites),
                        fe.serialize(box),
                        valid,
                        fe.serialize(oval),
                        fe.serialize(obox),
                        bool(np.isfinite(oval).all()),
                    ]
                    out.write(json.dumps(row, allow_nan=False) + "\n")
                    if at >= 30:
                        break
            finally:
                stream.close()
    else:
        stream = fe.samples(args.video)
        try:
            with gzip.open(args.output, "wt") as out:
                for at, size, data in stream:
                    sites, box, face, oval, obox, valid = data
                    row = [
                        at,
                        size,
                        fe.serialize(sites),
                        fe.serialize(box),
                        face,
                        fe.serialize(oval),
                        fe.serialize(obox),
                        valid,
                    ]
                    out.write(json.dumps(row, allow_nan=False) + "\n")
                    if at >= 30:
                        break
        finally:
            stream.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--video", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--condition", required=True)
    cli.add_argument("--reports", required=True, type=Path)
    cli.add_argument("--seed-box", type=float, nargs=4)
    main(cli.parse_args())
