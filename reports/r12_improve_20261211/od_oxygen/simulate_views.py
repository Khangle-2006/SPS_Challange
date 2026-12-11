"""Produce matched oxygen traces for the original OD video and conditions C1–C7."""

import argparse
import gzip
import json
import sys
import zlib
from contextlib import ExitStack, closing
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from video_front import dim_locator, locate, targeted

REPORTS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPORTS / "od_dual_validation_20261130/demo"))
import frontend as fe

sys.path.insert(0, str(REPORTS / "claude_research_20261119_constraints/code"))
import constraint_ops as ops


def graph():
    return mp.solutions.face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )


def serialize(at, img, lm):
    rgb, pix, _, box, oval, ob = fe.geom.features(img, lm)
    return [
        at,
        img.shape[0] * img.shape[1],
        fe.serialize(rgb),
        fe.serialize(box),
        bool(lm is not None and (pix > 0).all() and np.isfinite(rgb).all()),
        fe.serialize(oval),
        fe.serialize(ob),
        bool(np.isfinite(oval).all()),
    ]


def clipped_patch(img, lm, patches):
    mask = np.zeros(img.shape[:2], np.uint8)
    for p in patches:
        cv2.fillConvexPoly(mask, cv2.convexHull(np.rint(lm[p]).astype(np.int32)), 255)
    x, y, w, h = cv2.boundingRect(mask)
    if w == 0:
        return img
    y0 = max(y - 12, 0)
    x0 = max(x - 12, 0)
    sl = np.s_[y0 : y + h + 12, x0 : x + w + 12]
    a = (
        cv2.GaussianBlur(mask[sl], (0, 0), max(1.0, 0.012 * np.ptp(lm[:, 0]))).astype(
            np.float32
        )[:, :, None]
        / 255
    )
    out = img.copy()
    out[sl] = np.clip(
        img[sl] * (1 + a * np.array([0.25, 0.5, 0.6], np.float32)) + 0.5, 0, 255
    ).astype(np.uint8)
    return out


def dim_frame(img, lm, rng):
    h, w = img.shape[:2]
    if lm is None:
        x0, y0, x1, y1 = 0, 0, w, h
    else:
        lo = lm.min(0)
        hi = lm.max(0)
        margin = (hi - lo) * 0.5
        x0, y0 = np.maximum(0, (lo - margin).astype(int))
        x1, y1 = np.minimum([w, h], (hi + margin + 1).astype(int))
    noisy = cv2.convertScaleAbs(img, alpha=0.25)
    if x1 > x0 and y1 > y0:
        region = noisy[y0:y1, x0:x1]
        noise = rng.normal(0, 25.5, region.shape).astype(np.float32)
        region[:] = np.rint(np.clip(region + noise, 0, 255)).astype(np.uint8)
    return noisy


def sharpen(img, lm):
    if lm is None:
        return img
    mask = ops.polygon_mask(img.shape[:2], lm[ops.OVAL])
    x, y, bw, bh = cv2.boundingRect(mask.astype(np.uint8))
    sl = np.s_[max(0, y - 1) : y + bh + 1, max(0, x - 1) : x + bw + 1]
    result = img.copy()
    enhanced = cv2.filter2D(
        img[sl], -1, ops.unsharp_kernel(0.2), borderType=cv2.BORDER_REPLICATE
    )
    result[sl] = np.where(mask[sl][:, :, None], enhanced, img[sl])
    return result


def repeat_video(path):
    while True:
        seen = False
        with closing(fe.frames(path, "ffmpeg")) as frames:
            for _, frame in frames:
                seen = True
                yield frame
        if not seen:
            raise ValueError("The distractor contains no frames.")


def donor_box(donor, landmarks, target_height, target_points):
    cx, cy = landmarks.mean(0)
    side = (
        np.ptp(landmarks[:, 1])
        * target_height
        / max(1.0, 1.4 * np.ptp(target_points[:, 1]))
    )
    side = min(max(8, round(side)), *donor.shape[:2])
    x = int(np.clip(cx - side / 2, 0, donor.shape[1] - side))
    y = int(np.clip(cy - side / 2, 0, donor.shape[0] - side))
    return x, y, side


def run(target, donor, output):
    if target.samefile(donor):
        raise ValueError("C3 requires a recording of a different person.")
    cv2.setNumThreads(1)
    output.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(zlib.crc32(target.stem.encode()))
    views = ["native", "C1", "C2", "C3", "C3_seed", "C4", "C5", "C6", "C7"]
    track = None
    patches = None
    crop = None
    next_packet = 0.0
    with ExitStack() as stack:
        graphs = {name: stack.enter_context(graph()) for name in views if name != "C5"}
        donor_graph = stack.enter_context(graph())
        donor_it = stack.enter_context(closing(repeat_video(donor)))
        stream = stack.enter_context(closing(fe.frames(target, "ffmpeg")))
        outputs = {
            name: stack.enter_context(gzip.open(output / (name + ".jsonl.gz"), "wt"))
            for name in views
        }

        def write_view(name, frame, at, points):
            record = serialize(at, frame, points)
            outputs[name].write(json.dumps(record, allow_nan=False) + "\n")

        def measure(name, frame, at):
            write_view(
                name,
                frame,
                at,
                locate(graphs[name], frame, frame.shape[1], frame.shape[0]),
            )

        for t, img in stream:
            if t > 30.45:
                break
            h, w = img.shape[:2]
            lm = locate(graphs["native"], img, w, h)
            write_view("native", img, t, lm)
            if t + 1e-8 >= next_packet:
                write_view("C5", img, t, lm)
                next_packet = t + 0.1
            noisy = dim_frame(img, lm, rng)
            write_view("C1", noisy, t, locate(graphs["C1"], dim_locator(noisy), w, h))
            if lm is not None and patches is None:
                centers = rng.choice(len(lm), 8, replace=False)
                patches = [np.argsort(((lm - lm[c]) ** 2).sum(1))[:25] for c in centers]
            measure("C2", clipped_patch(img, lm, patches) if lm is not None else img, t)
            other = next(donor_it)
            if crop is None:
                dl = locate(donor_graph, other, other.shape[1], other.shape[0])
                if dl is not None and lm is not None:
                    crop = donor_box(other, dl, h, lm)
            if crop is not None:
                x, y, side = crop
                other = other[y : y + side, x : x + side]
            canvas = np.concatenate([cv2.resize(other, (h, h)), img], axis=1)
            # The benchmark provides the target position once, at the first trackable frame.
            if track is None and lm is not None:
                track = lm.min(0) + [h, 0], lm.max(0) + [h, 0]
            points, track = (
                targeted(graphs["C3_seed"], canvas, track)
                if track is not None
                else (None, None)
            )
            write_view("C3_seed", canvas, t, points)
            measure("C3", canvas, t)
            measure(
                "C4", ops.c4_resize(img, ops.c4_size_keep_aspect(w, h, (320, 240))), t
            )
            measure("C6", sharpen(img, lm), t)
            measure("C7", ops.c7_mask(img, lm)[0] if lm is not None else img, t)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--video", required=True, type=Path)
    cli.add_argument("--distractor", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    run(args.video, args.distractor, args.output)
