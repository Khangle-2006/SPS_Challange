"""Run OD joint on an observed C1 or C7 video, using the benchmark's condition-specific face tracker."""

import collections
import json
import math
import os
import shutil
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def capture_header(video, bitrate, original):
    stream = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_streams",
                "-of",
                "json",
                str(video),
            ]
        )
    )["streams"][0]
    supplied = original or {}
    orig_rate = supplied.get(
        "source_fps",
        supplied.get(
            "source_avg_frame_rate", supplied.get("avg_frame_rate", stream.get("avg_frame_rate"))
        ),
    )
    source_fps = round(float(Fraction(str(orig_rate))), 4)
    head = dict(
        source_width=int(supplied.get("source_width", supplied.get("width", stream["width"]))),
        source_height=int(supplied.get("source_height", supplied.get("height", stream["height"]))),
        source_codec=str(
            supplied.get("source_codec", supplied.get("codec_name", stream["codec_name"]))
        ),
        source_fps=source_fps,
        source_avg_frame_rate=str(orig_rate),
        source_bitrate=float(
            bitrate
            or supplied.get("source_bitrate")
            or supplied.get("bit_rate")
            or stream.get("bit_rate", 0)
        ),
    )
    if not all(
        math.isfinite(head[k]) and head[k] > 0
        for k in ["source_width", "source_height", "source_fps", "source_bitrate"]
    ):
        raise ValueError("Provide the positive original source bitrate, dimensions and frame rate.")
    if not head["source_codec"]:
        raise ValueError("Provide original source codec.")
    return head


def front(video, release, out, request):
    sys.path.insert(0, str(release / "runtime"))
    import cv2
    import numpy as np
    from common import sha
    from primitives import BTCVideo, Mesh, aid, fast_crop, tpl_find, tpl_make

    cv2.setNumThreads(1)
    source = BTCVideo(video)
    t = source.t
    if len(t) < 2 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0) or t[-1] < 10:
        raise ValueError("Need at least ten seconds of video with increasing display timestamps.")
    if len(t) * 72 * 72 * 3 > 2 * 1024**3:
        raise ValueError("Face crops exceed the release limit of 2 GiB.")
    n = len(t)
    crops = np.lib.format.open_memmap(
        out / "crop72.npy", mode="w+", dtype="uint8", shape=(n, 72, 72, 3)
    )
    valid = np.zeros(n, bool)
    rgb = np.zeros((n, 3), float)
    boxes = np.zeros((n, 4), np.int32)
    branches = collections.Counter()
    mesh = Mesh()
    last_pts = template = previous = None
    static = True
    with (out / "decode.log").open("w+") as error, (out / "trace.jsonl").open("w") as traces:
        process = subprocess.Popen(source.cmd, stdout=subprocess.PIPE, stderr=error)
        try:
            for i, at in enumerate(t):
                size = source.w * source.h * 3
                raw = process.stdout.read(size)
                if len(raw) != size:
                    raise ValueError(f"Incomplete decode at frame {i} of {n}.")
                image = np.frombuffer(raw, np.uint8).reshape(source.h, source.w, 3)
                if previous is not None and not np.array_equal(image, previous):
                    static = False
                previous = image
                detector_input = aid(image) if request["condition"] == "C1" else image
                pts = mesh.step(detector_input)
                branch = "mesh"
                if pts is not None:
                    last_pts = pts
                    template = tpl_make(detector_input, pts)
                else:
                    branch = "untracked"
                    shift = tpl_find(detector_input, template) if template is not None else None
                    if shift is not None:
                        pts = last_pts + shift
                        branch = "template"
                if pts is not None:
                    pts = pts * np.array(
                        [
                            image.shape[1] / detector_input.shape[1],
                            image.shape[0] / detector_input.shape[0],
                        ],
                        np.float32,
                    )
                good, oval, box = fast_crop(image, pts)
                valid[i] = good
                boxes[i] = box
                x, y, u, v = box
                crops[i] = 0
                if good and u - x >= 8 and v - y >= 8:
                    crops[i] = cv2.resize(image[y:v, x:u], (72, 72), interpolation=cv2.INTER_AREA)
                rgb[i] = (
                    oval.reshape(6, 6, 6, 6, 3)
                    .mean((1, 3), dtype=np.float32)
                    .astype(float)
                    .mean((0, 1))
                )
                if not good:
                    branch = "untracked"
                branches[branch] += 1
                traces.write(json.dumps(dict(frame=i, t=float(at), branch=branch)) + "\n")
            if process.stdout.read(1) or process.wait() != 0:
                raise ValueError(
                    "Decoded frame count or FFmpeg exit status did not match the probe."
                )
        finally:
            process.stdout.close()
            if process.poll() is None:
                process.terminate()
                process.wait()
            mesh.close()
    crops.flush()
    np.savez_compressed(out / "trace.npz", t=t, valid=valid, rgb_mean=rgb, boxes=boxes)
    header = capture_header(video, request["source_bitrate"], request["source_capture"])
    header.update(
        frames=n,
        valid_frames=int(valid.sum()),
        duration_seconds=float(t[-1]),
        hdr=bool(source.hdr),
        display_size=[source.w, source.h],
        branches=dict(branches),
        static_input=bool(static),
        capture_class_low=header["source_bitrate"] < 4e6,
        video_sha256=sha(video),
        frontend=request["frontend"],
        condition=request["condition"],
    )
    write(out / "frontend.json", header)


def run(video, release, output, activity, source_bitrate, fold, condition, *, source_capture=None):
    """Return a fresh ordinary release run directory. The supplied video already exhibits C1 or C7.
    For transcoded recordings, provide original capture headers with source_width, source_height,
    source_codec and source_fps, or the equivalent ffprobe keys. Provide bitrate in bit/s.
    """
    video, release, output = map(lambda p: Path(p).resolve(), (video, release, output))
    condition = str(condition).upper()
    if condition not in {"C1", "C7"} or activity not in {"Resting", "Task", "Walking"}:
        raise ValueError("Expected C1/C7 and a release activity.")
    if fold is not None and fold not in range(5):
        raise ValueError("Invalid development fold.")
    if source_bitrate is not None and (
        not math.isfinite(float(source_bitrate)) or float(source_bitrate) <= 0
    ):
        raise ValueError("Original bitrate must be positive.")
    if not video.is_file():
        raise FileNotFoundError(video)
    scripts = [
        ("frontend", Path(__file__).resolve()),
        ("experts", release / "runtime/video_experts.py"),
        ("core", release / "runtime/joint_core.py"),
    ]
    for stage, script in scripts:
        exe = release / ".venv" / stage / "bin/python"
        if not exe.is_file() or not script.is_file():
            raise FileNotFoundError(f"Missing release {stage} environment or script.")
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise FileNotFoundError("Install ffmpeg including ffprobe.")
    output.mkdir(parents=True, exist_ok=False)
    request = dict(
        video=str(video),
        activity=activity,
        frontend="condition_" + condition.lower(),
        condition=condition,
        reader="joint",
        fold=fold,
        source_bitrate=source_bitrate,
        source_capture=source_capture,
        seed_box=None,
    )
    write(output / "request.json", request)
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        JAX_PLATFORMS="cpu",
        KERAS_BACKEND="jax",
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        PYTHONNOUSERSITE="1",
        XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2",
    )
    for key in ["PYTHONHOME", "PYTHONPATH"]:
        env.pop(key, None)
    now = time.monotonic()
    try:
        for stage, script in scripts:
            exe = release / ".venv" / stage / "bin/python"
            args = [str(exe), str(script)]
            if stage == "frontend":
                args += ["--stage-front", str(release)]
            args.append(str(output))
            with (output / (stage + ".log")).open("w") as log:
                subprocess.run(args, check=True, env=env, stdout=log, stderr=subprocess.STDOUT)
        result = json.loads((output / "result.json").read_bytes())
        result["elapsed_seconds"] = round(time.monotonic() - now, 3)
        write(output / "result.json", result)
        return output
    except Exception as e:
        write(output / "ERROR.json", dict(error=str(e), seconds=time.monotonic() - now))
        raise


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--stage-front":
        release, out = map(Path, sys.argv[2:])
        req = json.loads((out / "request.json").read_bytes())
        front(Path(req["video"]), release, out, req)
    else:
        import argparse

        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--video", required=True)
        parser.add_argument("--release", required=True)
        parser.add_argument("--output", required=True)
        parser.add_argument("--activity", required=True, choices=["Resting", "Task", "Walking"])
        parser.add_argument("--source-bitrate", type=float)
        parser.add_argument("--fold", type=int)
        parser.add_argument("--condition", required=True, choices=["C1", "C7"])
        parser.add_argument("--source-capture-json", help="Path to original stream metadata")
        a = parser.parse_args()
        src = (
            json.loads(Path(a.source_capture_json).read_bytes()) if a.source_capture_json else None
        )
        print(
            run(
                a.video,
                a.release,
                a.output,
                a.activity,
                a.source_bitrate,
                a.fold,
                a.condition,
                source_capture=src,
            )
        )
