"""Reproduce the two C5 H.264 transports with synchronized 10 fps outputs."""

import argparse
import hashlib
import json
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path

import av
import cv2
import mediapipe as mp
import numpy as np


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def probe(path):
    raw = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_packets",
            "-show_streams",
            "-show_format",
            "-show_entries",
            "packet=pts_time,size:stream=avg_frame_rate,bit_rate,width,height:format=bit_rate,duration",
            "-of",
            "json",
            str(path),
        ]
    )
    return json.loads(raw)


def full_frame(path, clock, base):
    base.mkdir()
    coded = base / "10fps.mp4"
    proof = base / "transport.json"
    name = path.stem
    args = [
        "-an",
        "-sn",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-threads",
        "2",
        "-pix_fmt",
        "yuv420p",
        "-b:v",
        "295k",
        "-maxrate",
        "335k",
        "-bufsize",
        "90k",
        "-g",
        "20",
        "-bf",
        "0",
        "-movflags",
        "+faststart",
        str(coded),
    ]
    repeated = 0
    decoded = None
    if clock is None:
        # The complete OD recording is used, including original acquisition context.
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
                    str(path),
                ]
            )
        )["streams"][0]
        vf = "fps=10"
        if stream.get("color_transfer") in ["arib-std-b67", "smpte2084"]:
            vf = (
                "zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=hable:desat=0:peak=10,zscale=t=bt709:m=bt709:r=full,format=rgb24,"
                + vf
            )
            args[:0] = [
                "-color_primaries",
                "bt709",
                "-color_trc",
                "bt709",
                "-colorspace",
                "bt709",
            ]
        cmd = [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-y",
            "-threads",
            "1",
            "-filter_threads",
            "1",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-vf",
            vf,
            *args,
        ]
        subprocess.run(cmd, check=True)
    else:
        raw = [
            datetime.fromisoformat(x.strip().split(None, 1)[1])
            for x in clock.read_text().splitlines()
            if x.strip()
        ]
        ts = np.array([(t - raw[0]).total_seconds() for t in raw])
        if len(ts) < 2 or not np.all(np.diff(ts) >= 0) or ts[-1] <= 30.1:
            raise ValueError(
                "The MCD acquisition log must cover 30.1 seconds in timestamp order."
            )
        decoded = int(
            subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-threads",
                    "1",
                    "-select_streams",
                    "v:0",
                    "-count_frames",
                    "-show_entries",
                    "stream=nb_read_frames",
                    "-of",
                    "csv=p=0",
                    str(path),
                ]
            )
        )
        if decoded != len(raw):
            raise ValueError(f"Acquisition clock and decoded frames differ for {name}.")
        ticks = np.arange(301) / 10
        idx = np.searchsorted(ts, ticks, side="right") - 1
        if idx[0] < 0 or not np.all(np.diff(idx) >= 0):
            raise ValueError("Non-monotonic frame selection.")
        new = np.r_[True, np.diff(idx) > 0]
        repeated = int((~new).sum())
        with av.open(str(path)) as clip:
            stream = clip.streams.video[0]
            stream.thread_count = 1
            shape = f"{stream.width}x{stream.height}"
            cmd = [
                "ffmpeg",
                "-nostdin",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                shape,
                "-r",
                "10",
                "-i",
                "pipe:0",
                *args,
            ]
            with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
                j = 0
                for n, frame in enumerate(clip.decode(video=0)):
                    if n == idx[j]:
                        pixels = frame.to_ndarray(format="rgb24").tobytes()
                    while j < len(ticks) and n == idx[j]:
                        encoder.stdin.write(pixels)
                        j += 1
                    if j == len(ticks):
                        break
                encoder.stdin.close()
                if encoder.wait() or j != len(ticks):
                    raise RuntimeError("Incomplete 10 fps recording.")
        np.savez(
            base / "clock.npz",
            t=ticks,
            source_valid=new,
            window_start=[0.0, 10.0, 20.0],
            window_eligible=np.ones(3, bool),
            source_sha256=sha(coded),
        )
    media = probe(coded)
    packets = media["packets"]
    times = np.array([float(x["pts_time"]) for x in packets])
    bits = 8 * np.array([int(x["size"]) for x in packets])
    cum = np.r_[0, np.cumsum(bits)]
    peak = np.max(cum[np.searchsorted(times, times + 1 - 1e-8)] - cum[:-1])
    s = media["streams"][0]
    if (
        s["avg_frame_rate"] != "10/1"
        or peak > 500000
        or int(media["format"]["bit_rate"]) > 500000
    ):
        raise ValueError("Full-frame video exceeds the C5 limits.")
    proof.write_text(
        json.dumps(
            {
                "recording": name,
                "source_sha256": sha(path),
                "output_sha256": sha(coded),
                "fps": 10,
                "seconds": float(media["format"]["duration"]),
                "width": s["width"],
                "height": s["height"],
                "frames": len(packets),
                "decoded_source_frames": decoded,
                "repeated_transport_frames": repeated,
                "container_bps": int(media["format"]["bit_rate"]),
                "video_bps": int(s["bit_rate"]),
                "max_one_second_video_bps": int(peak),
            },
            indent=2,
        )
    )


def original_frames(source, proof, clock):
    if clock is not None:
        raw = [
            datetime.fromisoformat(x.split(None, 1)[1])
            for x in clock.read_text().splitlines()
            if x.strip()
        ]
        ts = np.array([(t - raw[0]).total_seconds() for t in raw])
        if len(ts) != proof["decoded_source_frames"]:
            raise ValueError("Acquisition timestamps changed.")
        ix = np.searchsorted(ts, np.arange(301) / 10, side="right") - 1
        with av.open(str(source)) as clip:
            clip.streams.video[0].thread_count = 1
            j = 0
            for n, frame in enumerate(clip.decode(video=0)):
                if n == ix[j]:
                    pixels = frame.to_ndarray(format="rgb24")
                    while j < len(ix) and ix[j] == n:
                        yield pixels
                        j += 1
                if j == len(ix):
                    break
            if j != len(ix):
                raise ValueError("Incomplete acquisition clock.")
        return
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
                str(source),
            ]
        )
    )["streams"][0]
    vf = "fps=10"
    if stream.get("color_transfer") in ["arib-std-b67", "smpte2084"]:
        vf = (
            "zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=hable:desat=0:peak=10,zscale=t=bt709:m=bt709:r=full,format=rgb24,"
            + vf
        )
    h, w = proof["height"], proof["width"]
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-threads",
        "1",
        "-filter_threads",
        "1",
        "-i",
        str(source),
        "-map",
        "0:v:0",
        "-vf",
        vf,
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-threads",
        "1",
        "pipe:1",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    try:
        for i in range(proof["frames"]):
            data = proc.stdout.read(h * w * 3)
            if len(data) != h * w * 3:
                raise ValueError("Decoded source ended early.")
            yield np.frombuffer(data, np.uint8).reshape(h, w, 3)
        if proc.stdout.read(1) or proc.wait():
            raise ValueError("Source clock differs from full-frame transport.")
    finally:
        proc.stdout.close()
        if proc.poll() is None:
            proc.terminate()
            proc.wait()


def face_crop(source, clock, reference, out):
    full = json.loads((reference / "transport.json").read_bytes())
    rec = full["recording"]
    if sha(source) != full["source_sha256"]:
        raise ValueError("Source file differs from the original full-frame test.")
    out.parent.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp) / rec
        stage.mkdir()
        coded = stage / "10fps.mp4"
        cmd = [
            "ffmpeg",
            "-loglevel",
            "error",
            "-nostdin",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "256x256",
            "-r",
            "10",
            "-i",
            "pipe:0",
            "-an",
            "-sn",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-threads",
            "2",
            "-pix_fmt",
            "yuv420p",
            "-b:v",
            "295k",
            "-maxrate",
            "335k",
            "-bufsize",
            "90k",
            "-g",
            "20",
            "-bf",
            "0",
            "-movflags",
            "+faststart",
            str(coded),
        ]
        track = None
        missed = 0
        boxes = []
        mesh = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        with mesh, subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
            for img in original_frames(source, full, clock):
                h, w = img.shape[:2]
                scale = min(1.0, 640 / max(h, w))
                reduced = (
                    cv2.resize(
                        img,
                        (round(w * scale), round(h * scale)),
                        interpolation=cv2.INTER_AREA,
                    )
                    if scale < 1
                    else img
                )
                detected = mesh.process(reduced).multi_face_landmarks
                if detected:
                    xy = np.asarray([(p.x * w, p.y * h) for p in detected[0].landmark])
                    lo, hi = xy.min(0), xy.max(0)
                    new = np.r_[(lo + hi) / 2, 1.9 * max(hi - lo)]
                    track = (
                        0.75 * track + 0.25 * new
                        if track is not None and missed <= 10
                        else new
                    )
                    missed = 0
                else:
                    missed += 1
                if track is None or missed > 10:
                    side = min(w, h)
                    cx = w / 2
                    cy = h / 2
                else:
                    cx, cy, ss = track
                    side = int(np.clip(round(ss), 24, min(w, h)))
                x = int(np.clip(round(cx - side / 2), 0, w - side))
                y = int(np.clip(round(cy - side / 2), 0, h - side))
                crop = cv2.resize(
                    img[y : y + side, x : x + side],
                    (256, 256),
                    interpolation=cv2.INTER_AREA if side >= 256 else cv2.INTER_LINEAR,
                )
                encoder.stdin.write(crop.tobytes())
                boxes.append((x, y, side, bool(detected)))
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("Face sender encoder failed.")
        if len(boxes) != full["frames"]:
            raise ValueError("Face and full-frame lengths differ.")
        m = probe(coded)
        ts = np.array([float(x["pts_time"]) for x in m["packets"]])
        bits = np.array([int(x["size"]) * 8 for x in m["packets"]])
        cum = np.r_[0, np.cumsum(bits)]
        peak = int(np.max(cum[np.searchsorted(ts, ts + 1 - 1e-8)] - cum[:-1]))
        np.testing.assert_allclose(ts, np.arange(len(boxes)) / 10, atol=0.00001, rtol=0)
        if (
            peak > 500000
            or int(m["format"]["bit_rate"]) > 500000
            or m["streams"][0]["avg_frame_rate"] != "10/1"
        ):
            raise ValueError("Face video exceeds the C5 limits.")
        digest = sha(coded)
        if clock is not None:
            with np.load(reference / "clock.npz") as z:
                if z["source_sha256"].item() != full["output_sha256"]:
                    raise ValueError("The acquisition clock belongs to another video.")
                data = {k: z[k] for k in z.files if k != "source_sha256"}
            np.savez(stage / "clock.npz", **data, source_sha256=digest)
        arr = np.array(boxes)
        np.savez_compressed(
            stage / "sender_track.npz",
            xy_side=arr[:, :3].astype(int),
            detected=arr[:, 3].astype(bool),
        )
        (stage / "transport.json").write_text(
            json.dumps(
                {
                    **full,
                    "output_sha256": digest,
                    "width": 256,
                    "height": 256,
                    "container_bps": int(m["format"]["bit_rate"]),
                    "video_bps": int(m["streams"][0]["bit_rate"]),
                    "max_one_second_video_bps": peak,
                    "source_width": full["width"],
                    "source_height": full["height"],
                    "observed_frames": int(arr[:, 3].sum()),
                    "method": "tracked face crop, 1.9x longest face axis, smoothing 0.25, 256 px, 10 fps",
                },
                indent=2,
            )
        )
        if out.exists():
            raise FileExistsError(out)
        stage.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument(
        "--mcd-clock",
        type=Path,
        help="Original MCD camera timestamp text file. Omit for OD.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="A new directory for the two encoded videos.",
    )
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "encodes"
        stage.mkdir()
        full_frame(args.video, args.mcd_clock, stage / "whole")
        face_crop(args.video, args.mcd_clock, stage / "whole", stage / "face")
        if output.exists():
            raise FileExistsError(output)
        stage.rename(output)


if __name__ == "__main__":
    main()
