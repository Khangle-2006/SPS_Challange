"""Run P4m on a dim recording or with an initial box for a designated face."""

import json
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(video, out, release, clock, target_box=None):
    release = release.resolve()
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    req = {
        "video": str(video.resolve()),
        "clock": str(clock.resolve()) if clock else None,
        "dataset": "MCD",
        "fold": None,
        "cnn_fold": 0,
        "stride_s": 10,
    }
    if target_box is not None:
        req["target_box"] = list(map(float, target_box))
    (out / "request.json").write_text(json.dumps(req, indent=2))
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        KERAS_BACKEND="jax",
        JAX_PLATFORMS="cpu",
        MKL_NUM_THREADS="2",
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="2",
        PYTHONNOUSERSITE="1",
        XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2",
    )
    for s in ("PYTHONPATH", "PYTHONHOME"):
        env.pop(s, None)
    frontend = "target_frontend.py" if target_box is not None else "dim_frontend.py"
    stages = [
        ("frontend", release / ".venv/frontend/bin/python", [HERE / frontend, release, out]),
        (
            "experts",
            release / ".venv/experts/bin/python",
            [release / "runtime/public_experts.py", out],
        ),
        ("core", release / ".venv/torch-cpu/bin/python", [release / "runtime/public_core.py", out]),
    ]
    for name, exe, args in stages:
        with (out / (name + ".log")).open("w") as log:
            subprocess.run([exe, *args], check=True, env=env, stdout=log, stderr=subprocess.STDOUT)
    if target_box is not None:
        from predict_mcd_hr import sha, target_files

        receipt = {name: sha(out / name) for name in target_files(out)}
        (out / "target_receipt.json").write_text(json.dumps(receipt, indent=2))
