"""Run the unchanged public MCD frontend with detection on an enhanced copy of dark frames."""

import json
import sys
from pathlib import Path

import numpy as np


def main():
    release, out = map(Path, sys.argv[1:])
    sys.path.insert(0, str(release / "runtime"))
    import public_frontend as fe
    from primitives import Mesh, aid, tpl_find, tpl_make

    state = {}

    class DimMesh:
        def __init__(self):
            self.mesh = Mesh()

        def step(self, frame):
            det = aid(frame)
            state["det"] = det
            state["scale"] = np.array(
                [frame.shape[1] / det.shape[1], frame.shape[0] / det.shape[0]]
            )
            pts = self.mesh.step(det)
            return pts * state["scale"] if pts is not None else None

        def close(self):
            self.mesh.close()

    def make(frame, pts):
        return tpl_make(state["det"], pts / state["scale"])

    def find(frame, template):
        delta = tpl_find(state["det"], template)
        return None if delta is None else delta * state["scale"]

    fe.Mesh = DimMesh
    fe.tpl_make = make
    fe.tpl_find = find
    fe.main(out)
    info = out / "frontend.json"
    doc = json.loads(info.read_bytes())
    doc["frontend"] = (
        "FaceMesh and template tracking on enhanced copy; features from original dark frames"
    )
    info.write_text(json.dumps(doc, indent=2))


if __name__ == "__main__":
    main()
