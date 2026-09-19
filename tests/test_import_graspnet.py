"""L'importer di GraspNet: la scelta della vista e il formato delle label."""

import importlib.util
import json
from pathlib import Path

import numpy as np

from object_finder import geometry as g
from object_finder.eval.run import load_labels

_spec = importlib.util.spec_from_file_location(
    "import_graspnet", Path(__file__).parent.parent / "scripts" / "import_graspnet.py"
)
assert _spec and _spec.loader
gn = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gn)


def _rx(deg: float) -> np.ndarray:
    t = np.radians(deg)
    m = np.eye(4)
    m[1:3, 1:3] = [[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]
    return m


# prima vista: camera sopra il tavolo, asse ottico verso -z del tavolo, inclinata di 20°
CAM0 = np.diag([1.0, -1.0, -1.0, 1.0]) @ _rx(20)


def test_vista_piu_verticale():
    i, tilt = gn.top_down(CAM0, np.stack([np.eye(4), _rx(10), _rx(-20), _rx(-35)]))
    assert (i, tilt) == (2, 0.0)
    assert gn.top_down(CAM0, np.stack([np.eye(4), _rx(10)])) == (0, 20.0)
    # 10° da una parte e dall'altra: pari merito al decimo di grado, vince la prima
    assert gn.top_down(CAM0, np.stack([_rx(-10), _rx(-30)])) == (0, 10.0)


def test_label_nel_formato_di_bench(tmp_path):
    label = np.zeros((30, 40), np.uint8)
    label[3:8, 1:11] = 29  # obj_id 28
    label[20:25, 30:34] = 5  # obj_id 4
    lab = gn.labels(label, "graspnet_0160_0000.png")
    assert (lab["width"], lab["height"]) == (40, 30)
    assert [(i["id"], i["label"]) for i in lab["instances"]] == [(1, "graspnet_004"), (2, "graspnet_028")]
    assert lab["instances"][1]["box"] == [1, 3, 11, 8]

    f = tmp_path / "graspnet_0160_0000.json"
    f.write_text(json.dumps(lab))
    gts = load_labels(f)
    assert len(gts) == 2 and all(gt.parent is None for gt in gts)
    assert [g.mask_area(gt.mask_rle) for gt in gts if gt.mask_rle] == [20, 50]
