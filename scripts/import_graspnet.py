"""Importa l'holdout del planner da GraspNet-1Billion `test_novel.zip` nel formato di `bench`.

GraspNet-1Billion (Fang et al., CVPR 2020): scene reali di tavolo con molti oggetti, 256
viste per scena da due camere, una label image per istanza. Licenza dichiarata dal sito:
"Creative Commons Attribution 4.0 Non Commercial License (BY-NC-SA)", uso non commerciale.
Immagini e label restano in `datasets/`, fuori da git.

La regola è fissata prima di qualunque run su queste scene (`bench-architetture.md`):

- tutte le scene di `test_novel`, 160–189;
- una sola camera, la RealSense, per tutte le scene;
- una vista per scena: quella con l'asse ottico più vicino alla verticale del tavolo, a pari
  merito al decimo di grado l'indice minore. La sceglie solo la geometria della camera: niente
  RGB, maschere, label o predizioni;
- una scena si esclude solo se ha file mancanti o corrotti, o RGB e label di misure diverse.

Le maschere vengono da `label/NNNN.png`: 0 è lo sfondo, `obj_id + 1` è l'istanza.

    uv run scripts/import_graspnet.py datasets/graspnet/test_novel.zip datasets/graspnet/holdout \\
        --list data/graspnet_holdout_v1.txt
"""

from __future__ import annotations

import argparse
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from object_finder import geometry as g

SCENES = range(160, 190)
CAMERA = "realsense"


def top_down(cam0_wrt_table: np.ndarray, camera_poses: np.ndarray) -> tuple[int, float]:
    """La vista più verticale e il suo angolo dalla verticale, in gradi.

    Posa della vista i nel sistema del tavolo: `cam0_wrt_table @ camera_poses[i]`, come in
    graspnetAPI. L'asse ottico è la z della camera; la z del tavolo è la normale, verso l'alto.
    """
    cos = -(cam0_wrt_table @ camera_poses)[:, 2, 2]  # 1 = guarda dritto in basso
    tilt = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))).round(1)  # al decimo, come nella lista
    i = int(np.argmin(tilt))  # a pari merito, l'indice minore
    return i, float(tilt[i])


def labels(label: np.ndarray, image: str) -> dict:
    """Il file di label di `bench` da una label image GraspNet."""
    h, w = label.shape
    instances = []
    for k, v in enumerate((int(v) for v in np.unique(label) if v), start=1):
        m = label == v
        instances.append(
            {
                "id": k,
                "label": f"graspnet_{v - 1:03d}",
                "box": list(g.mask_to_box(m)),
                "mask_rle": g.encode_mask(m),
                "parent": None,
                "flags": [],
            }
        )
    return {"image": image, "width": w, "height": h, "instances": instances}


def _npy(z: zipfile.ZipFile, name: str) -> np.ndarray:
    return np.load(io.BytesIO(z.read(name)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("zip", type=Path, help="test_novel.zip di GraspNet-1Billion")
    ap.add_argument("out", type=Path, help="immagini, label e split.yaml nel formato di bench")
    ap.add_argument("--list", type=Path, required=True, help="la lista delle viste scelte, da tenere in git")
    a = ap.parse_args()

    (a.out / "images").mkdir(parents=True, exist_ok=True)
    (a.out / "labels").mkdir(parents=True, exist_ok=True)
    z = zipfile.ZipFile(a.zip)
    chosen, rows, areas = [], [], []
    for s in SCENES:
        d = f"scene_{s:04d}/{CAMERA}/"
        try:
            i, tilt = top_down(_npy(z, d + "cam0_wrt_table.npy"), _npy(z, d + "camera_poses.npy"))
            rgb = z.read(f"{d}rgb/{i:04d}.png")
            label = np.asarray(Image.open(io.BytesIO(z.read(f"{d}label/{i:04d}.png"))))
            size = Image.open(io.BytesIO(rgb)).size
        except (KeyError, zipfile.BadZipFile, OSError) as e:  # file mancante o corrotto
            rows.append(f"# scene_{s:04d} esclusa: {e}")
            continue
        if size != label.shape[::-1]:
            rows.append(f"# scene_{s:04d} esclusa: rgb {size}, label {label.shape[::-1]}")
            continue
        stem = f"graspnet_{s:04d}_{i:04d}"
        (a.out / "images" / f"{stem}.png").write_bytes(rgb)
        lab = labels(label, f"{stem}.png")
        (a.out / "labels" / f"{stem}.json").write_text(json.dumps(lab, indent=1))
        chosen.append(stem)
        rows.append(f"scene_{s:04d} {i:04d} {tilt:.1f}")
        area = [g.mask_area(x["mask_rle"]) for x in lab["instances"]]
        areas += area
        print(
            f"scene_{s:04d}: vista {i:04d} a {tilt:.1f}° dalla verticale, {size[0]}x{size[1]}, "
            f"{len(area)} istanze, area min {min(area, default=0)} px"
        )

    a.list.write_text(
        f"# GraspNet-1Billion {a.zip.name} ({a.zip.stat().st_size} byte), camera {CAMERA}.\n"
        "# Una vista per scena, la più verticale (scripts/import_graspnet.py).\n"
        "# scena vista gradi-dalla-verticale\n" + "\n".join(rows) + "\n"
    )
    stems = "\n".join(f"  - {s}" for s in chosen)
    (a.out / "split.yaml").write_text(
        "# GraspNet-1Billion test_novel, holdout del planner (scripts/import_graspnet.py). Scelto\n"
        "# prima di qualunque run su queste scene: qui non si guarda né si tara niente finché\n"
        "# la variante del trigger non è congelata.\n"
        f"dev: []\nholdout:\n{stems}\n"
        "ground_truth: >-\n"
        "  GraspNet-1Billion test_novel instance label images (Fang et al., CVPR 2020), one\n"
        "  RealSense view per scene. Class-agnostic metrics only: GraspNet labels are object ids.\n"
    )
    ar = np.array(areas)
    print(
        f"{len(chosen)} scene su {len(SCENES)} in {a.out}; {ar.size} istanze, "
        f"sotto 32² px {int((ar < 32**2).sum())}, sotto 96² px {int((ar < 96**2).sum())}, "
        f"area mediana {int(np.median(ar)) if ar.size else 0} px"
    )


if __name__ == "__main__":
    main()
