"""Scrittura dei risultati. Sempre su path locali: niente upload, mai."""

from __future__ import annotations

import colorsys
import hashlib
from pathlib import Path

import numpy as np
from loguru import logger
from PIL import Image, ImageDraw, ImageFont

from object_finder import geometry as g
from object_finder.types import Instance, Inventory


def _colour(label: str) -> tuple[int, int, int]:
    """`hash()` è randomizzato per processo: i colori cambiavano a ogni esecuzione,
    e l'editor deve poterli riprodurre. Serve un digest stabile."""
    h = (int(hashlib.sha256(label.encode()).hexdigest()[:8], 16) % 360) / 360
    r, gg, b = colorsys.hsv_to_rgb(h, 0.75, 1.0)
    return int(r * 255), int(gg * 255), int(b * 255)


def overlay(img: Image.Image, instances: list[Instance], path: Path) -> None:
    base = img.convert("RGB")
    tint = np.array(base, dtype=np.float32)
    for inst in instances:
        m = g.decode_mask(inst.mask_rle)
        tint[m] = 0.55 * tint[m] + 0.45 * np.array(_colour(inst.display_label), dtype=np.float32)

    out = Image.fromarray(tint.astype(np.uint8))
    draw = ImageDraw.Draw(out)
    size = max(14, img.size[0] // 120)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        font = ImageFont.load_default()

    for inst in instances:
        c = _colour(inst.display_label)
        draw.rectangle(inst.box, outline=c, width=max(2, img.size[0] // 900))
        tag = f"{inst.id} {inst.display_label}"
        if inst.parent_id is not None:
            tag += f" ⊂{inst.parent_id}"
        draw.text((inst.box[0] + 3, max(0, inst.box[1] - size - 3)), tag, fill=c, font=font)

    out.save(path)
    logger.info("overlay: {}", path)


def write(inv: Inventory, img: Image.Image, out_dir: Path, stem: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{stem}.json"
    inv.write(json_path)
    overlay(img, inv.instances, out_dir / f"{stem}.png")
    logger.info("inventario: {} ({} istanze)", json_path, len(inv.instances))
    return json_path


def summary(inv: Inventory) -> str:
    lines = [f"{inv.image}  {inv.width}x{inv.height}  {len(inv.instances)} istanze"]
    children = {}
    for i in inv.instances:
        if i.parent_id is not None:
            children.setdefault(i.parent_id, []).append(i)
    for label, n in inv.counts().items():
        lines.append(f"  {n:>3}  {label}")
    if children:
        lines.append(f"  {sum(len(v) for v in children.values())} istanze annidate in {len(children)} contenitori")
    return "\n".join(lines)
