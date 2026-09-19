"""Cache dello stage 2: le detection grezze di SAM 3, su disco.

La riconciliazione è deterministica e gira in secondi su CPU; SAM 3 no. Con le
detection congelate ogni variante dello stage 3 — soglie, ablation, baseline — si
misura senza GPU e sulle stesse identiche maschere: la differenza fra due righe della
tabella è la riconciliazione, non il rumore di una seconda inferenza.

Il formato è quello di `tests/fixtures/foto_stage2.json`, più un `meta` facoltativo.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from object_finder.types import Detection

SUFFIX = ".stage2.json"


@dataclass(slots=True)
class Stage2:
    image: str
    size: tuple[int, int]
    dets: list[Detection]
    roi: list[Detection]
    meta: dict = field(default_factory=dict)  # concetti, tempi: tutto ciò che non è geometria


def _det(o: dict) -> Detection:
    d: dict[str, Any] = {**o, "box": tuple(o["box"])}
    return Detection(**d)


def save(s: Stage2, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "image": s.image,
                "size": list(s.size),
                "dets": [asdict(d) for d in s.dets],
                "roi": [asdict(d) for d in s.roi],
                "meta": s.meta,
            },
            ensure_ascii=False,
        )
    )


def load(path: Path) -> Stage2:
    d = json.loads(path.read_text())
    return Stage2(
        image=d["image"],
        size=(int(d["size"][0]), int(d["size"][1])),
        dets=[_det(o) for o in d["dets"]],
        roi=[_det(o) for o in d["roi"]],
        meta=d.get("meta", {}),
    )


def path_for(cache_dir: Path, stem: str) -> Path:
    return cache_dir / f"{stem}{SUFFIX}"
