"""Bootstrap appaiato: intervallo sulla differenza fra run sulle stesse foto.

Sperimentale: il pacchetto object_finder non importa niente da qui.

`bench --report` dà un intervallo per run. Due intervalli di run diversi sulle stesse foto
non dicono quanto è certa la differenza fra i due: qui ogni ricampionamento delle foto usa
gli stessi indici per tutti i run, e l'intervallo è su Δ. Metriche top-level, come le
righe D2S e GraspNet di bench-architetture.md; stessa riconciliazione del bench.

  uv run python paired_ci.py DATA SPLIT NOME=DIR_STAGE2 NOME=DIR_STAGE2...
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from loguru import logger

from object_finder import stage2
from object_finder.eval.metrics import aggregate, evaluate, mask_ap
from object_finder.eval.report import ABLATIONS
from object_finder.eval.run import _split, load_labels

TOP = dict(ABLATIONS)["top-level instances only"]


def load(data: Path, split: str, d: Path) -> dict[str, tuple]:
    """stem → (`evaluate` della foto, ingresso di `mask_ap`), solo le foto con label."""
    labelled, out = set(_split(data, split)), {}
    for f in sorted(d.glob(f"*{stage2.SUFFIX}")):
        s = stage2.load(f)
        stem, lab = Path(s.image).stem, data / "labels" / f"{Path(s.image).stem}.json"
        if stem in labelled and lab.exists():
            preds, gts = TOP(s), load_labels(lab)
            out[stem] = (evaluate(preds, gts), (preds, gts, s.size))
    return out


def metrics(imgs: list[tuple]) -> dict[str, float]:
    agg = aggregate([e for e, _ in imgs])
    return {"F1": agg["f1"], "R": agg["recall"], "mask AP": mask_ap([m for _, m in imgs])["mask_ap"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("split")
    ap.add_argument("runs", nargs="+", help="NOME=DIR_STAGE2; ogni coppia dà il secondo meno il primo")
    ap.add_argument("-n", type=int, default=2000, help="ricampionamenti, come `bootstrap_ci`")
    a = ap.parse_args()

    logger.disable("object_finder.reconcile")
    runs = {name: load(a.data, a.split, Path(d)) for name, d in (r.split("=", 1) for r in a.runs)}
    stems = sorted(next(iter(runs.values())))
    assert all(sorted(r) == stems for r in runs.values()), "i run non hanno le stesse foto con label"
    rng = np.random.default_rng(0)
    idx = [rng.integers(0, len(stems), len(stems)) for _ in range(a.n)]  # gli stessi per tutti i run
    point = {name: metrics([r[s] for s in stems]) for name, r in runs.items()}
    boot = {name: [metrics([r[stems[i]] for i in ix]) for ix in idx] for name, r in runs.items()}

    keys, names = list(next(iter(point.values()))), list(runs)
    print(f"{len(stems)} foto, {a.n} ricampionamenti appaiati\n")
    for name in names:
        print(f"{name}: " + ", ".join(f"{k} {point[name][k]:.3f}" for k in keys))
    print("\n| Differenza | " + " | ".join(f"Δ{k} [95% CI]" for k in keys) + " |")
    print("|---" * (len(keys) + 1) + "|")
    for i, x in enumerate(names):
        for y in names[i + 1 :]:
            cells = []
            for k in keys:
                d = np.array([b[k] for b in boot[y]]) - np.array([b[k] for b in boot[x]])
                lo, hi = np.quantile(d, [0.025, 0.975])
                cells.append(f"{point[y][k] - point[x][k]:+.3f} [{lo:+.3f}, {hi:+.3f}]")
            print(f"| {y} − {x} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
