"""Tabella comparativa di bench-architetture.md: righe dei report di bench + tempi dai meta
stage2 (dev: solo foto, l'unica etichettata) + picco VRAM dai file .vram di run.sh."""

import json
import re
from pathlib import Path

OUT = Path("out/arch")
# (nome, dir stage2 dev, report dev, dir stage2 d2s, report d2s, vram prefix)
RUNS = [
    ("baseline: Qwen3-VL-8B → SAM 3", "out/dev-en/stage2", "out/dev-en/report", "out/d2s-v2/stage2", "out/d2s-v2/report", None),
    ("A1: Qwen3.5-2B → SAM 3", "out/arch/a1-dev/stage2", "out/arch/report-a1-dev", "out/arch/a1-d2s/stage2", "out/arch/report-a1-d2s", "a1"),
    ("A1-4B: Qwen3.5-4B → SAM 3", "out/arch/a1-4b-dev/stage2", "out/arch/report-a1-4b-dev", "out/arch/a1-4b-d2s/stage2", "out/arch/report-a1-4b-d2s", "a1-4b"),
    ("A2: 2B + planner adattivo", "out/arch/a2-dev/stage2", "out/arch/report-a2-dev", "out/arch/a2-d2s/stage2", "out/arch/report-a2-d2s", "a2"),
    ("A2-8B: 8B + planner (ablation)", "out/arch/a28-dev/stage2", "out/arch/report-a28-dev", "out/arch/a28-d2s/stage2", "out/arch/report-a28-d2s", "a28"),
    ("A2-8B-m: 8B + planner + trigger concetto mancante", "out/arch/a28m-dev/stage2", "out/arch/report-a28m-dev", "out/arch/a28m-d2s/stage2", "out/arch/report-a28m-d2s", "a28m"),
    ("A2-8B-D: 8B + planner + trigger candidati deboli (sviluppato su queste foto)", "out/arch/a28w-dev/stage2", "out/arch/report-a28w-dev", "out/arch/a28w-d2s/stage2", "out/arch/report-a28w-d2s", "a28w"),
    ("A2-4B-m: 4B + planner + trigger concetto mancante", "out/arch/a2-4b-m-dev/stage2", "out/arch/report-a2-4b-m-dev", "out/arch/a2-4b-m-d2s/stage2", "out/arch/report-a2-4b-m-d2s", "a2-4b-m"),
    ("B: 2B → GDINO ONNX → EViT-SAM", "out/arch/b-dev/stage2", "out/arch/report-b-dev", "out/arch/b-d2s/stage2", "out/arch/report-b-d2s", "b"),
    ("B-torch: 2B → GDINO PyTorch → EViT-SAM", "out/arch/b-torch-dev/stage2", "out/arch/report-b-torch-dev", "out/arch/b-torch-d2s/stage2", "out/arch/report-b-torch-d2s", "b-torch"),
    ("C: Florence-2 → EViT-SAM", "out/arch/c-dev/stage2", "out/arch/report-c-dev", "out/arch/c-d2s/stage2", "out/arch/report-c-d2s", "c"),
]
COLS = ["P", "R", "F1", "mask AP", "dup rate", "merge rate", "label acc"]


def row(report: Path, name: str) -> dict | None:
    f = report / "report.md"
    if not f.exists():
        return None
    head = None
    for line in f.read_text().splitlines():
        cells = [c.strip() for c in line.strip("|").split("|")]
        if cells[0] == "Variant" and head is None:
            head = [re.sub(r" \[.*\]", "", c) for c in cells]
        elif head and cells[0].strip("*") == name:
            return {h: re.sub(r" \[.*\]", "", c) for h, c in zip(head, cells)}
    return None


def recall_small(report: Path) -> str:
    f = report / "report.md"
    if not f.exists():
        return "–"
    sec = f.read_text().split("## Recall by object size")[1]
    for line in sec.splitlines():
        if line.startswith("| **object-finder (full)**"):
            return line.strip("|").split("|")[2].strip()
    return "–"


def secs(d: Path, only: str | None = None) -> tuple[float, int]:
    fs = sorted(Path(d).glob(f"{only or '*'}.stage2.json"))
    if not fs:
        return float("nan"), 0
    tot = [sum(v for k, v in json.loads(f.read_text())["meta"]["seconds"].items() if k != "reconcile") for f in fs]
    return sum(tot) / len(tot), len(fs)


def vram(prefix: str | None, s: str) -> str:
    f = OUT / f"{prefix}-{s}.vram" if prefix != "a1" else OUT / "a1.vram"
    if prefix is None or not f.exists():
        return "–"
    return str(max(int(x) for x in f.read_text().split() if x.strip().isdigit()))


for split, idx in (("dev (foto, 76 oggetti)", 1), ("D2S holdout (33 foto, 199 oggetti)", 3)):
    print(f"\n### {split}\n")
    print("| Architettura | " + " | ".join(COLS) + (" | top-level F1" if idx == 3 else " | recall small") + " | s/foto | picco VRAM MiB |")
    print("|---" * (len(COLS) + 4) + "|")
    for name, *paths, pre in RUNS:
        st, rep = Path(paths[idx - 1]), Path(paths[idx])
        r = row(rep, "object-finder (full)")
        if r is None:
            continue
        extra = row(rep, "top-level instances only")["F1"] if idx == 3 else recall_small(rep)
        s, n = secs(st, "foto" if idx == 1 else None)
        print(f"| {name} | " + " | ".join(r[c] for c in COLS) + f" | {extra} | {s:.1f} | {vram(pre, 'dev' if idx == 1 else 'd2s')} |")
