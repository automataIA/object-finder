"""Orchestrazione degli stage.

I due modelli non sono mai coresidenti: llama-server occupa ~10 GB di picco, SAM 3
~2 GB, e la 4070 ne ha 12. Il batch è **per stage**, non per immagine: caricare e
scaricare un modello per foto è spreco puro.
"""

from __future__ import annotations

import time
from contextlib import nullcontext
from pathlib import Path

from loguru import logger

from object_finder import geometry as g
from object_finder import output, stage2
from object_finder.discovery import Endpoint, discover, llama_server
from object_finder.reconcile import reconcile
from object_finder.segmentation import Segmenter
from object_finder.types import Concept, Inventory, Vocabulary


def run(
    images: list[Path],
    out_dir: Path,
    vocab_path: Path = Path("vocabulary.yaml"),
    skip_discovery: bool = False,
    vlm: Path | None = None,
    mmproj: Path | None = None,
    stage2_dir: Path | None = None,
    endpoint: Endpoint | None = None,
) -> list[Inventory]:
    """`vlm`/`mmproj`: GGUF del modello e del proiettore visivo, servono solo con la discovery.
    `endpoint`: in alternativa, un server OpenAI-compatibile già attivo (Ollama, vLLM, LM
    Studio). Se sta sulla stessa GPU la VRAM la divide con SAM 3: qui non si può scaricare.

    `stage2_dir`: se dato, vi salva le detection grezze di ogni foto (`stage2.py`), che
    `bench --report` riusa per misurare ablation e baseline senza GPU.
    """
    vocab = Vocabulary.load(vocab_path)
    opened = {p: g.load_image(p) for p in images}
    seconds: dict[Path, dict[str, float]] = {p: {} for p in images}

    # --- stage 1: cosa c'è ---
    if skip_discovery:
        logger.info("discovery saltata: si usa il vocabolario seme ({} concetti)", len(vocab.concepts))
        per_image: dict[Path, list[Concept]] = {p: list(vocab.concepts) for p in images}
    else:
        if endpoint is not None:
            server = nullcontext(endpoint)
            if not endpoint.is_local():
                logger.warning("discovery su un server remoto: le foto escono da questa macchina ({})",
                               endpoint.url)
        elif vlm is not None and mmproj is not None:
            server = llama_server(vlm, mmproj)
        else:
            raise ValueError("la discovery vuole `vlm` e `mmproj`, o un `endpoint`, oppure skip_discovery=True")
        per_image = {}
        with server as ep:
            for p in images:
                t0 = time.perf_counter()
                img = opened[p]
                crops = [img.crop(t.crop_box) for t in g.tiles(img.size)]
                per_image[p] = discover(img, crops, vocab, ep)
                seconds[p]["discovery"] = time.perf_counter() - t0
                logger.info("{}: {} concetti in {:.0f}s", p.name, len(per_image[p]), seconds[p]["discovery"])

    # --- stage 2 + 3: dove, e chi è chi ---
    seg = Segmenter()
    out: list[Inventory] = []
    for p in images:
        img = opened[p]
        t0 = time.perf_counter()
        dets, roi = seg.segment(img, per_image[p], vocab.roi_prompts)
        t1 = time.perf_counter()
        instances = reconcile(dets, roi, img.size)
        seconds[p] |= {"segmentation": t1 - t0, "reconcile": time.perf_counter() - t1}
        logger.info(
            "{}: tempi {}", p.name, "  ".join(f"{k} {v:.1f}s" for k, v in seconds[p].items())
        )
        if stage2_dir is not None:
            meta = {
                "concepts": [c.display_label for c in per_image[p]],
                "discovery": not skip_discovery,
                "seconds": {k: round(v, 2) for k, v in seconds[p].items()},
            }
            stage2.save(stage2.Stage2(p.name, img.size, dets, roi, meta), stage2.path_for(stage2_dir, p.stem))
        inv = Inventory(image=p.name, width=img.size[0], height=img.size[1], instances=instances)
        output.write(inv, img, out_dir, p.stem)  # scritto prima della foto successiva
        out.append(inv)
    return out
