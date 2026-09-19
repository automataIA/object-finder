"""A2-8B-m (o A2-8B-D, --trigger weak) end-to-end, con i cambi di modello veri (tempi e2e in bench-architetture.md).

Sperimentale: il pacchetto object_finder non importa niente da qui.

`arch.py a2` misura il VLM a parte (frasi già raccolte): l'8B e SAM 3 non stanno insieme
in VRAM. Qui il batch va a fasi, ognuna col suo modello, come farebbe il prodotto:

  1. 8B, passata full di tutte le foto           (avvio di llama-server, poi stop)
  2. SAM 3, full + ROI di tutte le foto, trigger (carica, poi scarica)
  3. 8B, tile delle sole foto segnate            (secondo avvio, se ce n'è una)
  4. SAM 3, concetti nuovi sul full, poi i tile  (secondo caricamento)
  5. riconciliazione e output, come `find`

Il contro della baseline è `object-finder find` del prodotto: stesso output, stessi file.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import torch
from arch import ROI, full_pass, plan
from loguru import logger

from object_finder import geometry as g
from object_finder import output, stage2
from object_finder.discovery import discover, llama_server
from object_finder.reconcile import reconcile
from object_finder.segmentation import Segmenter
from object_finder.types import Concept, Inventory, Vocabulary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--vlm", type=Path, required=True)
    ap.add_argument("--mmproj", type=Path, required=True)
    ap.add_argument("--trigger", choices=["missing", "weak"], default="missing", help="`arch.plan`")
    a = ap.parse_args()

    phases: dict[str, float] = {}

    @contextmanager
    def fase(nome: str) -> Iterator[None]:
        t = time.perf_counter()
        yield
        phases[nome] = round(time.perf_counter() - t, 2)
        logger.info("fase {}: {:.1f}s", nome, phases[nome])

    vocab = Vocabulary.load(Path("vocabulary.yaml"))
    imgs = {p: g.load_image(p) for p in a.images}

    with fase("vlm-full"), llama_server(a.vlm, a.mmproj) as ep:
        concepts = {p: discover(img, [], vocab, ep) for p, img in imgs.items()}

    roi_c = Concept(display_label=ROI, segmentation_prompts=vocab.roi_prompts)
    dets, roi, trig, weak = {}, {}, {}, {}
    with fase("sam-full"):
        seg = Segmenter()
        for p, img in imgs.items():
            full, weak[p] = full_pass(seg, img, concepts[p], roi_c)
            roi[p] = [d for d in full if d.display_label == ROI]
            dets[p] = [d for d in full if d.display_label != ROI]
            trig[p] = plan(dets[p], concepts[p], img.size, a.trigger, weak[p])
        del seg  # la VRAM torna al VLM
        gc.collect()
        torch.cuda.empty_cache()
    tiled = [p for p in imgs if trig[p][0]]
    logger.info("{} foto su {} ai tile", len(tiled), len(imgs))

    if tiled:
        more = {}
        with fase("vlm-tile"), llama_server(a.vlm, a.mmproj) as ep:
            for p in tiled:
                crops = [imgs[p].crop(t.crop_box) for t in g.tiles(imgs[p].size)]
                more[p] = [c for c in discover(crops[0], crops[1:], vocab, ep) if c not in concepts[p]]
        with fase("sam-tile"):
            seg = Segmenter()
            for p in tiled:
                img = imgs[p]
                dets[p] += seg.run_pass(img, more[p], img.size, None)
                concepts[p] += more[p]
                for t in g.tiles(img.size):
                    dets[p] += seg.run_pass(img.crop(t.crop_box), concepts[p], img.size, t)

    with fase("reconcile+output"):
        for p, img in imgs.items():
            inv = Inventory(image=p.name, width=img.size[0], height=img.size[1],
                            instances=reconcile(dets[p], roi[p], img.size))
            _, n_small, missing = trig[p]
            meta = {"concepts": [c.display_label for c in concepts[p]], "discovery": True, "arch": "a2-e2e",
                    "trigger": a.trigger, "tiled": p in tiled, "small_at_sam": n_small, "missing": missing,
                    "weak_small": weak[p]}
            stage2.save(stage2.Stage2(p.name, img.size, dets[p], roi[p], meta),
                        stage2.path_for(a.out / "stage2", p.stem))
            output.write(inv, img, a.out, p.stem)

    (a.out / "phases.json").write_text(json.dumps(phases))


if __name__ == "__main__":
    main()
