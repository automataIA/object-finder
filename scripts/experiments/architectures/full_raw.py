"""Il pass intero di A2 senza soglia di SAM 3, per i segnali del trigger.

Sperimentale: il pacchetto object_finder non importa niente da qui.

Stesse frasi (`arch.py phrases`), stessi concetti e stessa passata full di `arch.py a2`, ma
per ogni prompt salva score e box di tutti i candidati sopra --threshold, anche quelli
sotto la soglia di istanza (0.5): sono i candidati deboli che il trigger può guardare.
Niente maschere: a 0.05 i candidati sono migliaia e a piena risoluzione non stanno in RAM.

  uv run python full_raw.py IMMAGINI --phrases out/arch/phrases-8b-d2s.json --out DIR
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from arch import ROI, candidates, resolve
from loguru import logger

from object_finder import geometry as g
from object_finder import segmentation
from object_finder.types import Vocabulary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+", type=Path)
    ap.add_argument("--phrases", type=Path, required=True, help="frasi già raccolte con `arch.py phrases`")
    ap.add_argument("--out", type=Path, required=True, help="un JSON per foto")
    ap.add_argument("--threshold", type=float, default=0.05)
    a = ap.parse_args()

    # al posto delle istanze, i candidati sopra --threshold senza maschera
    segmentation._instances = lambda o, i, size: [(None, *c) for c in candidates(o, i, size, a.threshold)]
    vocab = Vocabulary.load(Path("vocabulary.yaml"))
    cache = json.loads(a.phrases.read_text())
    seg = segmentation.Segmenter()
    a.out.mkdir(parents=True, exist_ok=True)
    for p in a.images:
        img = g.load_image(p)
        concepts = resolve(cache[p.stem]["passes"][:1], vocab)
        pairs = [(c.display_label, q) for c in concepts for q in c.segmentation_prompts]
        pairs += [(ROI, q) for q in vocab.roi_prompts]
        found = seg.detect(seg.embed(img), [q for _, q in pairs], img.size)
        res = {
            "image": p.name,
            "size": list(img.size),
            "threshold": a.threshold,
            "concepts": [c.display_label for c in concepts],
            "prompts": [
                {"label": lab, "prompt": q, "candidates": [[round(s, 4), *b] for _, b, s in f]}
                for (lab, q), f in zip(pairs, found)
            ],
        }
        (a.out / f"{p.stem}.json").write_text(json.dumps(res))
        logger.info(
            "{}: {} concetti, {} candidati sopra {}", p.name, len(concepts), sum(map(len, found)), a.threshold
        )


if __name__ == "__main__":
    main()
