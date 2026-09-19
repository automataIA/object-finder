"""Stage 2 — dove sono TUTTE le istanze di ogni concetto.

SAM 3 in Promptable Concept Segmentation: data una frase breve, restituisce ogni
istanza con maschera, box e score. È il modello che *enumera*; Qwen3-VL non lo fa.

Tre cose rendono sostenibili le 21 passate per foto:
- l'immagine si codifica una volta per tile (`get_vision_features`), il testo una volta
  per prompt, e i prompt passano a blocchi di `BATCH` sullo stesso embedding;
- le maschere si scrivono su disco per immagine, non si accumulano;
- la maschera di un tile si codifica in RLE a dimensione immagine senza incollarla su
  una tela 4096x3072 (`geometry.encode_mask_at`): era più di metà del tempo.
"""

from __future__ import annotations

import numpy as np
import torch
from loguru import logger
from PIL import Image
from transformers import Sam3Model, Sam3Processor
from transformers.modeling_outputs import BaseModelOutputWithPooling
from transformers.models.sam3.modeling_sam3 import Sam3VisionEncoderOutput

from object_finder import geometry as g
from object_finder.types import Concept, Detection, Tile

# I `pyright: ignore` di questo modulo sono tutti sulle annotazioni di transformers:
# vuole FloatTensor/LongTensor (sottoclassi legacy) dove si passa un Tensor, e annota
# unioni con tuple o None dove, con `return_dict`, restituisce sempre l'output.

MODEL_ID = "facebook/sam3"
REVISION = "3c879f39826c281e95690f02c7821c4de09afae7"
THRESHOLD = 0.5  # confidenza istanza
MASK_THRESHOLD = 0.5  # binarizzazione maschera; si tara sull'eval, non a occhio
# prompt per forward: 1.22 → 0.75 s/tile sui 45 del vocabolario seme (RTX 4070), picco
# 3.8 GiB; a 16 non guadagna più e raddoppia la memoria, a 45 va in OOM
BATCH = 8


def _instances(o, i: int, size: tuple[int, int]) -> list[tuple[np.ndarray, g.Box, float]]:
    """Le istanze del prompt `i` del batch: i conti di `post_process_instance_segmentation`
    di transformers, nello stesso ordine, ma un prompt e una maschera alla volta.

    Quello di transformers calcola tutto il batch prima di restituirlo, con le maschere a
    dimensione immagine in int64: 100 MB l'una a 4096x3072. Sulla passata full di una foto
    con 60 concetti, 8 prompt insieme andavano in OOM.
    """
    scores = o.pred_logits[i].sigmoid()
    if o.presence_logits is not None:
        scores = scores * o.presence_logits[i].sigmoid()
    keep = scores > THRESHOLD
    w, h = size
    boxes = o.pred_boxes[i][keep] * torch.tensor([w, h, w, h]).to(o.pred_boxes.device)
    found = []
    for logits, b, sc in zip(o.pred_masks[i][keep], boxes.cpu().numpy(), scores[keep].cpu().numpy()):
        m = torch.nn.functional.interpolate(
            logits.sigmoid()[None, None], size=(h, w), mode="bilinear", align_corners=False
        )[0, 0] > MASK_THRESHOLD
        x0, y0, x1, y1 = (int(v) for v in b)
        found.append((m.cpu().numpy(), (x0, y0, x1, y1), float(sc)))
    return found


class Segmenter:
    def __init__(self, model_id: str = MODEL_ID, revision: str = REVISION, device: str = "cuda"):
        # senza `token=` huggingface_hub cerca da solo: HF_TOKEN, poi il login di
        # `hf auth login`. Il modello è gated: senza nessuno dei due, errore esplicito di HF.
        self.device = device
        self.processor = Sam3Processor.from_pretrained(model_id, revision=revision)
        self.model = (
            Sam3Model.from_pretrained(model_id, revision=revision, dtype=torch.float16)
            # gli stub di transformers tipizzano `.to` come se ricevesse il modello, non il device
            .to(device)  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
            .eval()
        )
        self._text: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        logger.info("SAM 3 caricato ({} parametri)", sum(p.numel() for p in self.model.parameters()))

    def embed(self, img: Image.Image):
        px = self.processor(images=img, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            return self.model.get_vision_features(pixel_values=px["pixel_values"].half())  # pyright: ignore[reportArgumentType]

    def text(self, prompts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """(attention_mask, feature) dei prompt. Il testo è lo stesso in ogni tile: si
        codifica una volta sola e resta in cache (16 KB a prompt)."""
        new = [p for p in dict.fromkeys(prompts) if p not in self._text]
        if new:
            enc = self.processor(text=new, return_tensors="pt").to(self.device)
            with torch.inference_mode():
                feats = self.model.get_text_features(
                    input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]  # pyright: ignore[reportArgumentType]
                ).pooler_output  # pyright: ignore[reportAttributeAccessIssue]
            self._text |= {p: (m, f) for p, m, f in zip(new, enc["attention_mask"], feats)}  # pyright: ignore[reportArgumentType]
        return (
            torch.stack([self._text[p][0] for p in prompts]),
            torch.stack([self._text[p][1] for p in prompts]),
        )

    def detect(
        self, embeds, prompts: list[str], size: tuple[int, int]
    ) -> list[list[tuple[np.ndarray, g.Box, float]]]:
        """Le istanze di ciascun prompt, BATCH prompt per forward sullo stesso embedding.

        size = (W, H) della porzione codificata.
        """
        if not prompts:
            return []
        attention, feats = self.text(prompts)
        out = []
        for s in range(0, len(prompts), BATCH):
            n = len(feats[s : s + BATCH])
            vision = Sam3VisionEncoderOutput(  # la stessa immagine per n prompt, senza copie
                fpn_hidden_states=tuple(t.expand(n, *t.shape[1:]) for t in embeds.fpn_hidden_states),
                fpn_position_encoding=tuple(
                    t.expand(n, *t.shape[1:]) for t in embeds.fpn_position_encoding
                ),
            )
            with torch.inference_mode():
                o = self.model(
                    vision_embeds=vision,
                    # transformers annota `FloatTensor` per dire "Tensor float": qui è fp16 su CUDA
                    text_embeds=BaseModelOutputWithPooling(pooler_output=feats[s : s + n]),  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
                    attention_mask=attention[s : s + n],
                )
            out += [_instances(o, i, size) for i in range(n)]
        return out

    def run_pass(
        self,
        crop: Image.Image,
        concepts: list[Concept],
        image_size: tuple[int, int],
        tile: Tile | None,
    ) -> list[Detection]:
        offset = tile.offset if tile else (0, 0)
        embeds = self.embed(crop)
        pairs = [(c, p) for c in concepts for p in c.segmentation_prompts]
        out: list[Detection] = []
        for (c, prompt), found in zip(pairs, self.detect(embeds, [p for _, p in pairs], crop.size)):
            for mask, box, score in found:
                gbox = g.clip_box(g.to_global(box, offset), image_size)
                out.append(
                    Detection(
                        prompt=prompt,
                        display_label=c.display_label,
                        box=gbox,
                        mask_rle=g.encode_mask_at(mask, offset, image_size),
                        score=score,
                        source="tile" if tile else "full",
                        tile_index=tile.index if tile else None,
                        authoritative=(
                            g.contains(tile.core_box, g.centroid(gbox)) if tile else True
                        ),
                        touches_inner_edge=(
                            g.touches_crop_edge(gbox, tile.crop_box, image_size) if tile else False
                        ),
                    )
                )
        return out

    def segment(
        self, img: Image.Image, concepts: list[Concept], roi_prompts: list[str]
    ) -> tuple[list[Detection], list[Detection]]:
        """Restituisce (detections, roi_detections).

        La ROI si prende **solo dalla passata full**: allo step 2 `table` dava 1 istanza
        nel full e 19 nei tile — ogni tile vede un pezzo di tavolo e lo chiama tavolo.
        """
        size = img.size
        roi_concept = Concept(display_label="__roi__", segmentation_prompts=roi_prompts)

        full = self.run_pass(img, [*concepts, roi_concept], size, None)  # un solo embedding
        roi = [d for d in full if d.display_label == roi_concept.display_label]
        dets = [d for d in full if d.display_label != roi_concept.display_label]
        logger.info("full: {} detection, {} roi", len(dets), len(roi))

        for t in g.tiles(size):
            crop = img.crop(t.crop_box)
            d = self.run_pass(crop, concepts, size, t)
            dets += d
            logger.info(
                "tile {}: {} detection ({} autorevoli)", t.index, len(d), sum(x.authoritative for x in d)
            )
        return dets, roi
