"""Cuore geometrico: tiling, rimappatura coordinate, overlap, RLE.

Usato da discovery, segmentation, reconcile ed eval. Nessuna dipendenza dagli
altri moduli del package: qui non entra logica di dominio.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from pycocotools import mask as _coco_mask

from object_finder.types import Box, Tile

# Gli stub di typeshed vogliono il TypedDict `_EncodedRLE` (counts str | bytes, e box e
# poligoni in int); qui gli RLE sono dict con counts str, e i box ndarray float. Il
# confine con pycocotools è solo in questo modulo, e i test di test_rle lo coprono.
coco_mask: Any = _coco_mask

TILE = 1024
STRIDE = 768
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}  # quel che `load_image` apre


def _starts(extent: int, tile: int, stride: int) -> list[int]:
    """Origini dei tile lungo un asse. Ultima allineata al bordo, senza duplicati."""
    if extent <= tile:
        return [0]
    return sorted({min(s, extent - tile) for s in range(0, extent, stride)})


def _cores(starts: list[int], tile: int, extent: int) -> list[tuple[int, int]]:
    """Intervalli di proprietà: partizionano [0, extent) senza buchi né overlap.

    Il confine fra due tile vicini cade a metà della loro banda di overlap.
    """
    edges = [0]
    edges += [((a + tile) + b) // 2 for a, b in zip(starts, starts[1:])]
    edges.append(extent)
    return list(zip(edges, edges[1:]))


def tiles(size: tuple[int, int], tile: int = TILE, stride: int = STRIDE) -> list[Tile]:
    """Griglia di tile per un'immagine (W, H)."""
    w, h = size
    xs, ys = _starts(w, tile, stride), _starts(h, tile, stride)
    cx, cy = _cores(xs, tile, w), _cores(ys, tile, h)
    out = []
    for (y, (cy0, cy1)) in zip(ys, cy):
        for (x, (cx0, cx1)) in zip(xs, cx):
            out.append(
                Tile(
                    index=len(out),
                    crop_box=(x, y, min(x + tile, w), min(y + tile, h)),
                    core_box=(cx0, cy0, cx1, cy1),
                )
            )
    return out


def to_global(box: Box, offset: tuple[int, int]) -> Box:
    ox, oy = offset
    x0, y0, x1, y1 = box
    return (x0 + ox, y0 + oy, x1 + ox, y1 + oy)


def clip_box(box: Box, image: tuple[int, int]) -> Box:
    """Ritaglia il box ai limiti dell'immagine.

    `post_process_instance_segmentation` restituisce box che li superano di qualche
    pixel: la maschera viene ritagliata dalla tela, il box no. Senza questo un box finisce
    fuori dall'immagine e, usato come atteso in un test, il difetto si congela.
    """
    w, h = image
    x0, y0, x1, y1 = box
    return (max(0, min(x0, w)), max(0, min(y0, h)), max(0, min(x1, w)), max(0, min(y1, h)))


def centroid(box: Box) -> tuple[float, float]:
    x0, y0, x1, y1 = box
    return ((x0 + x1) / 2, (y0 + y1) / 2)


def contains(outer: Box, point: tuple[float, float]) -> bool:
    """Half-open: il punto sul bordo destro/basso appartiene al tile successivo."""
    x0, y0, x1, y1 = outer
    px, py = point
    return x0 <= px < x1 and y0 <= py < y1


def touches_crop_edge(box: Box, crop: Box, image: tuple[int, int], slack: int = 2) -> bool:
    """Vero se il box tocca un bordo del ritaglio che non è anche bordo dell'immagine.

    Il ritaglio è quello di un tile, o l'unione di più tile: dopo una cucitura il campo
    visivo non è più quello di un tile solo, e l'oggetto è un frammento se corre fino al
    bordo di ciò che il **gruppo** ha visto, non fino al bordo del ritaglio di un suo membro.
    """
    w, h = image
    x0, y0, x1, y1 = box
    cx0, cy0, cx1, cy1 = crop
    return (
        (x0 <= cx0 + slack and cx0 > 0)
        or (y0 <= cy0 + slack and cy0 > 0)
        or (x1 >= cx1 - slack and cx1 < w)
        or (y1 >= cy1 - slack and cy1 < h)
    )


def box_iou(a: Box, b: Box) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter == 0:
        return 0.0
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / area


def box_ios(a: Box, b: Box) -> float:
    """Prefiltro economico prima dell'IoS sulle maschere."""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter == 0:
        return 0.0
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return inter / smaller if smaller else 0.0


def mask_ios(a: dict, b: dict) -> float:
    """Intersezione / area della maschera più piccola.

    IoU non riconosce il contenimento: una maschera parziale al bordo tile e la
    maschera intera dello stesso oggetto danno IoU basso. IoS lo vede.
    """
    inter = float(coco_mask.area(coco_mask.merge([a, b], intersect=True)))
    smaller = min(float(coco_mask.area(a)), float(coco_mask.area(b)))
    return inter / smaller if smaller else 0.0


def mask_coverage(a: dict, b: dict) -> float:
    """Quanta parte di `a` cade dentro `b`. Asimmetrica, a differenza di IoS.

    In RLE, non in denso: sulle 693 detection di una foto 4096x3072 sono 0.03 s
    contro 24 s, con risultato identico bit a bit.
    """
    area = float(coco_mask.area(a))
    if not area:
        return 0.0
    return float(coco_mask.area(coco_mask.merge([a, b], intersect=True))) / area


def _as_str(rle: dict) -> dict:
    """`coco_mask.merge` restituisce `counts` in bytes; il resto del progetto lo vuole str."""
    counts = rle["counts"]
    return {**rle, "counts": counts.decode("ascii") if isinstance(counts, bytes) else counts}


def mask_and(a: dict, b: dict) -> dict:
    return _as_str(coco_mask.merge([a, b], intersect=True))


def mask_union(a: dict, b: dict) -> dict:
    return _as_str(coco_mask.merge([a, b], intersect=False))


def box_to_rle(box: Box, size: tuple[int, int]) -> dict:
    """Rettangolo pieno → RLE, senza passare da una tela densa.

    Su 4096x3072 una tela booleana sono 12 MB per rettangolo: qui non se ne alloca
    nessuna, e serve solo la geometria del box.
    """
    w, h = size
    x0, y0, x1, y1 = clip_box(box, size)
    if x1 <= x0 or y1 <= y0:
        x0 = y0 = x1 = y1 = 0
    # ndarray e non lista: con una lista `frPyObjects` legge quattro numeri come un
    # poligono degenere invece che come un box.
    bb = np.array([[x0, y0, x1 - x0, y1 - y0]], dtype=np.float64)
    return _as_str(coco_mask.frPyObjects(bb, h, w)[0])


def box_hull(boxes: Sequence[Box]) -> Box:
    """Il box più piccolo che li contiene tutti."""
    return (
        min(b[0] for b in boxes), min(b[1] for b in boxes),
        max(b[2] for b in boxes), max(b[3] for b in boxes),
    )


def box_intersection(a: Box, b: Box) -> Box | None:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None


def mask_iou(a: dict, b: dict) -> float:
    return float(coco_mask.iou([a], [b], [0])[0][0])


def mask_area(rle: dict) -> int:
    return int(coco_mask.area(rle))


def encode_mask(mask: np.ndarray) -> dict:
    """Booleana HxW → RLE COCO compresso. `counts` in str, per il JSON."""
    rle = coco_mask.encode(np.asfortranarray(mask.astype(np.uint8)))
    rle["counts"] = rle["counts"].decode("ascii")
    return rle


def decode_mask(rle: dict) -> np.ndarray:
    rle = {**rle, "counts": rle["counts"].encode("ascii") if isinstance(rle["counts"], str) else rle["counts"]}
    return coco_mask.decode(rle).astype(bool)


def paste_mask(mask: np.ndarray, offset: tuple[int, int], image: tuple[int, int]) -> np.ndarray:
    """Maschera di un tile → tela a dimensione immagine."""
    w, h = image
    ox, oy = offset
    out = np.zeros((h, w), dtype=bool)
    mh, mw = mask.shape
    out[oy : oy + mh, ox : ox + mw] = mask
    return out


def encode_mask_at(mask: np.ndarray, offset: tuple[int, int], image: tuple[int, int]) -> dict:
    """`encode_mask(paste_mask(mask, offset, image))`, senza la tela.

    Su 4096x3072 la tela sono 12 MB da allocare e codificare per **ogni** detection:
    74 ms l'una, e su una foto densa (1153 detection) più di metà del tempo dello stage
    2. Qui si trovano i cambi 0↔1 nella maschera piccola e si traducono in indici della
    tela, nell'ordine per colonne di COCO. Stesso RLE byte per byte (test in test_rle).
    """
    w, h = image
    ox, oy = offset
    mh, mw = mask.shape
    if (mw, mh) == image:  # la passata full: nessuna tela da evitare, e qui coco è più veloce
        return encode_mask(mask)
    col = np.zeros((mw, mh + 2), dtype=np.int8)  # una riga per colonna, zeri ai due capi
    col[:, 1:-1] = mask.T
    c, r = np.nonzero(np.diff(col, axis=1))  # ordinati per colonna, poi per riga
    t = (ox + c).astype(np.int64) * h + oy + r
    # Una maschera alta quanto la tela chiude una colonna esattamente dove apre la
    # successiva: fine e inizio cadono sullo stesso indice e non sono un cambio.
    dup = np.flatnonzero(t[1:] == t[:-1])
    t = np.delete(t, np.concatenate([dup, dup + 1]))
    counts = np.diff(np.concatenate([[0], t, [w * h]]))
    if len(counts) > 1 and counts[-1] == 0:  # finisce sull'ultimo pixel: niente run di zeri
        counts = counts[:-1]
    return _as_str(coco_mask.frPyObjects({"size": [h, w], "counts": counts.tolist()}, h, w))


def mask_to_box(mask: np.ndarray) -> Box:
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return (0, 0, 0, 0)
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def _hull(points: np.ndarray) -> list[tuple[int, int]]:
    """Monotone chain. points: (N, 2) come (x, y)."""
    pts = sorted({(int(x), int(y)) for x, y in points})
    if len(pts) < 3:
        return pts

    def half(seq):
        out: list[tuple[int, int]] = []
        for p in seq:
            while len(out) >= 2:
                (x0, y0), (x1, y1) = out[-2], out[-1]
                if (x1 - x0) * (p[1] - y0) - (y1 - y0) * (p[0] - x0) > 0:
                    break
                out.pop()
            out.append(p)
        return out[:-1]

    return half(pts) + half(reversed(pts))


def convex_hull_mask(mask: np.ndarray) -> np.ndarray:
    """Scafo convesso di una maschera.

    Serve per la ROI: la maschera del tavolo è il legno *visibile fra* gli oggetti,
    quindi gli oggetti stessi ci cadono fuori. Il tavolo è convesso: lo scafo è il
    modello giusto, non un'approssimazione. Il riempimento dei buchi no — fallirebbe
    sugli oggetti appoggiati sul bordo, dove il buco non è racchiuso.
    """

    rows = np.nonzero(mask.any(axis=1))[0]
    if rows.size == 0:
        return mask
    pts = []
    for y in rows:
        xs = np.nonzero(mask[y])[0]
        pts += [(xs[0], y), (xs[-1], y)]
    poly = _hull(np.array(pts))
    if len(poly) < 3:
        return mask
    canvas = Image.new("1", (mask.shape[1], mask.shape[0]), 0)
    ImageDraw.Draw(canvas).polygon(poly, fill=1)
    return np.array(canvas, dtype=bool)


def load_image(path: Path) -> Image.Image:
    """Apre una foto nel sistema di coordinate canonico del progetto: **i pixel come
    stanno nel file**, ignorando il tag EXIF di orientamento.

    Misurato, non assunto. Queste foto sono riprese dall'alto: la fotocamera punta
    lungo la gravità, quindi l'accelerometro non può dedurre l'imbardata e il tag è
    tirato a indovinare. Prova: stessa sessione, stesso tavolo, `foto.jpg` dichiara
    orientation **6** e le altre tre dichiarano **3**. Se il tag significasse qualcosa
    sarebbero d'accordo.

    Applicarlo non aiuta e su questa foto peggiora: a vocabolario fisso, il frame del
    sensore dà 76 istanze e 9 annidamenti, quello ruotato dall'EXIF 70 e 3.

    Quel che conta davvero è la **coerenza**: un browser l'EXIF lo applica sempre, e
    mostrerebbe la foto in un orientamento diverso da quello in cui box e maschere sono
    stati calcolati. Per questo l'editor serve una ri-codifica senza EXIF, allineata a
    ciò che si legge qui.

    Unico punto in cui una foto entra nel progetto: box, maschere, tile e annotazioni
    vivono tutti in questo frame.
    """
    return Image.open(path).convert("RGB")


def polygon_area(poly: Sequence[float]) -> float:
    """Area con la formula di Gauss. `poly` è piatto: [x0, y0, x1, y1, …]."""
    pts = list(zip(poly[0::2], poly[1::2]))
    return (
        abs(sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1]))) / 2
    )


def _crosses(a, b, c, d) -> bool:
    """I segmenti ab e cd si intersecano propriamente (estremi condivisi esclusi)."""

    def side(p, q, r):
        v = (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
        return (v > 0) - (v < 0)

    if a in (c, d) or b in (c, d):
        return False
    return side(a, b, c) * side(a, b, d) < 0 and side(c, d, a) * side(c, d, b) < 0


def polygon_self_intersects(poly: Sequence[float]) -> bool:
    """Un poligono che si attraversa non ha un dentro/fuori definito.

    `pycocotools` non lo rifiuta: lo rasterizza comunque, con un risultato arbitrario.
    Quindi il controllo va fatto prima, e va fatto qui.
    """
    pts = list(zip(poly[0::2], poly[1::2]))
    edges = list(zip(pts, pts[1:] + pts[:1]))
    return any(
        _crosses(*e, *f) for i, e in enumerate(edges) for f in edges[i + 2 :]
    )


def polygon_to_rle(poly: Sequence[float], size: tuple[int, int]) -> dict:
    """Poligono chiuso → RLE COCO compresso. `size` è (larghezza, altezza).

    Solleva `ValueError` con il motivo: il browser dà il riscontro immediato, ma
    l'autorità è qui — un poligono degenere o auto-intersecante che arrivasse al
    ground truth ci resterebbe.

    Non gestisce i buchi: più poligoni COCO sono un'**unione**, non "anello esterno
    meno buchi". Se servissero, serve un'altra rappresentazione.
    """
    w, h = size
    if len(poly) % 2 or len(poly) < 6:
        raise ValueError("servono almeno 3 vertici")
    if any(not np.isfinite(v) for v in poly):
        raise ValueError("coordinate non finite")
    pts = list(zip(poly[0::2], poly[1::2]))
    if any(p == q for p, q in zip(pts, pts[1:] + pts[:1])):
        raise ValueError("vertici consecutivi coincidenti")
    if len(set(pts)) < 3:
        raise ValueError("servono almeno 3 vertici distinti")
    if any(not (0 <= x <= w and 0 <= y <= h) for x, y in pts):
        raise ValueError("vertici fuori dall'immagine")  # frPyObjects li ritaglierebbe in silenzio
    if polygon_self_intersects(poly):
        raise ValueError("il poligono si attraversa")
    # dopo l'auto-intersezione: un papillon simmetrico ha area di Gauss nulla, e
    # «si attraversa» dice al disegnatore molto di più di «area nulla».
    if polygon_area(poly) <= 0:
        raise ValueError("vertici allineati: area nulla")
    rle = coco_mask.merge(coco_mask.frPyObjects([list(poly)], h, w))
    if coco_mask.area(rle) == 0:
        raise ValueError("il poligono non copre nessun pixel")
    return {"size": list(rle["size"]), "counts": rle["counts"].decode()}
