"""Proprietà del tiling. Se una di queste cade, il dedup dello stage 3 conta male."""

import numpy as np
import pytest

from object_finder.geometry import (
    box_ios,
    centroid,
    clip_box,
    contains,
    encode_mask,
    mask_coverage,
    mask_ios,
    mask_to_box,
    paste_mask,
    tiles,
    to_global,
    touches_crop_edge,
)

FOTO = (4096, 3072)


def test_griglia_foto_reale():
    ts = tiles(FOTO)
    assert len(ts) == 20  # 5x4, come da piano
    for t in ts:
        x0, y0, x1, y1 = t.crop_box
        assert (x1 - x0, y1 - y0) == (1024, 1024)


def test_crop_dentro_immagine():
    for t in tiles(FOTO):
        x0, y0, x1, y1 = t.crop_box
        assert 0 <= x0 < x1 <= FOTO[0]
        assert 0 <= y0 < y1 <= FOTO[1]


def test_core_dentro_crop():
    for t in tiles(FOTO):
        cx0, cy0, cx1, cy1 = t.core_box
        x0, y0, x1, y1 = t.crop_box
        assert x0 <= cx0 < cx1 <= x1
        assert y0 <= cy0 < cy1 <= y1


@pytest.mark.parametrize("size", [FOTO, (4096, 3072), (3000, 2000), (900, 700), (1024, 1024)])
def test_core_partiziona_immagine(size):
    """Ogni pixel appartiene a esattamente un tile. Niente buchi, niente doppi."""
    w, h = size
    owned = np.zeros((h, w), dtype=np.int16)
    for t in tiles(size):
        x0, y0, x1, y1 = t.core_box
        owned[y0:y1, x0:x1] += 1
    assert owned.min() == 1 and owned.max() == 1


def test_ownership_esclusiva_su_punti():
    """Un centroide qualsiasi è autorevole per un solo tile."""
    ts = tiles(FOTO)
    rng = np.random.default_rng(0)
    for _ in range(500):
        p = (float(rng.integers(0, FOTO[0])), float(rng.integers(0, FOTO[1])))
        assert sum(contains(t.core_box, p) for t in ts) == 1


def test_to_global_ricostruisce_coordinate():
    """Box globale → locale al tile → to_global = box di partenza."""
    ts = tiles(FOTO)
    rng = np.random.default_rng(1)
    for _ in range(300):
        gx0 = int(rng.integers(0, FOTO[0] - 60))
        gy0 = int(rng.integers(0, FOTO[1] - 60))
        gbox = (gx0, gy0, gx0 + 50, gy0 + 40)
        t = next(t for t in ts if contains(t.core_box, centroid(gbox)))
        ox, oy = t.offset
        local = (gbox[0] - ox, gbox[1] - oy, gbox[2] - ox, gbox[3] - oy)
        assert to_global(local, t.offset) == gbox


def test_oggetto_piccolo_interamente_in_un_tile():
    """Overlap 256 px: un oggetto <=256 px sta intero in almeno un tile.

    È la ragione per cui frammenti di bordo si possono scartare invece di cucire.
    """
    ts = tiles(FOTO)
    rng = np.random.default_rng(2)
    for _ in range(300):
        s = int(rng.integers(4, 256))
        x0 = int(rng.integers(0, FOTO[0] - s))
        y0 = int(rng.integers(0, FOTO[1] - s))
        b = (x0, y0, x0 + s, y0 + s)
        assert any(
            t.crop_box[0] <= b[0] and t.crop_box[1] <= b[1]
            and b[2] <= t.crop_box[2] and b[3] <= t.crop_box[3]
            for t in ts
        )


def test_touches_crop_edge():
    t = tiles(FOTO)[6]  # tile interno
    x0, y0, x1, y1 = t.crop_box
    assert touches_crop_edge((x0, y0 + 300, x0 + 40, y0 + 340), t.crop_box, FOTO)
    assert not touches_crop_edge((x0 + 300, y0 + 300, x0 + 340, y0 + 340), t.crop_box, FOTO)
    corner = tiles(FOTO)[0]  # tocca i bordi reali dell'immagine
    assert not touches_crop_edge((0, 0, 40, 40), corner.crop_box, FOTO)


def test_box_ios_contenimento():
    grande = (0, 0, 100, 100)
    dentro = (10, 10, 20, 20)
    assert box_ios(grande, dentro) == 1.0
    assert box_ios(grande, (200, 200, 210, 210)) == 0.0


def test_mask_ios_contenimento_e_frammenti():
    """Il caso che rompe IoU: clip dentro contenitore, e mezza maschera al bordo."""
    contenitore = np.zeros((200, 200), bool)
    contenitore[20:180, 20:180] = True
    clip = np.zeros((200, 200), bool)
    clip[100:112, 100:110] = True
    assert mask_ios(encode_mask(contenitore), encode_mask(clip)) == pytest.approx(1.0)

    intera = np.zeros((200, 200), bool)
    intera[50:150, 50:90] = True
    meta = np.zeros((200, 200), bool)
    meta[50:150, 50:70] = True
    assert mask_ios(encode_mask(intera), encode_mask(meta)) == pytest.approx(1.0)


def test_paste_mask_e_box():
    m = np.zeros((1024, 1024), bool)
    m[10:30, 40:70] = True
    full = paste_mask(m, (768, 1536), FOTO)
    assert full.shape == (3072, 4096)
    assert mask_to_box(full) == (768 + 40, 1536 + 10, 768 + 70, 1536 + 30)


def test_clip_box():
    """`post_process_instance_segmentation` dà box che escono dall'immagine di qualche
    pixel: la maschera la ritaglia la tela, il box no."""
    assert clip_box((2566, 2366, 4108, 3080), FOTO) == (2566, 2366, 4096, 3072)
    assert clip_box((-5, -1, 100, 100), FOTO) == (0, 0, 100, 100)
    assert clip_box((10, 10, 90, 90), FOTO) == (10, 10, 90, 90)   # dentro: non tocca nulla


def test_mask_coverage_e_asimmetrica():
    """Il punto per cui non basta IoS: «quanto di A sta in B» ≠ «quanto di B sta in A»."""
    piano = np.zeros((200, 200), bool)
    piano[0:100, :] = True
    oggetto = np.zeros((200, 200), bool)
    oggetto[75:175, 0:100] = True          # 2 500 px su 10 000 dentro il piano

    a, b = encode_mask(oggetto), encode_mask(piano)
    assert mask_coverage(a, b) == pytest.approx(0.25)
    assert mask_coverage(b, a) == pytest.approx(0.125)   # 2 500 su 20 000
    assert mask_coverage(encode_mask(np.zeros((200, 200), bool)), b) == 0.0
