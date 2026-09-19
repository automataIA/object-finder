"""RLE COCO compresso: round-trip e serializzabilità JSON."""

import json

import numpy as np

from object_finder.geometry import decode_mask, encode_mask, mask_area


def _masks():
    a = np.zeros((300, 400), bool)
    a[50:200, 100:250] = True
    b = np.zeros((300, 400), bool)  # vuota
    c = np.ones((300, 400), bool)  # piena
    rng = np.random.default_rng(3)
    d = rng.random((300, 400)) > 0.5  # peggior caso per l'RLE
    return [a, b, c, d]


def test_round_trip():
    for m in _masks():
        assert np.array_equal(decode_mask(encode_mask(m)), m)


def test_area_coerente():
    for m in _masks():
        assert mask_area(encode_mask(m)) == int(m.sum())


def test_serializzabile_json():
    rle = encode_mask(_masks()[0])
    assert isinstance(rle["counts"], str)
    assert np.array_equal(decode_mask(json.loads(json.dumps(rle))), _masks()[0])


def test_non_quadrata_orientamento():
    """Fortran order sbagliato = maschera trasposta e nessuno se ne accorge."""
    m = np.zeros((300, 400), bool)
    m[0:10, 0:200] = True  # striscia larga, non alta
    out = decode_mask(encode_mask(m))
    assert out.shape == (300, 400)
    assert np.array_equal(out, m)


def test_encode_mask_at_uguale_alla_tela():
    """Il percorso veloce deve dare lo **stesso** RLE di incollare e codificare: i casi
    limite sono le maschere che toccano i bordi della tela, dove i run di colonne vicine
    si saldano."""
    from object_finder.geometry import encode_mask_at, paste_mask

    img = (400, 300)
    rng = np.random.default_rng(7)
    casi = [(m, (50, 40)) for m in (x[:200, :250] for x in _masks())]
    casi += [
        (np.ones((300, 120), bool), (100, 0)),  # alta quanto la tela: colonne saldate
        (np.ones((300, 400), bool), (0, 0)),  # tutta la tela
        (np.zeros((300, 400), bool), (0, 0)),
        (rng.random((300, 50)) > 0.3, (350, 0)),  # sul bordo destro e fino in fondo
        (rng.random((80, 90)) > 0.5, (0, 0)),  # parte dal primo pixel
        (rng.random((60, 70)) > 0.5, (330, 240)),  # arriva all'ultimo pixel
    ]
    fine = np.zeros((60, 70), bool)
    fine[-1, -1] = True
    casi.append((fine, (330, 240)))  # un solo pixel, l'ultimo della tela
    for m, off in casi:
        atteso = encode_mask(paste_mask(m, off, img))
        assert encode_mask_at(m, off, img) == atteso, off
