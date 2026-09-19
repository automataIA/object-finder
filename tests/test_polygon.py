"""Il poligono arriva dal browser: l'autorità sulla sua validità sta sul server."""

import pytest

from object_finder import geometry as g

SIZE = (100, 100)
QUADRATO = [10, 10, 30, 10, 30, 30, 10, 30]


def test_quadrato_valido():
    rle = g.polygon_to_rle(QUADRATO, SIZE)
    assert g.mask_to_box(g.decode_mask(rle)) == (10, 10, 30, 30)
    assert g.mask_area(rle) == 400


def test_area_e_indipendente_dal_verso():
    assert g.polygon_area(QUADRATO) == 400
    assert g.polygon_area(QUADRATO[::-1]) == 400  # invertito: stessa area


@pytest.mark.parametrize(
    "poly, motivo",
    [
        ([0, 0, 10, 10], "almeno 3 vertici"),
        ([0, 0, 10, 10, 20], "almeno 3 vertici"),
        ([0, 0, 10, 0, 20, 0], "area nulla"),          # allineati
        ([0, 0, 0, 0, 10, 0, 10, 10], "coincidenti"),  # doppio clic
        ([10, 10, 30, 10, 30, 30, 10, 30, 10, 10], "coincidenti"),  # chiuso a mano
        ([-5, 10, 30, 10, 30, 30], "fuori dall'immagine"),
        ([10, 10, 300, 10, 30, 30], "fuori dall'immagine"),
    ],
)
def test_poligoni_rifiutati(poly, motivo):
    with pytest.raises(ValueError, match=motivo):
        g.polygon_to_rle(poly, SIZE)


def test_papillon_rifiutato():
    """`frPyObjects` non lo rifiuta: rasterizza qualcosa di arbitrario."""
    papillon = [10, 10, 30, 30, 30, 10, 10, 30]
    assert g.polygon_self_intersects(papillon)
    with pytest.raises(ValueError, match="si attraversa"):
        g.polygon_to_rle(papillon, SIZE)


def test_concavo_accettato():
    """Una L non si attraversa: deve passare."""
    ell = [0, 0, 30, 0, 30, 10, 10, 10, 10, 30, 0, 30]
    assert not g.polygon_self_intersects(ell)
    assert g.mask_area(g.polygon_to_rle(ell, SIZE)) == 500
