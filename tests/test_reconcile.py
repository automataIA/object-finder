"""I casi che decidono se l'inventario è giusto. Costruiti a mano, niente modello.

Ognuno corrisponde a un modo documentato in cui la riconciliazione può sbagliare.
"""

import numpy as np
import pytest

from object_finder import geometry as g
from object_finder.reconcile import reconcile
from object_finder.types import Detection

SIZE = (2048, 1536)
TILES = g.tiles(SIZE)


def det(rect, label, prompt=None, source="full", tile=None, score=0.9):
    w, h = SIZE
    x0, y0, x1, y1 = rect
    m = np.zeros((h, w), bool)
    m[y0:y1, x0:x1] = True
    return Detection(
        prompt=prompt or label,
        display_label=label,
        box=rect,
        mask_rle=g.encode_mask(m),
        score=score,
        source=source,
        tile_index=tile.index if tile else None,
        authoritative=g.contains(tile.core_box, g.centroid(rect)) if tile else True,
        touches_inner_edge=g.touches_crop_edge(rect, tile.crop_box, SIZE) if tile else False,
    )


ROI = [det((100, 100, 1900, 1400), "__roi__")]


def labels(instances):
    return sorted(i.display_label for i in instances)


def test_contenimento_non_e_duplicazione():
    """IoS(clip, contenitore) = 1.0. Un dedup ingenuo cancella la clip."""
    contenitore = det((200, 200, 600, 600), "contenitore")
    clip = det((300, 300, 330, 320), "clip")
    inst = reconcile([contenitore, clip], ROI, SIZE)

    assert labels(inst) == ["clip", "contenitore"]
    figlio = next(i for i in inst if i.display_label == "clip")
    padre = next(i for i in inst if i.display_label == "contenitore")
    assert figlio.parent_id == padre.id
    assert padre.parent_id is None


def test_genitore_e_il_piu_piccolo_che_contiene():
    scatola = det((100, 100, 1000, 1000), "scatola")
    contenitore = det((200, 200, 600, 600), "contenitore")
    clip = det((300, 300, 330, 320), "clip")
    inst = reconcile([scatola, contenitore, clip], ROI, SIZE)

    by = {i.display_label: i for i in inst}
    assert by["clip"].parent_id == by["contenitore"].id
    assert by["contenitore"].parent_id == by["scatola"].id


def test_maschera_full_non_fonde_oggetti_adiacenti():
    """Due clip vicine sotto una maschera full grossolana restano due."""
    t = next(x for x in TILES if g.contains(x.core_box, (320.0, 320.0)))
    a = det((300, 300, 340, 340), "clip", source="tile", tile=t)
    b = det((360, 300, 400, 340), "clip", source="tile", tile=t)
    full = det((290, 290, 410, 350), "clip", score=0.95)

    inst = reconcile([a, b, full], ROI, SIZE)
    assert len(inst) == 2
    assert sorted(i.box for i in inst) == [(300, 300, 340, 340), (360, 300, 400, 340)]


def test_oggetto_a_cavallo_di_bordo_conta_una_volta():
    """Frammento nel tile che non lo possiede + oggetto intero nel tile che lo possiede."""
    intero = (1000, 400, 1100, 460)
    t0 = TILES[0]  # crop 0..1024: vede solo un pezzo
    t1 = next(x for x in TILES if g.contains(x.core_box, g.centroid(intero)))
    assert t0.index != t1.index

    frammento = det((1000, 400, 1024, 460), "pinza", source="tile", tile=t0)
    assert not frammento.authoritative  # centroide fuori dal core di t0
    buono = det(intero, "pinza", source="tile", tile=t1)
    assert buono.authoritative

    inst = reconcile([frammento, buono], ROI, SIZE)
    assert len(inst) == 1
    assert inst[0].box == intero


def test_oggetto_grande_resta_intero_e_non_diventa_un_frammento():
    """Lo zaino eccede il tile: il full è autorità, il pezzo di tile no."""
    grande = (700, 300, 1300, 900)
    t = next(x for x in TILES if g.contains(x.core_box, g.centroid(grande)))
    pezzo = det((768, 300, 1300, 900), "zaino", source="tile", tile=t)
    assert pezzo.touches_inner_edge
    full = det(grande, "zaino", score=0.8)

    inst = reconcile([pezzo, full], ROI, SIZE)
    assert len(inst) == 1
    assert inst[0].box == grande  # non il pezzo, benché avesse score più alto


def test_prompt_diversi_stesso_concetto_si_fondono():
    """`cable` e `wire` sullo stesso oggetto: una istanza, due conferme."""
    a = det((400, 400, 900, 430), "cavo", prompt="cable", score=0.9)
    b = det((402, 400, 898, 432), "cavo", prompt="wire", score=0.7)
    inst = reconcile([a, b], ROI, SIZE)

    assert len(inst) == 1
    assert {p["prompt"] for p in inst[0].provenance} == {"cable", "wire"}
    assert inst[0].score == pytest.approx(0.9)


def test_fuori_roi_scartato():
    sul_tavolo = det((300, 300, 340, 340), "clip")
    per_terra = det((10, 10, 60, 60), "clip")
    inst = reconcile([sul_tavolo, per_terra], ROI, SIZE)

    assert len(inst) == 1
    assert inst[0].box == (300, 300, 340, 340)


def test_a_cavallo_del_bordo_il_centroide_sbaglia():
    """La regressione vera: centro del box fuori dalla ROI, ma un quinto della maschera dentro.

    È il caso dello zaino. Lo scafo convesso si ritira sotto gli oggetti grandi appoggiati
    al bordo — sono loro a nascondere il legno che lo estenderebbe — e il centroide finisce
    fuori mentre una parte sostanziale dell'oggetto è ancora sul piano.
    """
    a_cavallo = det((300, 1360, 700, 1536), "zaino")   # 40 righe su 176 dentro la ROI
    assert not g.contains(ROI[0].box, g.centroid(a_cavallo.box))
    assert g.mask_coverage(a_cavallo.mask_rle, ROI[0].mask_rle) >= 0.20

    inst = reconcile([a_cavallo], ROI, SIZE)

    assert len(inst) == 1
    assert inst[0].box == (300, 1360, 700, 1536)


def test_soglia_di_copertura():
    """La soglia morde dove dice di mordere."""
    sotto = det((300, 1372, 700, 1536), "zaino")   # 28/164 = 0.171
    sopra = det((300, 1360, 700, 1536), "zaino")   # 40/176 = 0.227
    assert g.mask_coverage(sotto.mask_rle, ROI[0].mask_rle) < 0.20 <= g.mask_coverage(
        sopra.mask_rle, ROI[0].mask_rle
    )

    assert reconcile([sotto], ROI, SIZE) == []
    assert len(reconcile([sopra], ROI, SIZE)) == 1


def test_centroide_dentro_ma_maschera_quasi_tutta_fuori():
    """Il lato che può regredire, e serve una maschera irregolare per costruirlo.

    Un lembo sul tavolo e il corpo per terra: il *box* ha il centro dentro la ROI, la
    maschera no. Con rettangoli pieni questo caso non esiste — è il motivo per cui il
    test non usa `det`.
    """
    w, h = SIZE
    m = np.zeros((h, w), bool)
    m[1200:1240, 300:400] = True    # lembo dentro la ROI:   4 000 px
    m[1450:1530, 300:900] = True    # corpo fuori:          48 000 px
    ys, xs = np.nonzero(m)
    box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    d = Detection(
        prompt="zaino", display_label="zaino", box=box, mask_rle=g.encode_mask(m),
        score=0.9, source="full", authoritative=True,
    )
    assert g.contains(ROI[0].box, g.centroid(box))          # il centroide direbbe «dentro»
    assert g.mask_coverage(d.mask_rle, ROI[0].mask_rle) < 0.20

    assert reconcile([d], ROI, SIZE) == []


def test_maschera_vuota_non_divide_per_zero():
    vuota = det((300, 300, 300, 300), "clip")
    assert g.mask_area(vuota.mask_rle) == 0

    assert reconcile([vuota], ROI, SIZE) == []


def test_full_only_guarda_la_provenance_non_il_rappresentante():
    """Una full confermata da un tile non è «solo full»: il flag mentirebbe."""
    intero = (400, 400, 900, 900)
    t = next(x for x in TILES if g.contains(x.core_box, g.centroid(intero)))
    inst = reconcile([det(intero, "scatola"), det(intero, "scatola", source="tile", tile=t, score=0.8)], ROI, SIZE)

    assert len(inst) == 1
    assert "full_only" not in inst[0].flags

    solo_full = reconcile([det(intero, "scatola")], ROI, SIZE)
    assert "full_only" in solo_full[0].flags


def test_full_non_fa_da_ponte_fra_due_frammenti():
    """Due clip vicine, **entrambe** tagliate dal bordo inferiore del tile 0.

    La garanzia «full mai ponte» riposava sull'ordinamento, e l'ordinamento metteva la
    full davanti ai frammenti. Con due oggetti adiacenti entrambi tagliati non esiste
    nessuna vista intera che arrivi prima, quindi la full diventava rappresentante e li
    assorbiva tutti e due — `mask_ios(frammento, full) = 1.0` per costruzione. Ora le
    full non partecipano affatto al raggruppamento: arrivano dopo, e una che copre due
    gruppi si scarta.
    """
    a, b = (300, 500, 400, 1024), (410, 500, 510, 1024)
    t0 = next(x for x in TILES if g.contains(x.core_box, g.centroid(a)))
    fa, fb = det(a, "clip", source="tile", tile=t0), det(b, "clip", source="tile", tile=t0)
    assert fa.touches_inner_edge and fb.touches_inner_edge
    assert fa.authoritative and fb.authoritative
    full = det((300, 500, 510, 1024), "clip", score=0.95)

    inst = reconcile([fa, fb, full], ROI, SIZE)

    assert len(inst) == 2
    assert sorted(i.box for i in inst) == [a, b]


def test_merge_ambiguo_non_fa_da_ponte():
    """Due maschere adiacenti di area A e una full-unione di area 2A.

    IoS vale 1.0 con entrambe e il vecchio guardiano sul rapporto d'area passava esatto
    (A >= 0.5 * 2A), così la full le assorbiva trasformando due oggetti in uno con due
    label candidate. In IoU lo stesso caso vale 0.5 e non passa.
    """
    a, b = (700, 500, 800, 600), (800, 500, 900, 600)
    full = det((700, 500, 900, 600), "involucro", score=0.95)

    inst = reconcile([det(a, "clip"), det(b, "molletta"), full], ROI, SIZE)

    assert len(inst) == 3


def test_concetti_diversi_aree_simili_una_istanza_due_label():
    a = det((300, 300, 500, 500), "astuccio", score=0.8)
    b = det((305, 302, 498, 496), "portapenne", score=0.9)
    inst = reconcile([a, b], ROI, SIZE)

    assert len(inst) == 1
    assert sorted([inst[0].display_label, *inst[0].candidate_labels]) == ["astuccio", "portapenne"]


def test_fra_concetti_vince_lo_score_non_il_numero_di_prompt():
    """Su D2S «backpack» (prompt `backpack` e `bag`: due conferme) vinceva su «package»
    (una sola, ma piu' sicura) per un sacchetto di pasta."""
    zaino = [det((300, 300, 500, 500), "backpack", prompt=p, score=0.5) for p in ("backpack", "bag")]
    pacco = det((302, 302, 498, 498), "package", score=0.8)
    inst = reconcile([*zaino, pacco], ROI, SIZE)

    assert len(inst) == 1
    assert (inst[0].display_label, inst[0].candidate_labels) == ("package", ["backpack"])


def test_senza_roi_non_si_perde_tutto():
    d = det((300, 300, 340, 340), "clip")
    assert len(reconcile([d], [], SIZE)) == 1


def test_ablation_full_come_ponte_riproduce_il_vecchio_errore():
    """`Params(full_as_bridge=True)` serve al report: deve davvero rifondere le due clip,
    altrimenti la riga dell'ablation misura il nulla."""
    from object_finder.reconcile import Params

    t = next(x for x in TILES if g.contains(x.core_box, (320.0, 320.0)))
    a = det((300, 300, 340, 340), "clip", source="tile", tile=t)
    b = det((360, 300, 400, 340), "clip", source="tile", tile=t)
    full = det((290, 290, 410, 350), "clip", score=0.95)

    assert len(reconcile([a, b, full], ROI, SIZE)) == 2
    assert len(reconcile([a, b, full], ROI, SIZE, Params(full_as_bridge=True))) == 1


def test_ablation_senza_tile_tiene_solo_la_full():
    from object_finder.reconcile import Params

    t = next(x for x in TILES if g.contains(x.core_box, (320.0, 320.0)))
    solo_tile = det((300, 300, 340, 340), "clip", source="tile", tile=t)
    full = det((800, 800, 900, 900), "scatola")
    inst = reconcile([solo_tile, full], ROI, SIZE, Params(tiles=False))
    assert labels(inst) == ["scatola"]
