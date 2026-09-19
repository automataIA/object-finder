"""Le metriche devono distinguere errori che il conteggio confonde.

Il caso che motiva tutto: 4 oggetti reali, 3 trovati + 1 duplicato → conteggio 4 e
metrica di conteggio perfetta, con dentro un'omissione e un'allucinazione.
"""

from object_finder.eval.metrics import GT, evaluate
from object_finder.types import Instance


def inst(i, box, label="clip", parent=None, candidates=()):
    return Instance(
        id=i, display_label=label, box=box, mask_rle={}, score=0.9,
        candidate_labels=list(candidates), parent_id=parent,
    )


def gt(i, box, label="clip", parent=None, flags=()):
    return GT(id=i, label=label, box=box, parent=parent, flags=list(flags))


A, B, C, D = (0, 0, 40, 40), (100, 0, 140, 40), (200, 0, 240, 40), (300, 0, 340, 40)


def test_perfetto():
    d = evaluate([inst(0, A), inst(1, B)], [gt(0, A), gt(1, B)])
    assert (d["precision"], d["recall"], d["f1"]) == (1.0, 1.0, 1.0)


def test_conteggio_giusto_ma_inventario_sbagliato():
    """3 su 4 trovati + 1 duplicato: il conteggio dice 4, le metriche no."""
    preds = [inst(0, A), inst(1, B), inst(2, C), inst(3, (2, 2, 42, 42))]
    d = evaluate(preds, [gt(0, A), gt(1, B), gt(2, C), gt(3, D)])
    assert d["count_mae"] == 0.0  # il conteggio si autoinganna
    assert d["recall"] == 0.75 and d["precision"] == 0.75
    assert d["duplicate_rate"] > 0
    assert d["fn"] == 1


def test_fusione_penalizzata():
    """Una maschera che inghiotte due oggetti adiacenti: uno appaiato, l'altro fuso."""
    vicino = (40, 0, 80, 40)
    d = evaluate([inst(0, (0, 0, 80, 40))], [gt(0, A), gt(1, vicino)])
    assert d["recall"] == 0.5
    assert d["merge_rate"] == 0.5


def test_fusione_visibile_anche_senza_nessun_appaiamento():
    """Il caso peggiore: la maschera fusa non raggiunge IoU 0.5 con nessuno dei due.

    Con una definizione di fusione legata alle predizioni appaiate, qui merge_rate
    sarebbe 0 e l'errore sparirebbe dal report.
    """
    d = evaluate([inst(0, (0, 0, 140, 40))], [gt(0, A), gt(1, B)])
    assert d["recall"] == 0.0
    assert d["merge_rate"] == 1.0


def test_recall_per_fascia_di_dimensione():
    piccolo, grande = (0, 0, 20, 20), (100, 0, 400, 300)
    d = evaluate([inst(0, grande)], [gt(0, piccolo), gt(1, grande)])
    assert d["recall_by_size"]["tiny"] == 0.0
    assert d["recall_by_size"]["large"] == 1.0


def test_label_sbagliata_non_tocca_la_geometria():
    d = evaluate([inst(0, A, label="bottiglia")], [gt(0, A, label="clip")])
    assert d["f1"] == 1.0
    assert d["label_accuracy"] == 0.0


def test_label_candidata_vale():
    d = evaluate([inst(0, A, label="bottiglia", candidates=["clip"])], [gt(0, A, label="clip")])
    assert d["label_accuracy"] == 1.0


def test_flag_ignore_esclude_dal_calcolo():
    d = evaluate([inst(0, A)], [gt(0, A), gt(1, B, flags=["ignore"])])
    assert d["n_gt"] == 1 and d["recall"] == 1.0


def test_nesting():
    preds = [inst(0, A, parent=1), inst(1, (0, 0, 300, 300), label="scatola")]
    gts = [gt(0, A, parent=1), gt(1, (0, 0, 300, 300), label="scatola")]
    assert evaluate(preds, gts)["nesting_accuracy"] == 1.0

    sbagliato = [inst(0, A, parent=None), inst(1, (0, 0, 300, 300), label="scatola")]
    assert evaluate(sbagliato, gts)["nesting_accuracy"] == 0.0


def test_matching_uno_a_uno():
    """Due predizioni sullo stesso oggetto: una sola può appaiarsi."""
    d = evaluate([inst(0, A), inst(1, (1, 1, 41, 41))], [gt(0, A)])
    assert d["tp"] == 1 and d["fp"] == 1


def test_nesting_indipendente_dall_ordine():
    """L'ordine della lista GT non deve cambiare il risultato.

    Prima del fix `parent` veniva confrontato con un *indice* di lista mentre
    `bootstrap` ci scriveva un *id* di predizione: invertire le GT portava
    `nesting_accuracy` da 1.0 a 0.0 senza che nulla fosse cambiato.
    """
    preds = [inst(0, A, parent=1), inst(1, (0, 0, 300, 300), label="scatola")]
    gts = [gt(0, A, parent=1), gt(1, (0, 0, 300, 300), label="scatola")]
    assert evaluate(preds, gts)["nesting_accuracy"] == 1.0
    assert evaluate(preds, list(reversed(gts)))["nesting_accuracy"] == 1.0


def test_nesting_regge_id_non_contigui():
    """Cancellare un'istanza in mezzo lascia buchi negli id: le relazioni restano.

    È esattamente ciò che fa il tasto «cancella» dell'editor.
    """
    preds = [inst(7, A, parent=42), inst(42, (0, 0, 300, 300), label="scatola")]
    gts = [gt(7, A, parent=42), gt(42, (0, 0, 300, 300), label="scatola")]
    assert evaluate(preds, gts)["nesting_accuracy"] == 1.0


def test_annidamento_inventato_viene_punito():
    """Dichiarare un genitore dove la GT è radice è un errore, non un'astensione."""
    gts = [gt(0, A), gt(1, (0, 0, 300, 300), label="scatola")]
    onesto = [inst(0, A), inst(1, (0, 0, 300, 300), label="scatola")]
    assert evaluate(onesto, gts)["nesting_accuracy"] is None  # niente da misurare

    inventa = [inst(0, A, parent=1), inst(1, (0, 0, 300, 300), label="scatola")]
    assert evaluate(inventa, gts)["nesting_accuracy"] == 0.0


def test_aggregate_e_micro_non_macro():
    """Una foto con 1 oggetto non deve pesare quanto una con 9.

    `recall_by_size` e `nesting_accuracy` erano macro-mediati sulle foto pur
    dichiarando la micro-media.
    """
    from object_finder.eval.metrics import aggregate

    def tiny(k):
        return (k * 50, 0, k * 50 + 20, 20)  # area 400 -> fascia "tiny"

    persa = evaluate([], [gt(0, tiny(0))])                                  # 0 / 1
    trovate = evaluate(
        [inst(k, tiny(k)) for k in range(9)], [gt(k, tiny(k)) for k in range(9)]
    )                                                                        # 9 / 9
    agg = aggregate([persa, trovate])
    assert agg["recall_by_size"]["tiny"] == 0.9  # 9/10, non la media (0.0 + 1.0)/2


def _rle(box, size=(400, 100)):
    import numpy as np

    from object_finder import geometry as g

    m = np.zeros((size[1], size[0]), bool)
    m[box[1]:box[3], box[0]:box[2]] = True
    return g.encode_mask(m)


def test_mask_ap_class_agnostic():
    """Perfetto = 1.0 anche con la label sbagliata; metà trovata ≈ 0.5 (101 punti COCO)."""
    import pytest

    from object_finder.eval.metrics import mask_ap

    boxes = [A, B, C, D]
    gts = [GT(id=k, label="clip", box=b, mask_rle=_rle(b)) for k, b in enumerate(boxes)]
    preds = [
        Instance(id=k, display_label="molletta", box=b, mask_rle=_rle(b), score=0.9)
        for k, b in enumerate(boxes)
    ]
    assert mask_ap([(preds, gts, (400, 100))])["mask_ap"] == pytest.approx(1.0)
    assert mask_ap([(preds[:2], gts, (400, 100))])["mask_ap50"] == pytest.approx(51 / 101, abs=1e-3)


def test_bootstrap_ci_sotto_tre_foto_non_esiste():
    from object_finder.eval.metrics import bootstrap_ci

    d = evaluate([inst(0, A)], [gt(0, A)])
    assert bootstrap_ci([d, d]) is None


def test_bootstrap_ci_contiene_la_stima():
    from object_finder.eval.metrics import aggregate, bootstrap_ci

    buona, persa = evaluate([inst(0, A)], [gt(0, A)]), evaluate([], [gt(0, A)])
    foto = [buona, buona, persa, buona]
    ci = bootstrap_ci(foto)
    assert ci is not None
    lo, hi = ci
    assert 0.0 <= lo <= aggregate(foto)["f1"] <= hi <= 1.0
    assert lo < hi
