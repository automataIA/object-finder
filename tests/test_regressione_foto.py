"""Regressione sulla foto vera, senza GPU.

`--skip-discovery` salta Qwen ma **riesegue SAM**: non congela niente. Qui lo stage 2 di
`foto.jpg` è su disco — 693 detection e 3 maschere ROI — così la riconciliazione si
verifica in modo deterministico e ripetibile.

Le firme attese sono una fotografia del comportamento corrente, non un ground truth: non
provano che l'inventario sia *giusto*, provano che non cambia di nascosto. Per
rigenerarle dopo una modifica voluta, rieseguire la pipeline e riscrivere i due file in
`tests/fixtures/`.
"""

import json
from pathlib import Path

import pytest

from object_finder import stage2 as cache
from object_finder.reconcile import reconcile

FIX = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def stage2():
    s = cache.load(FIX / "foto_stage2.json")
    return s.dets, s.roi, s.size


@pytest.fixture(scope="module")
def istanze(stage2):
    dets, roi, size = stage2
    return reconcile(dets, roi, size)


def test_lo_zaino_e_intero(istanze):
    """Il difetto che ha motivato la copertura di maschera.

    Il centroide del box cadeva fuori dallo scafo convesso — che si ritira proprio sotto
    lo zaino, perché è lo zaino a nascondere il legno che lo estenderebbe — e delle
    quattro detection che contenevano l'oggetto intero non ne sopravviveva nessuna. In
    output restava il frammento del tile 18, tagliato sul bordo del tile a x=3334.

    Il box atteso è cambiato quando la cucitura è entrata in servizio, e in meglio. Prima
    lo rappresentava la detection full: SAM 3 riceve l'immagine intera ridotta ÷4.06,
    quindi il suo contorno ha un quanto di ~4 px — ed è esattamente l'ordine di grandezza
    dello scarto (8, 4, 2, 0 px). Ora lo rappresenta l'unione dei frammenti dei tile 18 e
    19, che il modello ha visto a risoluzione nativa.
    """
    zaini = [i for i in istanze if i.display_label == "backpack"]

    assert len(zaini) == 1
    assert zaini[0].box == (2558, 2362, 4094, 3072)
    assert "stitched" in zaini[0].flags
    # Cucito: i due frammenti insieme coprono l'oggetto fin dove il gruppo ha visto.
    assert "fragment" not in zaini[0].flags
    assert "full_only" not in zaini[0].flags   # ha conferme da tile: il flag mentirebbe


def test_nessun_box_esce_dall_immagine(istanze, stage2):
    w, h = stage2[2]

    assert not [i for i in istanze if i.box[0] < 0 or i.box[1] < 0 or i.box[2] > w or i.box[3] > h]


def test_le_altre_istanze_non_si_muovono(istanze):
    """Contare le istanze non basta: una fusione e uno split si compensano nel totale."""
    byid = {i.id: i for i in istanze}
    viste = sorted(
        [i.display_label, list(i.box), sorted(i.flags),
         None if i.parent_id is None else byid[i.parent_id].display_label]
        for i in istanze
    )
    attese = json.loads((FIX / "foto_instances.json").read_text())

    assert viste == attese
