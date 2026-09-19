"""La cache dello stage 2 è il dato su cui si misurano ablation e baseline: rileggerla
deve restituire esattamente ciò che la pipeline ha prodotto."""

from pathlib import Path

from object_finder import stage2

FIX = Path(__file__).parent / "fixtures" / "foto_stage2.json"


def test_la_fixture_esistente_si_carica():
    s = stage2.load(FIX)
    assert (s.image, s.size, len(s.dets), len(s.roi)) == ("foto.jpg", (4096, 3072), 693, 3)
    assert isinstance(s.dets[0].box, tuple)
    assert s.meta == {}  # le fixture precedono `meta`


def test_andata_e_ritorno(tmp_path):
    s = stage2.load(FIX)
    s.meta = {"discovery": False, "seconds": {"segmentation": 71.3}}
    p = stage2.path_for(tmp_path / "cache", "foto")
    stage2.save(s, p)
    back = stage2.load(p)
    assert p.name == "foto.stage2.json"
    assert back.dets == s.dets and back.roi == s.roi and back.meta == s.meta
