"""Il vocabolario visto dall'editor.

Due concetti possono condividere un *prompt* — è una query per SAM 3, non un nome.
Non possono condividere un **nome** senza che qualcuno se ne accorga: è la regola dei
vocabolari controllati (ANSI/NISO Z39.19), e qui la disambiguazione la fa l'annotatore.
"""

import pytest

from object_finder.annotate import _add_to_vocabulary, _vocabulary

# `objects:` resta l'ultima chiave di primo livello, come nel file vero: è lì che
# `_add_to_vocabulary` accoda un concetto nuovo.
BASE = """\
roi:
  segmentation_prompts: ["table"]

objects:
  - display_label: scatola di cartone
    segmentation_prompts: ["box"]
    aliases: [scatola]

  - display_label: scatola da scarpe
    segmentation_prompts: ["box"]

  - display_label: molletta per capelli
    segmentation_prompts: ["hair clip"]
    aliases: [molletta]
"""


@pytest.fixture
def vocab(tmp_path):
    p = tmp_path / "vocabulary.yaml"
    p.write_text(BASE)
    return p


def test_forma_di_un_solo_concetto(vocab):
    labels, forms = _vocabulary(vocab)
    assert forms["molletta"] == ["molletta per capelli"]
    assert labels == sorted(labels)


def test_prompt_condiviso_resta_ambiguo_e_ordinato(vocab):
    """`box` è prompt di due concetti: la lista li tiene entrambi, in ordine di file.

    L'ordine non è estetico — il primo è quello che sceglierebbe `Vocabulary.match`,
    così il client e la pipeline non possono divergere in silenzio.
    """
    _, forms = _vocabulary(vocab)
    assert forms["box"] == ["scatola di cartone", "scatola da scarpe"]


def test_alias_aggiunto_risolve(vocab):
    assert _add_to_vocabulary(vocab, "mollettina", "molletta per capelli") == "molletta per capelli"
    assert _vocabulary(vocab)[1]["mollettina"] == ["molletta per capelli"]


def test_voce_nuova_nasce_senza_prompt(vocab):
    """Il testo che funziona con SAM 3 si trova col probe: inventarlo qui è peggio
    che lasciarlo vuoto."""
    from object_finder.types import Vocabulary

    assert _add_to_vocabulary(vocab, "portapenne", None) == "portapenne"
    c = next(c for c in Vocabulary.load(vocab).concepts if c.display_label == "portapenne")
    assert c.segmentation_prompts == []


def test_forma_gia_nota_rifiutata(vocab):
    with pytest.raises(ValueError, match="già nel vocabolario"):
        _add_to_vocabulary(vocab, "molletta", None)


def test_genitore_inesistente_rifiutato(vocab):
    with pytest.raises(ValueError, match="non è una voce"):
        _add_to_vocabulary(vocab, "cosa", "inesistente")


def test_i_commenti_sopravvivono(tmp_path):
    """Si scrive come testo proprio per questo: un `yaml.safe_dump` li cancellerebbe."""
    p = tmp_path / "vocabulary.yaml"
    p.write_text('# perché il vocabolario è fatto così\n' + BASE)
    _add_to_vocabulary(p, "scatolone", "scatola di cartone")
    assert p.read_text().startswith("# perché il vocabolario è fatto così")
    assert '"scatolone"' in p.read_text()
