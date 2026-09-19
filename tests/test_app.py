"""Interfaccia web: impostazioni, controlli del setup, anteprima. Senza browser né GPU.

Gradio è un extra (`uv sync --extra app`): senza, i test si saltano.
"""

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("gradio")

from object_finder import app  # noqa: E402
from object_finder import geometry as g  # noqa: E402
from object_finder.types import Instance, Inventory  # noqa: E402


@pytest.fixture
def config(tmp_path, monkeypatch):
    path = tmp_path / "object-finder" / "settings.json"
    monkeypatch.setattr(app, "CONFIG", path)
    for k in ("OBJECT_FINDER_VLM", "OBJECT_FINDER_MMPROJ", "OBJECT_FINDER_VLM_URL",
              "OBJECT_FINDER_VLM_MODEL", "OBJECT_FINDER_VLM_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    return path


def test_senza_file_valgono_le_variabili_della_cli(config, monkeypatch):
    assert app.Settings.load().backend == "none"
    monkeypatch.setenv("OBJECT_FINDER_VLM_URL", "http://localhost:11434/v1")
    assert app.Settings.load().backend == "server"


def test_salva_e_rilegge(config):
    app.Settings("server", url="http://localhost:11434/v1", model="qwen3-vl:8b").save()
    assert app.Settings.load() == app.Settings("server", url="http://localhost:11434/v1", model="qwen3-vl:8b")


def test_la_chiave_non_finisce_nel_file(config, monkeypatch):
    monkeypatch.setenv("OBJECT_FINDER_VLM_API_KEY", "sk-segreta")
    s = app.Settings("server", url="https://api.example.com/v1/")
    s.save()
    assert "sk-segreta" not in config.read_text()
    assert s.endpoint().api_key == "sk-segreta"
    assert s.endpoint().url == "https://api.example.com/v1"


def test_file_rovinato_non_blocca_l_avvio(config):
    config.parent.mkdir(parents=True)
    config.write_text('{"backend": "gguf", "campo_sconosciuto": 1}')
    assert app.Settings.load().backend == "none"


def test_gguf_mancanti(tmp_path):
    out = app.check_vlm(app.Settings("gguf", vlm=str(tmp_path / "no.gguf")), 45, app.EN)
    assert out.count("❌") == 2  # modello e mmproj


def test_server_remoto_avvisa(monkeypatch):
    monkeypatch.setattr(app, "list_models", lambda ep: ["a", "b"])
    out = app.check_vlm(app.Settings("server", url="https://api.example.com/v1"), 45, app.EN)
    assert "photos will be sent there" in out
    assert "Pick a model" in out
    local = app.check_vlm(app.Settings("server", url="http://localhost:11434/v1", model="a"), 45, app.EN)
    assert "sent there" not in local and "Pick a model" not in local


def test_stesse_chiavi_nelle_due_lingue():
    assert app.EN.keys() == app.IT.keys()
    for k in app.EN:
        assert app.EN[k].count("{") == app.IT[k].count("{"), k


def test_anteprima_una_maschera_per_etichetta():
    img = Image.new("RGB", (400, 200))
    boxes = [(0, 0, 10, 10), (20, 20, 40, 40), (100, 100, 150, 150)]
    labels = ["cable", "cable", "box"]
    inst = []
    for i, (b, lab) in enumerate(zip(boxes, labels)):
        m = np.zeros((200, 400), bool)
        m[b[1] : b[3], b[0] : b[2]] = True
        inst.append(Instance(id=i, display_label=lab, box=b, mask_rle=g.encode_mask(m), score=0.9))
    small, notes, colours = app.preview(img, Inventory("x.jpg", 400, 200, inst))
    assert small.size == (400, 200)  # sotto DISPLAY: non si rimpicciolisce
    assert [n for _, n in notes] == ["cable ×2", "box ×1"]
    assert notes[0][0].sum() == 100 + 400
    assert set(colours) == {"cable ×2", "box ×1"}


def test_la_pagina_si_costruisce(config):
    import gradio as gr

    demo = app.build()
    tabs = {b.id for b in demo.blocks.values() if isinstance(b, gr.Tab)}
    steps = {b.id for b in demo.blocks.values() if isinstance(b, gr.Step)}
    assert tabs == {"find", "setup"} and steps == {0, 1, 2, 3}


def test_niente_telemetria(config):
    assert app.build().analytics_enabled is False  # la pagina è locale: nessuna chiamata a casa


def test_lingua_del_sistema(monkeypatch):
    for k in ("LC_ALL", "LC_MESSAGES", "LANG"):
        monkeypatch.delenv(k, raising=False)
    assert app.language() is app.EN
    monkeypatch.setenv("LANG", "it_IT.UTF-8")
    assert app.language() is app.IT
    monkeypatch.setenv("LC_ALL", "en_US.UTF-8")  # LC_ALL vince su LANG, come in POSIX
    assert app.language() is app.EN

