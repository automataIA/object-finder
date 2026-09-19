"""Avvio di llama-server: «pronto» deve voler dire *llama-server* pronto.

Sulla macchina di sviluppo la 8080 era occupata da un'altra applicazione che risponde
200 a qualunque path. La pipeline la prendeva per il VLM e le mandava le foto.

E `ask`: la risposta del VLM, anche quando un loop la tronca a max_tokens.
"""

import json
import socket
import subprocess
from pathlib import Path

import httpx
import pytest
from PIL import Image

from object_finder.discovery import Endpoint, _free_port, _is_llama_ready, ask, llama_server


def resp(status, **kw):
    return httpx.Response(status, request=httpx.Request("GET", "http://127.0.0.1/health"), **kw)


def test_un_200_qualunque_non_e_llama_server():
    assert not _is_llama_ready(resp(200, html="<!doctype html><title>altro</title>"))


def test_json_estraneo_non_basta():
    assert not _is_llama_ready(resp(200, json={"healthy": True}))


def test_modello_in_caricamento():
    assert not _is_llama_ready(resp(503, json={"error": {"code": 503, "message": "Loading model"}}))


def test_pronto():
    assert _is_llama_ready(resp(200, json={"status": "ok"}))


def test_la_porta_scelta_e_libera():
    with socket.socket() as s:
        s.bind(("127.0.0.1", _free_port()))  # non solleva: nessuno la occupa


def test_prompt_cache_in_ram_limitata(monkeypatch):
    """Di default llama-server tiene fino a 8 GiB di prompt cache in RAM, ~140 MiB per
    richiesta con immagine: accanto a SAM 3 e al bench ha mandato in OOM un host da 32 GB."""
    seen = {}

    class Morto:
        returncode = 1

        def __init__(self, cmd, **kw):
            seen["cmd"] = cmd

        def poll(self):
            return 1

        def terminate(self):
            pass

        def wait(self, timeout=None):
            return 1

    monkeypatch.setattr(subprocess, "Popen", Morto)
    with pytest.raises(RuntimeError), llama_server(Path("m.gguf"), Path("mmproj.gguf"), port=1):
        pass
    cmd = seen["cmd"]
    assert cmd[cmd.index("--cache-ram") + 1] == "1024"


def vlm(content, finish="stop"):
    """Un client httpx che risponde come llama-server, e la richiesta che ha ricevuto."""
    seen = {}

    def handler(req):
        seen.update(json.loads(req.content))
        return httpx.Response(200, json={"choices": [{"finish_reason": finish, "message": {"content": content}}]})

    return httpx.Client(transport=httpx.MockTransport(handler)), seen


IMG = Image.new("RGB", (8, 8))


def test_risposta_completa():
    client, seen = vlm('{"objects": ["Box", "cable", "box"]}')
    assert ask(client, "http://vlm", IMG) == ["box", "cable"]
    assert seen["temperature"] == 0  # greedy: riproducibile


def test_risposta_troncata_tiene_le_voci_chiuse():
    client, _ = vlm('{"objects": ["box", "cable", "tool bench", "tool bo', finish="length")
    assert ask(client, "http://vlm", IMG) == ["box", "cable", "tool bench"]


def test_spazzatura_dopo_il_json():
    client, _ = vlm('{"objects": ["box"]}  }  }  }', finish="length")
    assert ask(client, "http://vlm", IMG) == ["box"]


def test_model_solo_se_dato():
    client, seen = vlm('{"objects": ["box"]}')
    ask(client, "http://vlm", IMG)
    assert "model" not in seen  # llama-server ne ha uno solo
    ask(client, "http://vlm", IMG, "qwen3-vl:8b")
    assert seen["model"] == "qwen3-vl:8b"  # Ollama, vLLM, LM Studio lo vogliono


def test_endpoint_locale_o_remoto():
    for url in ("http://127.0.0.1:8080/v1", "http://localhost:11434/v1", "http://192.168.1.20:8000/v1"):
        assert Endpoint(url).is_local(), url
    for url in ("https://api.example.com/v1", "http://8.8.8.8/v1", "http://gpu-box.lan/v1"):
        assert not Endpoint(url).is_local(), url  # un nome non si sa dove porta: remoto
