"""L'editor ascolta su 127.0.0.1, ma il browser che lo usa visita anche altri siti.

Una pagina qualsiasi può mandare un POST a 127.0.0.1 (CSRF) o far risolvere un suo
dominio su 127.0.0.1 e leggere le risposte (DNS rebinding). Server vero su porta
effimera: il controllo sta negli header, e va provato sugli header veri.
"""

import http.client
import json
import threading
from http.server import ThreadingHTTPServer

import pytest

from object_finder.annotate import Handler


@pytest.fixture
def port():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_address[1]
    server.shutdown()
    server.server_close()


def call(port, method, path, headers, body=b""):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    conn.request(method, path, body=body, headers=headers)
    r = conn.getresponse()
    return r.status, json.loads(r.read() or b"{}")


def own(port, **extra):
    return {"Host": f"127.0.0.1:{port}", "Content-Type": "application/json", **extra}


def test_la_pagina_dell_editor_passa(port):
    headers = own(port, Origin=f"http://localhost:{port}")
    headers["Host"] = f"localhost:{port}"
    assert call(port, "POST", "/api/nessuna", headers, b"{}")[0] == 404


def test_client_senza_origin_passa(port):
    """curl e script non mandano `Origin`: non sono un'altra pagina del browser."""
    assert call(port, "POST", "/api/nessuna", own(port), b"{}")[0] == 404


def test_origin_estranea_rifiutata(port):
    status, body = call(port, "POST", "/api/save", own(port, Origin="https://evil.example"), b"{}")
    assert status == 403
    assert "Origin" in body["error"]


def test_host_estraneo_rifiutato_anche_in_lettura(port):
    """DNS rebinding: il dominio dell'attaccante punta a 127.0.0.1, l'Host resta il suo."""
    status, body = call(port, "GET", "/api/state", {"Host": f"evil.example:{port}"})
    assert status == 403
    assert "Host" in body["error"]


def test_post_da_form_html_rifiutato(port):
    """Un form cross-site può mandare solo text/plain, urlencoded o multipart."""
    headers = own(port, **{"Content-Type": "text/plain"})
    assert call(port, "POST", "/api/save", headers, b"{}")[0] == 403


def test_json_rotto_e_400_non_crash(port):
    status, body = call(port, "POST", "/api/save", own(port), b"{non json")
    assert status == 400
    assert "JSON" in body["error"]
