"""Stage 1 — cosa c'è nella scena.

Qwen3-VL risponde a *"cosa c'è?"*: vocabolario aperto, niente in input. Non gli si
chiede di contare né di localizzare — enumera istanze male. Quello è compito di SAM 3.

L'output è vincolato da json_schema (llama.cpp lo compila in GBNF): la struttura è
garantita, il significato no. La validazione semantica resta necessaria.

Il server è uno qualunque che parli l'API OpenAI e accetti `response_format` json_schema:
llama-server avviato da qui (`llama_server`), oppure Ollama, vLLM, LM Studio già attivi.
"""

from __future__ import annotations

import base64
import io
import ipaddress
import re
import socket
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from loguru import logger
from PIL import Image

from object_finder.types import Concept, Vocabulary

MAX_WORDS = 3

PROMPT = """List every distinct kind of physical object visible in this image.

Rules:
- One entry per KIND of object, not per instance. Do not count anything.
- Use the bare head noun, lowercase: "box", not "cardboard shoe box". Add a modifier \
only when the bare noun would be plainly wrong.
- Only name things you can actually see. Do not infer objects from context or from \
what usually accompanies them.
- Include small objects, partially hidden objects, objects lying on top of each other, \
and objects inside transparent or open containers.
- Every entry must be something that could be picked up and carried away on its own. If what you are looking at is attached to something larger, name the larger thing instead.
- Never read or transcribe text. A printed page is "document", whatever is written on it.
- Name objects, not materials, colours, surfaces, architecture, or flat printed markings such as what is drawn or written on a label or a package."""

SCHEMA = {
    "type": "object",
    "properties": {
        "objects": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 1,
            "maxItems": 60,
        }
    },
    "required": ["objects"],
    "additionalProperties": False,
}

_WORD = re.compile(r"^[a-z]+(?: [a-z]+)*$")


@dataclass(frozen=True)
class Endpoint:
    """Dove sta il VLM. `url` è la base OpenAI, `/v1` compreso.

    `model` serve ai server che ne tengono più d'uno (Ollama, vLLM, LM Studio);
    llama-server ne ha uno solo e lo ignora. `api_key` va solo nell'header.
    """

    url: str
    model: str | None = None
    api_key: str | None = None

    @property
    def headers(self) -> dict[str, str] | None:
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else None

    def is_local(self) -> bool:
        """Le foto restano su questa macchina o in LAN? Un nome che non è `localhost`
        conta come remoto: risolverlo qui non direbbe dove finisce davvero la foto."""
        host = urlsplit(self.url).hostname or ""
        if host == "localhost":
            return True
        try:
            ip = ipaddress.ip_address(host)
        except ValueError:
            return False
        return ip.is_loopback or ip.is_private


def _free_port() -> int:
    """Una porta libera, scelta dal kernel.

    Era fissa a 8080, ed è la porta di default di mezzo mondo: sulla macchina di sviluppo
    ci rispondeva un'altra applicazione, con 200 su `/health` (una SPA risponde 200 a
    tutto). La pipeline la prendeva per llama-server e le spediva le foto.
    """
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _is_llama_ready(r: httpx.Response) -> bool:
    """Pronto = 200 **e** il corpo di llama-server, non un 200 qualunque."""
    try:
        return r.status_code == 200 and r.json().get("status") == "ok"
    except ValueError:
        return False


@contextmanager
def llama_server(model: Path, mmproj: Path, port: int | None = None, timeout: float = 180.0) -> Iterator[Endpoint]:
    """Avvia llama-server e lo ferma all'uscita.

    Lo stage 2 ha bisogno della VRAM: il server non deve sopravvivere allo stage 1.
    """
    port = port or _free_port()
    cmd = [
        "llama-server", "-m", str(model), "--mmproj", str(mmproj),
        "-ngl", "99", "-c", "8192", "--port", str(port), "--host", "127.0.0.1",
        # Prompt cache in RAM: di default 8 GiB, inutili (nessuna richiesta si ripete).
        # 0 no: spegne anche --cache-idle-slots, la KV unificata si riempie e il server cade.
        "--cache-ram", "1024",
    ]
    logger.info("avvio llama-server: {}", " ".join(cmd))
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = f"http://127.0.0.1:{port}"
    try:
        deadline = time.time() + timeout
        while True:
            if proc.poll() is not None:
                raise RuntimeError(f"llama-server morto durante l'avvio (exit {proc.returncode})")
            try:
                if _is_llama_ready(httpx.get(f"{url}/health", timeout=2.0)):
                    break
            except httpx.HTTPError:
                pass
            if time.time() > deadline:
                raise TimeoutError(f"llama-server non pronto entro {timeout:.0f}s")
            time.sleep(1.0)
        logger.info("llama-server pronto su {}", url)
        yield Endpoint(f"{url}/v1")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
        logger.info("llama-server fermato")


def _data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=95)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def _clean(raw: list[str]) -> list[str]:
    """La grammatica garantisce la forma, non il contenuto."""
    out = []
    for s in raw:
        p = " ".join(s.lower().strip().strip(".,;:").split())
        if not p or len(p.split()) > MAX_WORDS or not _WORD.match(p):
            continue
        if p not in out:
            out.append(p)
    return out


def ask(client: httpx.Client, url: str, img: Image.Image, model: str | None = None) -> list[str]:
    r = client.post(
        f"{url}/chat/completions",
        json={
            **({"model": model} if model else {}),
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": _data_url(img)}},
                        {"type": "text", "text": PROMPT},
                    ],
                }
            ],
            # Greedy. `presence_penalty` 1.5 (model card di Qwen3-VL) toglieva i loop di
            # enumerazione ("tool bench, tool box, …") ma anche oggetti veri che hanno una
            # parola in comune con uno già detto: su `foto` spariva sempre la minuteria
            # metallica, recall 0.961 → 0.882. Il sampling completo della card inventava
            # oggetti. I loop restano limitati da `maxItems` e `max_tokens`, e una risposta
            # troncata tiene le voci chiuse (sotto).
            "temperature": 0.0,
            "max_tokens": 1024,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "inventory", "strict": True, "schema": SCHEMA},
            },
        },
        timeout=600.0,
    )
    r.raise_for_status()
    import json

    choice = r.json()["choices"][0]
    content = choice["message"]["content"]
    try:
        objects = json.loads(content).get("objects", [])
    except json.JSONDecodeError:
        # la grammatica garantisce la forma solo di una risposta finita: troncata a
        # max_tokens da un loop non è JSON. Si tengono le voci chiuse, non si butta la foto.
        objects = re.findall(r'"([^"]*)"', content)[1:]  # [0] è la chiave "objects"
        logger.warning(
            "risposta del VLM non JSON (finish_reason {}): {} voci recuperate",
            choice.get("finish_reason"), len(objects),
        )
    return _clean(objects)


def discover(img: Image.Image, crops: list[Image.Image], vocab: Vocabulary, ep: Endpoint) -> list[Concept]:
    """Unione delle phrase su full-image + tile, risolte contro il vocabolario.

    I tile servono perché nel full un oggetto piccolo non è nemmeno nominabile. Le passate
    vanno una alla volta: 4 richieste concorrenti agli slot di llama-server fanno 42 → 32 s
    a foto, ma il decode in batch cambia i numeri e il greedy diverge (35–38 concetti da un
    run all'altro su `foto`). In sequenza due run danno lo stesso output.
    """
    phrases: list[str] = []
    with httpx.Client(headers=ep.headers) as client:
        for i, im in enumerate([img, *crops]):
            got = [p for p in ask(client, ep.url, im, ep.model) if not vocab.ignores(p)]
            new = [p for p in got if p not in phrases]
            phrases += new
            logger.info("passata {}/{}: {} phrase, {} nuove", i, len(crops), len(got), len(new))

    concepts: list[Concept] = []
    for p in phrases:
        c = vocab.resolve(p)
        if c not in concepts:
            concepts.append(c)
    logger.info(
        "{} phrase → {} concetti ({} nuovi)",
        len(phrases), len(concepts), sum(c.discovered for c in concepts),
    )
    return concepts
