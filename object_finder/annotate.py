"""Server dell'editor di annotazione.

Serve una pagina che corregge il ground truth in `data/labels/<stem>.json`: rinomina,
cancella, e aggiunge istanze disegnando un poligono.

Il flusso dei dati è **asimmetrico, di proposito**. In lettura le maschere escono come
PNG di sola trasparenza, ritagliati sul box: il browser non deve saper decodificare
l'RLE. In scrittura arrivano poligoni, e la conversione in RLE la fa `geometry`. Così
nessuna aritmetica di maschere vive nel JavaScript, in nessuna direzione.

Tutto su 127.0.0.1. Nessun upload, da nessuna parte. Ascoltare solo in locale però non
basta: una pagina web qualsiasi aperta nello stesso browser può mandare richieste a
127.0.0.1 (CSRF), o puntarci un suo dominio (DNS rebinding) e leggere le foto. Per
questo ogni richiesta passa da `Handler._refusal`.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
from dataclasses import dataclass
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from loguru import logger
from PIL import Image

from object_finder import geometry as g
from object_finder.eval.run import prefill
from object_finder.types import Vocabulary

WEB = Path(__file__).resolve().parent / "web"
FLAGS = ["occluded", "truncated", "pile", "ambiguous", "ignore"]
MIME = {".html": "text/html", ".css": "text/css", ".js": "text/javascript"}


def _digest(path: Path) -> str:
    """Impronta del file su disco. Stringa vuota = il file non esiste ancora.

    Si usa al posto dell'mtime: l'mtime ha risoluzione grossolana, `touch` crea
    conflitti falsi, e passato in JSON perde precisione. I file sono minuscoli,
    lo sha256 è gratis.
    """
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else ""


@dataclass
class Photo:
    stem: str
    image: Path
    labels: Path
    predictions: Path

    def size(self) -> tuple[int, int]:
        with Image.open(self.image) as im:
            return im.size  # senza exif_transpose: è il frame di `geometry.load_image`

    def doc(self) -> dict:
        """Il documento di label, dal disco o pre-compilato dalle predizioni.

        Il pre-compilato **non** viene scritto: finché non salvi, su disco non c'è
        niente. Le correzioni a mano sono il dato più costoso del progetto, e un file
        creato da solo è un file che qualcuno crederà corretto a mano.
        """
        if self.labels.exists():
            return json.loads(self.labels.read_text())
        w, h = self.size()
        base = {"image": self.image.name, "width": w, "height": h, "instances": []}
        if not self.predictions.exists():
            return base
        base["instances"] = prefill(json.loads(self.predictions.read_text())["instances"])
        return base


def _vocabulary(path: Path) -> tuple[list[str], dict[str, list[str]]]:
    """Etichette del vocabolario, e mappa forma osservata → concetti che la usano.

    La lista è quasi sempre lunga uno. Quando è più lunga, la forma è un **omografo**:
    la stessa stringa serve a due concetti. Lo standard dei vocabolari controllati
    (ANSI/NISO Z39.19) su questo è netto — «if the same term is commonly used to mean
    different concepts, then its name is explicitly qualified to resolve this
    ambiguity» — cioè si disambigua, non si tira a indovinare. Qui la disambiguazione
    la fa l'annotatore: il client mostra le due voci e non sostituisce niente.

    La pipeline resta com'è: `Vocabulary.match` prende il primo in ordine di file,
    perché una macchina non si può fermare a chiedere. Il primo in ordine di file è
    anche il primo di questa lista, quindi le due strade non divergono mai in silenzio.

    I tre campi di un concetto non hanno lo stesso peso, ed è il motivo per cui non
    tutti gli omografi sono difetti. In termini SKOS: `display_label` è il `prefLabel`,
    `aliases` sono `altLabel`, e `segmentation_prompts` sono `hiddenLabel` — stringhe
    che servono a *trovare*, non a *nominare*. Due concetti che condividono un prompt
    condividono una query per SAM 3, il che è legittimo (`scatola di cartone` e
    `scatola da scarpe` chiedono entrambi `box`). Due concetti che condividono un
    **nome** sono un difetto di vocabolario, e va segnalato.
    """
    v = Vocabulary.load(path)
    forms: dict[str, list[str]] = {}
    named: dict[str, bool] = {}
    for c in v.concepts:
        names = {s.lower() for s in [c.display_label, *c.aliases]}
        for k in c.keys:
            forms.setdefault(k, []).append(c.display_label)
            named[k] = named.get(k, False) or k in names
    for k, owners in forms.items():
        if len(owners) > 1 and named[k]:
            logger.warning("«{}» nomina {}: l'editor chiederà quale", k, " e ".join(owners))
    return sorted(c.display_label for c in v.concepts), forms


def _add_to_vocabulary(path: Path, label: str, of: str | None) -> str:
    """Aggiunge `label` a `vocabulary.yaml`: voce nuova, o alias di `of`. Ritorna il
    nome canonico da usare nell'annotazione.

    Scrive **come testo**, non con `yaml.safe_dump`: metà del file sono commenti, e
    sono la parte che spiega perché il vocabolario è fatto così. Un dump li cancella.

    Un concetto nuovo nasce **senza prompt di segmentazione**. Il termine che scrivi
    qui è italiano e serve all'inventario; il testo che funziona con SAM 3 si scopre
    col probe (step 2), non si indovina. Meglio un concetto che la pipeline non cerca
    ancora, che un prompt inventato che restituisce maschere a caso.
    """
    label = label.strip()
    if not label or len(label) > 60 or any(c in label for c in "\n\r\t"):
        raise ValueError("label vuota, troppo lunga, o con caratteri di controllo")
    vocab = Vocabulary.load(path)
    if any(label.lower() in c.keys for c in vocab.concepts):
        raise ValueError(f"«{label}» è già nel vocabolario")

    text = path.read_text()
    quoted = json.dumps(label, ensure_ascii=False)
    if of is None:
        stamp = datetime.now().strftime("%Y-%m-%d")
        # `objects:` è l'ultima chiave di primo livello: in coda è dentro la lista.
        new = (
            f"\n  - display_label: {quoted}\n"
            f"    # aggiunto dall'editor il {stamp}. `segmentation_prompts` vuoto di\n"
            f"    # proposito: il testo che funziona con SAM 3 va trovato col probe.\n"
            f"    segmentation_prompts: []\n"
            f"    aliases: []\n"
        )
        text = text.rstrip("\n") + "\n" + new
        canonical = label
    else:
        if of not in {c.display_label for c in vocab.concepts}:
            raise ValueError(f"«{of}» non è una voce del vocabolario")
        lines = text.splitlines(keepends=True)
        start = next(
            i for i, ln in enumerate(lines) if ln.rstrip("\n") == f"  - display_label: {of}"
        )
        end = next(
            (i for i in range(start + 1, len(lines)) if lines[i].startswith("  - ")), len(lines)
        )
        while end > start + 1 and not lines[end - 1].strip():
            end -= 1  # la riga vuota separa i concetti: l'alias va prima, non dopo
        alias_line = next(
            (i for i in range(start, end) if lines[i].lstrip().startswith("aliases:")), None
        )
        if alias_line is None:
            lines.insert(end, f"    aliases: [{quoted}]\n")
        else:
            head, _, tail = lines[alias_line].rstrip("\n").rpartition("]")
            inner = head.split("[", 1)[1]
            sep = ", " if inner.strip() else ""
            lines[alias_line] = f"{head.split('[', 1)[0]}[{inner}{sep}{quoted}]{tail}\n"
        text = "".join(lines)
        canonical = of

    shutil.copy2(path, path.with_suffix(".yaml.bak"))
    tmp = path.with_suffix(".yaml.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)
    Vocabulary.load(path)  # se il testo scritto non è YAML valido, si scopre adesso
    logger.info("vocabolario: «{}» aggiunta{}", label, f" come alias di «{of}»" if of else "")
    return canonical


def _validate(doc: dict) -> None:
    inst = doc["instances"]
    ids = [i["id"] for i in inst]
    if len(set(ids)) != len(ids):
        raise ValueError("id duplicati")
    known = set(ids)
    for i in inst:
        if i["parent"] is not None and i["parent"] not in known:
            raise ValueError(f"istanza {i['id']}: genitore {i['parent']} inesistente")
        if i["parent"] == i["id"]:
            raise ValueError(f"istanza {i['id']}: è genitore di sé stessa")
        if bad := set(i["flags"]) - set(FLAGS):
            raise ValueError(f"istanza {i['id']}: flag sconosciuti {sorted(bad)}")
        if not i["label"].strip():
            raise ValueError(f"istanza {i['id']}: label vuota")
    by_id = {i["id"]: i for i in inst}
    for i in inst:  # cicli: il grafo dei contenitori è un albero
        seen, cur = {i["id"]}, i["parent"]
        while cur is not None:
            if cur in seen:
                raise ValueError(f"ciclo nei genitori attorno all'istanza {i['id']}")
            seen.add(cur)
            cur = by_id[cur]["parent"]


def _merge(photo: Photo, incoming: list[dict]) -> dict:
    """Istanze dal browser → documento completo.

    Le esistenti arrivano col solo `id`: la geometria si riprende dal documento
    corrente, così il browser non maneggia mai RLE. Le nuove arrivano come poligono.
    """
    doc = photo.doc()
    old = {i["id"]: i for i in doc["instances"]}
    size = (doc["width"], doc["height"])
    next_id = max([*old, 0]) + 1
    out = []
    for item in incoming:
        if poly := item.get("polygon"):
            rle = g.polygon_to_rle([float(v) for v in poly], size)
            geom = {"box": list(g.mask_to_box(g.decode_mask(rle))), "mask_rle": rle}
            iid = item.get("id")
            if iid is None:
                iid, next_id = next_id, next_id + 1
        else:
            iid = item["id"]
            if iid not in old:
                raise ValueError(f"istanza {iid}: sconosciuta e senza poligono")
            geom = {"box": old[iid]["box"], "mask_rle": old[iid]["mask_rle"]}
        out.append(
            {
                "id": iid,
                "label": item["label"].strip(),
                **geom,
                "parent": item.get("parent"),
                "flags": [f for f in item.get("flags", []) if f in FLAGS],
            }
        )
    doc["instances"] = out
    _validate(doc)
    return doc


def _write(photo: Photo, doc: dict) -> None:
    """Scrittura atomica, con copia della versione precedente."""
    photo.labels.parent.mkdir(parents=True, exist_ok=True)
    if photo.labels.exists():
        bak = photo.labels.parent / ".bak"
        bak.mkdir(exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        shutil.copy2(photo.labels, bak / f"{photo.stem}-{stamp}.json")
    tmp = photo.labels.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(doc, indent=2, ensure_ascii=False))
    os.replace(tmp, photo.labels)


def _mask_png(photo: Photo, iid: int) -> bytes:
    """Maschera come PNG di sola trasparenza, ritagliata sul box.

    Sola trasparenza e non pre-tinta: il colore lo mette il browser. Altrimenti
    rinominare un'istanza cambierebbe il colore e quindi invaliderebbe la cache di
    un'immagine la cui geometria non è cambiata.
    """
    inst = next(i for i in photo.doc()["instances"] if i["id"] == iid)
    x0, y0, x1, y1 = inst["box"]
    m = g.decode_mask(inst["mask_rle"])[y0:y1, x0:x1]
    alpha = Image.fromarray(np.where(m, 255, 0).astype(np.uint8), mode="L")
    buf = io.BytesIO()
    Image.merge("LA", (Image.new("L", alpha.size, 255), alpha)).save(buf, "PNG")
    return buf.getvalue()


class Handler(BaseHTTPRequestHandler):
    photos: dict[str, Photo]
    vocabulary: list[str]
    surface: dict[str, list[str]]  # forma osservata → display_label dei concetti che la usano
    vocab_path: Path

    def log_message(self, format, *args):
        logger.debug("{} {}", self.address_string(), format % args)

    # --- risposte ---

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj: dict) -> None:
        self._send(code, json.dumps(obj, ensure_ascii=False).encode(), "application/json")

    def _refusal(self) -> str | None:
        """Perché rifiutare la richiesta, o None se viene dall'editor stesso.

        - `Host` diverso da 127.0.0.1/localhost: è un dominio esterno risolto su di noi
          (DNS rebinding).
        - `Origin` estranea: è un'altra pagina del browser (CSRF). Un client non-browser
          non la manda, e passa.
        - POST senza `application/json`: è il solo tipo che un form HTML non può
          produrre, e che obbliga il browser al preflight CORS.
        """
        port = self.server.server_address[1]  # pyright: ignore[reportIndexIssue]  # ty: ignore[not-subscriptable] — AF_INET: (host, port)
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        if self.headers.get("Host") not in hosts:
            return "Host non ammesso"
        origin = self.headers.get("Origin")
        if origin is not None and origin.removeprefix("http://") not in hosts:
            return "Origin non ammessa"
        if self.command == "POST" and self.headers.get_content_type() != "application/json":
            return "serve Content-Type: application/json"
        return None

    # --- rotte ---

    def do_GET(self) -> None:  # noqa: N802
        if why := self._refusal():
            return self._json(403, {"error": why})
        path, _, query = self.path.partition("?")
        args = dict(p.split("=", 1) for p in query.split("&") if "=" in p)
        try:
            if path == "/":
                self._static("index.html")
            elif path.startswith("/web/"):
                self._static(path[5:])
            elif path == "/api/state":
                self._state(args.get("stem", next(iter(self.photos))))
            elif path.startswith("/image/"):
                self._image(path[7:])
            elif path.startswith("/mask/"):
                stem, _, name = path[6:].partition("/")
                self._send(200, _mask_png(self.photos[stem], int(name.removesuffix(".png"))), "image/png")
            else:
                self._json(404, {"error": "rotta sconosciuta"})
        except KeyError as e:
            self._json(404, {"error": f"non trovato: {e}"})
        except Exception as e:  # noqa: BLE001
            logger.exception("GET {}", path)
            self._json(500, {"error": str(e)})

    def do_POST(self) -> None:  # noqa: N802
        if why := self._refusal():
            return self._json(403, {"error": why})
        try:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"] or 0)))
            if self.path == "/api/vocabulary":
                return self._add_vocab(body)
            if self.path != "/api/save":
                return self._json(404, {"error": "rotta sconosciuta"})
            self._save(body)
        except json.JSONDecodeError as e:
            self._json(400, {"error": f"JSON non valido: {e}"})
        except KeyError as e:
            self._json(404, {"error": f"non trovato: {e}"})
        except Exception as e:  # noqa: BLE001
            logger.exception("POST {}", self.path)
            self._json(500, {"error": str(e)})

    def _save(self, body: dict) -> None:
        photo = self.photos[body["stem"]]
        disk = _digest(photo.labels)
        if body.get("digest") != disk:
            # mai distruttivo: il browser tiene la sua bozza e decide lui cosa farne.
            return self._json(
                409,
                {
                    "error": "il file è cambiato sul disco da quando l'hai aperto",
                    "digest": disk,
                    "doc": photo.doc(),
                },
            )
        try:
            doc = _merge(photo, body["instances"])
        except ValueError as e:
            return self._json(400, {"error": str(e)})
        _write(photo, doc)
        logger.info("{}: salvate {} istanze", photo.stem, len(doc["instances"]))
        # il nuovo digest torna subito: senza, il secondo salvataggio della stessa
        # pagina andrebbe in conflitto con il primo.
        self._json(200, {"digest": _digest(photo.labels), **self._payload(photo, doc)})

    def _add_vocab(self, body: dict) -> None:
        """Nuova voce o nuovo alias. È l'unico modo in cui una label fuori vocabolario
        smette di esserlo: nessuno *deduce* l'equivalenza, la dichiari tu."""
        try:
            canonical = _add_to_vocabulary(self.vocab_path, body["label"], body.get("of") or None)
        except ValueError as e:
            return self._json(400, {"error": str(e)})
        Handler.vocabulary, Handler.surface = _vocabulary(self.vocab_path)
        self._json(200, {"label": canonical, "vocabulary": self.vocabulary, "aliases": self.surface})

    # --- corpi ---

    def _static(self, name: str) -> None:
        f = (WEB / name).resolve()
        if not f.is_relative_to(WEB) or not f.is_file():
            return self._json(404, {"error": name})
        self._send(200, f.read_bytes(), MIME.get(f.suffix, "application/octet-stream"))

    def _image(self, stem: str) -> None:
        """Ri-codifica senza EXIF: il browser applica sempre il tag di orientamento,
        e mostrerebbe la foto in un frame diverso da quello di box e maschere."""
        buf = io.BytesIO()
        g.load_image(self.photos[stem].image).save(buf, "JPEG", quality=88)
        self._send(200, buf.getvalue(), "image/jpeg")

    def _payload(self, photo: Photo, doc: dict) -> dict:
        return {
            "stem": photo.stem,
            "image": doc["image"],
            "width": doc["width"],
            "height": doc["height"],
            "saved": photo.labels.exists(),
            "instances": [
                {k: i[k] for k in ("id", "label", "box", "parent", "flags")}
                for i in doc["instances"]
            ],
        }

    def _state(self, stem: str) -> None:
        photo = self.photos[stem]
        self._json(
            200,
            {
                "digest": _digest(photo.labels),
                "vocabulary": self.vocabulary,
                "aliases": self.surface,
                "flags": FLAGS,
                "photos": [{"stem": s, "saved": p.labels.exists()} for s, p in self.photos.items()],
                **self._payload(photo, photo.doc()),
            },
        )


def serve(
    images: list[Path],
    data: Path = Path("data"),
    out: Path = Path("out"),
    vocab_path: Path = Path("vocabulary.yaml"),
    port: int = 8420,
) -> None:
    Handler.vocab_path = vocab_path
    Handler.vocabulary, Handler.surface = _vocabulary(vocab_path)
    Handler.photos = {
        p.stem: Photo(
            stem=p.stem,
            image=p,
            labels=data / "labels" / f"{p.stem}.json",
            predictions=out / f"{p.stem}.json",
        )
        for p in images
    }
    logger.info("http://127.0.0.1:{}  —  {} foto", port, len(Handler.photos))
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
