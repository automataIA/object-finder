"""Interfaccia web locale: setup guidato e inventario di una foto, senza terminale.

`object-finder app` (serve l'extra: `uv sync --extra app`). Ascolta solo su 127.0.0.1 e
non crea link pubblici né manda telemetria: la foto resta sulla macchina, salvo che nel
setup si scelga un server VLM remoto, e allora lo dice.

Inglese o italiano secondo il locale del sistema (`language`): etichette ed esiti dei
controlli escono dagli stessi dizionari.
"""

from __future__ import annotations

import json
import os
import queue
import shutil
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import gradio as gr
import httpx
import numpy as np
from gradio.themes import Soft
from loguru import logger
from PIL import Image

from object_finder import geometry as g
from object_finder import output
from object_finder.discovery import Endpoint
from object_finder.segmentation import MODEL_ID, REVISION
from object_finder.types import Inventory

CONFIG = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "object-finder" / "settings.json"
DISPLAY = 1600  # lato lungo dell'anteprima: 60 maschere a 4096x3072 pesano sul browser

EN = {
    "title": "# Object Finder\nEvery object on a table: counted, segmented, nested. Runs locally.",
    "tab.find": "Find objects",
    "tab.setup": "Setup",
    "find.photo": "Photo (JPG, PNG, WebP)",
    "find.run": "Find objects",
    "find.log": "Progress",
    "find.result": "Objects found",
    "find.counts": "Counts",
    "find.files": "Downloads (JSON inventory, overlay)",
    "find.hint": "First time? Open **Setup**. A photo takes about 1.5 min on an RTX 4070.",
    "step.system": "System",
    "step.sam": "SAM 3 access",
    "step.vlm": "Object discovery",
    "step.done": "Done",
    "system.intro": "Checks the GPU and the tools the pipeline needs.",
    "sam.intro": (
        "SAM 3 segments every object. Its weights are gated on Hugging Face:\n\n"
        "1. Open [facebook/sam3](https://huggingface.co/facebook/sam3) and request access (usually minutes).\n"
        "2. Create a *read* token at [hf.co/settings/tokens](https://huggingface.co/settings/tokens).\n"
        "3. Paste it below. It is stored by `huggingface_hub` on this machine, like `hf auth login`."
    ),
    "sam.token": "Hugging Face token",
    "sam.save": "Save token and check",
    "vlm.intro": (
        "A vision-language model lists *which kinds* of objects are in the photo; SAM 3 then finds "
        "every instance. Without it, only the objects in `vocabulary.yaml` are searched."
    ),
    "vlm.backend": "Backend",
    "vlm.gguf": "Local GGUF with llama.cpp (recommended, fully offline)",
    "vlm.server": "OpenAI-compatible server already running (Ollama, vLLM, LM Studio)",
    "vlm.none": "None: seed vocabulary only",
    "vlm.model_path": "Model GGUF (e.g. Qwen3-VL-8B-Instruct-Q6_K.gguf)",
    "vlm.mmproj_path": "Vision projector GGUF (mmproj-*.gguf)",
    "vlm.url": "Server URL, including /v1",
    "vlm.model": "Model name on the server",
    "vlm.list": "List models",
    "vlm.test": "Check",
    "check": "Check",
    "next": "Next",
    "back": "Back",
    "done.intro": "Settings are saved in the file below. You can come back here at any time.",
    "done.save": "Save and start",
    # testi calcolati
    "gpu.ok": "✅ GPU: {name}, {vram:.0f} GB",
    "gpu.low": "⚠️ GPU: {name}, {vram:.0f} GB. Discovery with an 8B VLM needs ~10 GB; use a server or no discovery.",
    "gpu.none": "❌ No CUDA GPU visible to PyTorch. SAM 3 on CPU is impractically slow.",
    "llama.ok": "✅ `llama-server` found: {path}",
    "llama.none": "⚠️ `llama-server` not found on the PATH. Needed only for the local GGUF backend "
                  "([install llama.cpp](https://github.com/ggml-org/llama.cpp)).",
    "sam.ok": "✅ SAM 3: access granted{cached}",
    "sam.cached": ", weights already downloaded",
    "sam.download": ", weights (~3.4 GB) download on the first search",
    "sam.gated": "❌ SAM 3: access not granted yet to this account. Request it on the model page.",
    "sam.login": "❌ SAM 3: no Hugging Face token on this machine. Paste one below.",
    "sam.error": "❌ SAM 3: cannot reach Hugging Face ({err}).",
    "gguf.missing": "❌ File not found: `{path}`",
    "gguf.ok": "✅ Both GGUF files found.",
    "server.models": "✅ Server answered: {n} models.",
    "server.nomodel": "⚠️ Pick a model: this server serves more than one.",
    "server.error": "❌ Server unreachable: {err}",
    "server.remote": "⚠️ **{host} is not on this machine or LAN: photos will be sent there.**",
    "server.vram": "If the server uses this GPU, SAM 3 needs ~4 GB free while it runs.",
    "none.ok": "✅ Only the {n} objects in `vocabulary.yaml` will be searched.",
    "err.nophoto": "Upload a photo first.",
    "err.setup": "Discovery is not configured: open Setup, or pick 'None'.",
    "col.object": "object",
    "col.count": "count",
}

IT = {
    "title": "# Object Finder\nOgni oggetto su un tavolo: contato, segmentato, annidato. Tutto in locale.",
    "tab.find": "Trova oggetti",
    "tab.setup": "Configurazione",
    "find.photo": "Foto (JPG, PNG, WebP)",
    "find.run": "Trova oggetti",
    "find.log": "Avanzamento",
    "find.result": "Oggetti trovati",
    "find.counts": "Conteggi",
    "find.files": "Download (inventario JSON, overlay)",
    "find.hint": "Prima volta? Apri **Configurazione**. Una foto richiede circa 1,5 min su una RTX 4070.",
    "step.system": "Sistema",
    "step.sam": "Accesso a SAM 3",
    "step.vlm": "Scoperta oggetti",
    "step.done": "Fine",
    "system.intro": "Controlla la GPU e gli strumenti che servono alla pipeline.",
    "sam.intro": (
        "SAM 3 segmenta ogni oggetto. I suoi pesi su Hugging Face sono ad accesso controllato:\n\n"
        "1. Apri [facebook/sam3](https://huggingface.co/facebook/sam3) e chiedi l'accesso (di solito minuti).\n"
        "2. Crea un token *read* su [hf.co/settings/tokens](https://huggingface.co/settings/tokens).\n"
        "3. Incollalo qui sotto. Lo salva `huggingface_hub` su questa macchina, come `hf auth login`."
    ),
    "sam.token": "Token Hugging Face",
    "sam.save": "Salva il token e controlla",
    "vlm.intro": (
        "Un modello visione-linguaggio elenca *quali tipi* di oggetti ci sono nella foto; poi SAM 3 "
        "trova ogni istanza. Senza, si cercano solo gli oggetti di `vocabulary.yaml`."
    ),
    "vlm.backend": "Backend",
    "vlm.gguf": "GGUF locale con llama.cpp (consigliato, tutto offline)",
    "vlm.server": "Server OpenAI-compatibile già attivo (Ollama, vLLM, LM Studio)",
    "vlm.none": "Nessuno: solo il vocabolario seme",
    "vlm.model_path": "GGUF del modello (es. Qwen3-VL-8B-Instruct-Q6_K.gguf)",
    "vlm.mmproj_path": "GGUF del proiettore visivo (mmproj-*.gguf)",
    "vlm.url": "URL del server, /v1 compreso",
    "vlm.model": "Nome del modello sul server",
    "vlm.list": "Elenca i modelli",
    "vlm.test": "Controlla",
    "check": "Controlla",
    "next": "Avanti",
    "back": "Indietro",
    "done.intro": "Le impostazioni si salvano nel file qui sotto. Puoi tornare qui quando vuoi.",
    "done.save": "Salva e inizia",
    "gpu.ok": "✅ GPU: {name}, {vram:.0f} GB",
    "gpu.low": "⚠️ GPU: {name}, {vram:.0f} GB. La scoperta con un VLM da 8B vuole ~10 GB; usa un server o nessuna scoperta.",
    "gpu.none": "❌ Nessuna GPU CUDA visibile a PyTorch. SAM 3 su CPU è troppo lento.",
    "llama.ok": "✅ `llama-server` trovato: {path}",
    "llama.none": "⚠️ `llama-server` non trovato nel PATH. Serve solo per il backend GGUF locale "
                  "([installa llama.cpp](https://github.com/ggml-org/llama.cpp)).",
    "sam.ok": "✅ SAM 3: accesso concesso{cached}",
    "sam.cached": ", pesi già scaricati",
    "sam.download": ", i pesi (~3,4 GB) si scaricano alla prima ricerca",
    "sam.gated": "❌ SAM 3: accesso non ancora concesso a questo account. Chiedilo nella pagina del modello.",
    "sam.login": "❌ SAM 3: nessun token Hugging Face su questa macchina. Incollane uno qui sotto.",
    "sam.error": "❌ SAM 3: Hugging Face non raggiungibile ({err}).",
    "gguf.missing": "❌ File non trovato: `{path}`",
    "gguf.ok": "✅ Trovati entrambi i GGUF.",
    "server.models": "✅ Il server risponde: {n} modelli.",
    "server.nomodel": "⚠️ Scegli un modello: questo server ne serve più d'uno.",
    "server.error": "❌ Server non raggiungibile: {err}",
    "server.remote": "⚠️ **{host} non è su questa macchina né in LAN: le foto verranno inviate lì.**",
    "server.vram": "Se il server usa questa GPU, a SAM 3 servono ~4 GB liberi mentre lavora.",
    "none.ok": "✅ Si cercheranno solo i {n} oggetti di `vocabulary.yaml`.",
    "err.nophoto": "Carica prima una foto.",
    "err.setup": "La scoperta non è configurata: apri Configurazione, o scegli 'Nessuno'.",
    "col.object": "oggetto",
    "col.count": "numero",
}

def language() -> dict[str, str]:
    """La lingua del sistema, con la precedenza POSIX. Non quella del browser: il frontend
    di Gradio 6 sceglie solo fra le lingue che traduce lui, e l'italiano non c'è; e la
    pagina ascolta solo su 127.0.0.1, quindi browser e sistema sono la stessa macchina."""
    env = next((v for k in ("LC_ALL", "LC_MESSAGES", "LANG") if (v := os.environ.get(k))), "")
    return IT if env.lower().startswith("it") else EN


@dataclass
class Settings:
    backend: str = "none"  # "gguf" | "server" | "none"
    vlm: str = ""
    mmproj: str = ""
    url: str = ""
    model: str = ""

    @classmethod
    def load(cls) -> Settings:
        """Il file del setup, se c'è; se no le stesse variabili d'ambiente della CLI."""
        try:
            return cls(**json.loads(CONFIG.read_text()))
        except (OSError, ValueError, TypeError):
            e = os.environ.get
            s = cls(vlm=e("OBJECT_FINDER_VLM", ""), mmproj=e("OBJECT_FINDER_MMPROJ", ""),
                    url=e("OBJECT_FINDER_VLM_URL", ""), model=e("OBJECT_FINDER_VLM_MODEL", ""))
            s.backend = "server" if s.url else "gguf" if s.vlm else "none"
            return s

    def save(self) -> None:
        CONFIG.parent.mkdir(parents=True, exist_ok=True)
        CONFIG.write_text(json.dumps(asdict(self), indent=2))

    def endpoint(self) -> Endpoint:
        # la chiave solo dall'ambiente: non finisce in un file in chiaro
        return Endpoint(self.url.rstrip("/"), self.model or None, os.environ.get("OBJECT_FINDER_VLM_API_KEY"))


# --- controlli del setup: funzioni pure, testabili senza browser ---

def _llama_server(t: dict[str, str]) -> str:
    path = shutil.which("llama-server")
    return t["llama.ok"].format(path=path) if path else t["llama.none"]


def check_system(t: dict[str, str]) -> str:
    import torch

    lines = []
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        vram = p.total_memory / 2**30
        lines.append(t["gpu.ok" if vram >= 10 else "gpu.low"].format(name=p.name, vram=vram))
    else:
        lines.append(t["gpu.none"])
    lines.append(_llama_server(t))
    return "\n\n".join(lines)


def check_sam(t: dict[str, str]) -> str:
    import huggingface_hub as hf
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

    if hf.get_token() is None:
        return t["sam.login"]
    try:
        hf.auth_check(MODEL_ID)
    except GatedRepoError:
        return t["sam.gated"]
    except RepositoryNotFoundError:
        return t["sam.login"]  # token non valido: il repo risulta invisibile
    except (httpx.HTTPError, OSError) as e:
        return t["sam.error"].format(err=type(e).__name__)
    cached = hf.try_to_load_from_cache(MODEL_ID, "model.safetensors", revision=REVISION)
    return t["sam.ok"].format(cached=t["sam.cached" if isinstance(cached, str) else "sam.download"])


def list_models(ep: Endpoint) -> list[str]:
    r = httpx.get(f"{ep.url}/models", headers=ep.headers, timeout=5.0)
    r.raise_for_status()
    return [m["id"] for m in r.json().get("data", [])]


def check_vlm(s: Settings, n_seed: int, t: dict[str, str]) -> str:
    if s.backend == "none":
        return t["none.ok"].format(n=n_seed)
    if s.backend == "gguf":
        missing = [p for p in (s.vlm, s.mmproj) if not p or not Path(p).is_file()]
        lines = [t["gguf.missing"].format(path=p or "—") for p in missing] or [t["gguf.ok"]]
        return "\n\n".join([*lines, _llama_server(t)])
    ep = s.endpoint()
    try:
        models = list_models(ep)
    except (httpx.HTTPError, ValueError) as e:
        return t["server.error"].format(err=e)
    lines = [t["server.models"].format(n=len(models))]
    if not s.model and len(models) > 1:
        lines.append(t["server.nomodel"])
    if not ep.is_local():
        lines.append(t["server.remote"].format(host=httpx.URL(ep.url).host))
    lines.append(t["server.vram"])
    return "\n\n".join(lines)


# --- ricerca ---

def preview(img: Image.Image, inv: Inventory) -> tuple[Image.Image, list[tuple[np.ndarray, str]], dict[str, str]]:
    """Anteprima rimpicciolita, una maschera per etichetta (l'unione delle sue istanze):
    la legenda diventa «cable ×3» invece di 60 righe."""
    scale = min(1.0, DISPLAY / max(img.size))
    size = (round(img.size[0] * scale), round(img.size[1] * scale))
    small = img.convert("RGB").resize(size, Image.Resampling.LANCZOS)
    union: dict[str, np.ndarray] = {}
    for inst in inv.instances:
        m = g.decode_mask(inst.mask_rle)
        union[inst.display_label] = union[inst.display_label] | m if inst.display_label in union else m
    notes, colours = [], {}
    for label, n in inv.counts().items():
        mask = np.asarray(Image.fromarray(union[label]).resize(size, Image.Resampling.NEAREST))
        name = f"{label} ×{n}"
        notes.append((mask, name))
        colours[name] = "#{:02x}{:02x}{:02x}".format(*output._colour(label))
    return small, notes, colours


def find(photo: str | None, vocabulary: str, out: str):
    """Generatore: la pipeline gira in un thread e il log arriva al browser mentre lavora
    (una foto è ~1.5 min: senza, la pagina sembra ferma)."""
    from object_finder.pipeline import run

    t = language()
    if not photo:
        raise gr.Error(t["err.nophoto"])
    s = Settings.load()
    if s.backend == "gguf" and not (s.vlm and s.mmproj):
        raise gr.Error(t["err.setup"])
    ep = s.endpoint() if s.backend == "server" else None
    if ep and not ep.is_local():
        gr.Warning(t["server.remote"].format(host=httpx.URL(ep.url).host).replace("**", ""))

    src = Path(photo)
    out_dir = Path(out) / "app" / f"{src.stem}-{time.strftime('%Y%m%d-%H%M%S')}"
    lines: queue.Queue[str] = queue.Queue()
    sink = logger.add(lambda m: lines.put(m.record["message"]), level="INFO", format="{message}")
    result: dict[str, object] = {}

    def work() -> None:
        try:
            result["inv"] = run(
                [src], out_dir, Path(vocabulary), skip_discovery=s.backend == "none",
                vlm=Path(s.vlm) if s.backend == "gguf" else None,
                mmproj=Path(s.mmproj) if s.backend == "gguf" else None, endpoint=ep,
            )[0]
        except Exception as e:  # noqa: BLE001 — si rilancia nel thread di Gradio, sotto
            result["err"] = e

    worker = threading.Thread(target=work, daemon=True)
    worker.start()
    log: list[str] = []
    try:
        while worker.is_alive() or not lines.empty():
            try:
                log.append(lines.get(timeout=0.5))
            except queue.Empty:
                continue
            yield "\n".join(log[-12:]), gr.skip(), gr.skip(), gr.skip()
    finally:
        logger.remove(sink)
    if "err" in result:
        raise gr.Error(f"{type(result['err']).__name__}: {result['err']}")

    inv = result["inv"]
    assert isinstance(inv, Inventory)
    img = g.load_image(src)
    small, notes, colours = preview(img, inv)
    counts = {"headers": [t["col.object"], t["col.count"]], "data": [[k, v] for k, v in inv.counts().items()]}
    files = [str(out_dir / f"{src.stem}.json"), str(out_dir / f"{src.stem}.png")]
    # list è invariante: le note sono solo maschere, gradio accetta anche box
    annotated = gr.AnnotatedImage(value=(small, notes), color_map=colours)  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    yield ("\n".join(log[-12:]), annotated, counts, files)


def build(vocabulary: Path = Path("vocabulary.yaml"), out: Path = Path("out")) -> gr.Blocks:
    from object_finder.types import Vocabulary

    t = language()
    n_seed = len(Vocabulary.load(vocabulary).concepts)
    s = Settings.load()
    # niente telemetria verso api.gradio.app (e Gradio spegne anche quella di HF Hub)
    with gr.Blocks(title="Object Finder", analytics_enabled=False) as demo:
        gr.Markdown(t["title"])
        vocab_box = gr.State(str(vocabulary))
        out_box = gr.State(str(out))
        with gr.Tabs() as tabs:
            with gr.Tab(t["tab.find"], id="find"):
                gr.Markdown(t["find.hint"])
                with gr.Row():
                    with gr.Column(scale=1):
                        # gr.File, non gr.Image: gr.Image ruota secondo l'EXIF e ricodifica,
                        # e il progetto lavora sui pixel come stanno nel file (geometry.load_image).
                        photo = gr.File(label=t["find.photo"], file_types=["image"])
                        go = gr.Button(t["find.run"], variant="primary")
                        log = gr.Textbox(label=t["find.log"], lines=12, max_lines=12, autoscroll=True)
                    with gr.Column(scale=2):
                        result = gr.AnnotatedImage(label=t["find.result"], height=560)
                        with gr.Row():
                            counts = gr.Dataframe(label=t["find.counts"], interactive=False)
                            files = gr.File(label=t["find.files"], file_count="multiple", interactive=False)
                go.click(find, [photo, vocab_box, out_box], [log, result, counts, files], concurrency_limit=1)

            with gr.Tab(t["tab.setup"], id="setup"), gr.Walkthrough(selected=0) as wizard:
                with gr.Step(t["step.system"], id=0):
                    gr.Markdown(t["system.intro"])
                    sys_out = gr.Markdown()
                    with gr.Row():
                        sys_check = gr.Button(t["check"])
                        sys_next = gr.Button(t["next"], variant="primary")
                with gr.Step(t["step.sam"], id=1):
                    gr.Markdown(t["sam.intro"])
                    token = gr.Textbox(label=t["sam.token"], type="password")
                    sam_out = gr.Markdown()
                    with gr.Row():
                        sam_back = gr.Button(t["back"])
                        sam_check = gr.Button(t["sam.save"])
                        sam_next = gr.Button(t["next"], variant="primary")
                with gr.Step(t["step.vlm"], id=2):
                    gr.Markdown(t["vlm.intro"])
                    backend = gr.Radio(
                        [(t["vlm.gguf"], "gguf"), (t["vlm.server"], "server"), (t["vlm.none"], "none")],
                        value=s.backend, label=t["vlm.backend"],
                    )
                    with gr.Group(visible=s.backend == "gguf") as gguf_box:
                        vlm = gr.Textbox(s.vlm, label=t["vlm.model_path"])
                        mmproj = gr.Textbox(s.mmproj, label=t["vlm.mmproj_path"])
                    with gr.Group(visible=s.backend == "server") as server_box:
                        url = gr.Textbox(s.url, label=t["vlm.url"], placeholder="http://localhost:11434/v1")
                        with gr.Row():
                            model = gr.Dropdown([s.model] if s.model else [], value=s.model or None,
                                                label=t["vlm.model"], allow_custom_value=True, scale=3)
                            models_btn = gr.Button(t["vlm.list"], scale=1)
                    vlm_out = gr.Markdown()
                    with gr.Row():
                        vlm_back = gr.Button(t["back"])
                        vlm_check = gr.Button(t["vlm.test"])
                        vlm_next = gr.Button(t["next"], variant="primary")
                with gr.Step(t["step.done"], id=3):
                    gr.Markdown(t["done.intro"])
                    gr.Markdown(f"`{CONFIG}`")
                    with gr.Row():
                        done_back = gr.Button(t["back"])
                        save = gr.Button(t["done.save"], variant="primary")

            def goto(step: int):
                return lambda: gr.Walkthrough(selected=step)

            def settings(backend, vlm, mmproj, url, model) -> Settings:
                return Settings(backend, vlm.strip(), mmproj.strip(), url.strip(), (model or "").strip())

            def on_system() -> str:
                return check_system(t)

            def on_sam(token: str) -> str:
                if token.strip():
                    import huggingface_hub as hf

                    hf.login(token=token.strip(), add_to_git_credential=False, skip_if_logged_in=False)
                return check_sam(t)

            def on_models(url: str):
                try:
                    ids = list_models(Settings(url=url.strip()).endpoint())
                except (httpx.HTTPError, ValueError) as e:
                    return gr.skip(), t["server.error"].format(err=e)
                return gr.Dropdown(choices=ids, value=ids[0] if len(ids) == 1 else None), ""

            def on_vlm(backend, vlm, mmproj, url, model) -> str:
                return check_vlm(settings(backend, vlm, mmproj, url, model), n_seed, t)

            def on_save(*values):
                settings(*values).save()
                return gr.Tabs(selected="find")

            fields = [backend, vlm, mmproj, url, model]
            sys_check.click(on_system, None, sys_out)
            sys_next.click(goto(1), None, wizard)
            sam_back.click(goto(0), None, wizard)
            sam_check.click(on_sam, token, sam_out).then(lambda: "", None, token)
            sam_next.click(goto(2), None, wizard)
            backend.change(lambda b: (gr.Group(visible=b == "gguf"), gr.Group(visible=b == "server")),
                           backend, [gguf_box, server_box])
            models_btn.click(on_models, url, [model, vlm_out])
            vlm_check.click(on_vlm, fields, vlm_out)
            vlm_back.click(goto(1), None, wizard)
            vlm_next.click(goto(3), None, wizard)
            done_back.click(goto(2), None, wizard)
            save.click(on_save, fields, tabs)
            # primo avvio: niente file di setup, si parte dalla procedura guidata
            demo.load(lambda: gr.Tabs(selected="find" if CONFIG.exists() else "setup"), None, tabs)
    return demo


def main(vocabulary: Path, out: Path, port: int) -> None:
    build(vocabulary, out).launch(
        server_name="127.0.0.1", server_port=port, inbrowser=True,
        theme=Soft(), footer_links=["settings"],
    )
