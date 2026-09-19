"""Entry point. Solo parsing argomenti: la logica sta in pipeline e in eval."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from loguru import logger

from object_finder import output
from object_finder.geometry import IMAGE_EXT


def _images(paths: list[Path]) -> list[Path]:
    out: list[Path] = []
    for p in paths:
        if p.is_dir():
            out += sorted(q for q in p.iterdir() if q.suffix.lower() in IMAGE_EXT)
        else:
            out.append(p)
    if not out:
        sys.exit("nessuna immagine trovata")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(prog="object-finder")
    sub = ap.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("find", help="inventario di una o più foto")
    f.add_argument("images", nargs="+", type=Path)
    f.add_argument("--out", type=Path, default=Path("out"))
    f.add_argument("--vocabulary", type=Path, default=Path("vocabulary.yaml"))
    f.add_argument("--skip-discovery", action="store_true",
                   help="salta lo stage 1 e usa solo il vocabolario seme")
    f.add_argument("--vlm", type=Path, default=os.environ.get("OBJECT_FINDER_VLM"),
                   help="GGUF del VLM per la discovery (default: $OBJECT_FINDER_VLM)")
    f.add_argument("--mmproj", type=Path, default=os.environ.get("OBJECT_FINDER_MMPROJ"),
                   help="GGUF del proiettore visivo (default: $OBJECT_FINDER_MMPROJ)")
    f.add_argument("--vlm-url", default=os.environ.get("OBJECT_FINDER_VLM_URL"), metavar="URL",
                   help="server OpenAI-compatibile già attivo al posto dei GGUF, `/v1` compreso "
                        "(es. http://localhost:11434/v1 per Ollama). Chiave in $OBJECT_FINDER_VLM_API_KEY")
    f.add_argument("--vlm-model", default=os.environ.get("OBJECT_FINDER_VLM_MODEL"), metavar="NAME",
                   help="modello sul server di --vlm-url (es. qwen3-vl:8b)")
    f.add_argument("--stage2", type=Path, default=None, metavar="DIR",
                   help="salva le detection grezze di SAM 3 in DIR, per `bench --report`")
    f.add_argument("-v", "--verbose", action="store_true")

    n = sub.add_parser("annotate", help="editor di annotazione nel browser")
    n.add_argument("images", nargs="+", type=Path)
    n.add_argument("--data", type=Path, default=Path("data"))
    n.add_argument("--out", type=Path, default=Path("out"))
    n.add_argument("--vocabulary", type=Path, default=Path("vocabulary.yaml"))
    n.add_argument("--port", type=int, default=8420)
    n.add_argument("-v", "--verbose", action="store_true")

    w = sub.add_parser("app", help="interfaccia web con setup guidato (extra `app`)")
    w.add_argument("--vocabulary", type=Path, default=Path("vocabulary.yaml"))
    w.add_argument("--out", type=Path, default=Path("out"))
    w.add_argument("--port", type=int, default=7860)
    w.add_argument("-v", "--verbose", action="store_true")

    b = sub.add_parser("bench", help="metriche su un dataset annotato")
    b.add_argument("data", type=Path)
    b.add_argument("--split", default="dev", choices=["dev", "holdout"])
    b.add_argument("--out", type=Path, default=Path("out"))
    b.add_argument("--bootstrap", action="store_true",
                   help="scrive label pre-compilate dall'output; non sovrascrive quelle esistenti")
    b.add_argument("--report", type=Path, default=None, metavar="STAGE2_DIR",
                   help="ablation e baseline sulle detection salvate da `find --stage2`")
    b.add_argument("--extra", type=Path, nargs="*", default=[], metavar="DIR",
                   help="altre cartelle stage2 (es. senza discovery) da confrontare nel report")
    b.add_argument("--report-out", type=Path, default=Path("out/report"))
    b.add_argument("-v", "--verbose", action="store_true")

    a = ap.parse_args()
    logger.remove()
    logger.add(sys.stderr, level="DEBUG" if getattr(a, "verbose", False) else "INFO",
               format="<green>{time:HH:mm:ss}</green> <level>{message}</level>")

    if a.cmd == "find":
        from object_finder.discovery import Endpoint
        from object_finder.pipeline import run

        endpoint = None
        if a.vlm_url:
            endpoint = Endpoint(a.vlm_url.rstrip("/"), a.vlm_model, os.environ.get("OBJECT_FINDER_VLM_API_KEY"))
        elif not a.skip_discovery:
            missing = [f"--{k}" for k in ("vlm", "mmproj") if not (p := getattr(a, k)) or not p.is_file()]
            if missing:
                f.error(f"la discovery vuole i GGUF: {' e '.join(missing)} (o OBJECT_FINDER_VLM/"
                         "OBJECT_FINDER_MMPROJ), oppure --vlm-url, oppure --skip-discovery")
        for inv in run(_images(a.images), a.out, a.vocabulary, a.skip_discovery, a.vlm, a.mmproj, a.stage2,
                       endpoint):
            print(output.summary(inv))
    elif a.cmd == "annotate":
        from object_finder.annotate import serve

        serve(_images(a.images), a.data, a.out, a.vocabulary, a.port)
    elif a.cmd == "app":
        try:
            from object_finder.app import main as app
        except ModuleNotFoundError as e:
            if e.name != "gradio":
                raise
            sys.exit("l'interfaccia web vuole gradio: `uv sync --extra app`")
        app(a.vocabulary, a.out, a.port)
    elif a.report:
        from object_finder.eval.report import report

        print(report(a.data, a.split, a.report, a.extra, a.report_out))
    else:
        from object_finder.eval.run import bench, bootstrap

        if a.bootstrap:
            bootstrap(a.data, a.out)
        bench(a.data, a.split, a.out)
