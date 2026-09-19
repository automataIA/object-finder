"""Tipi del dominio. I termini seguono CONTEXT.md."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from loguru import logger

Box = tuple[int, int, int, int]  # xyxy, half-open: x0 <= x < x1


@dataclass(frozen=True, slots=True)
class Tile:
    """Una porzione d'immagine con la sua zona di proprietà.

    crop_box: il ritaglio effettivamente dato al modello.
    core_box: la zona di cui questo tile è autorevole. I core_box dei tile
              partizionano l'immagine: ogni pixel appartiene a esattamente un tile.
              È ciò che impedisce il doppio conteggio nelle bande di overlap.
    """

    index: int
    crop_box: Box
    core_box: Box

    @property
    def offset(self) -> tuple[int, int]:
        return self.crop_box[0], self.crop_box[1]


@dataclass(slots=True)
class Detection:
    """Ciò che il modello produce per un prompt su una porzione. Non è una Instance."""

    prompt: str
    display_label: str
    box: Box  # coordinate globali
    mask_rle: dict
    score: float
    source: str  # "full" | "tile"
    tile_index: int | None = None
    authoritative: bool = False  # centroide dentro il core_box del proprio tile
    touches_inner_edge: bool = False  # possibile frammento


@dataclass(slots=True)
class Instance:
    """Un'occorrenza fisica nell'inventario finale."""

    id: int
    display_label: str
    box: Box
    mask_rle: dict
    score: float
    candidate_labels: list[str] = field(default_factory=list)
    parent_id: int | None = None
    flags: list[str] = field(default_factory=list)
    provenance: list[dict] = field(default_factory=list)


@dataclass(slots=True)
class Inventory:
    image: str
    width: int
    height: int
    instances: list[Instance] = field(default_factory=list)

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for i in self.instances:
            out[i.display_label] = out.get(i.display_label, 0) + 1
        return dict(sorted(out.items(), key=lambda kv: -kv[1]))

    def write(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False))


@dataclass(slots=True)
class Concept:
    """Una voce di `vocabulary.yaml`: cosa si scrive nell'inventario e cosa si dà a SAM 3.

    Il termine che vuoi leggere non è sempre un concetto che il segmentatore conosce:
    per questo label e prompt sono separati.
    """

    display_label: str
    segmentation_prompts: list[str]
    aliases: list[str] = field(default_factory=list)
    discovered: bool = False  # proposto dallo stage 1, non presente nel seme

    @property
    def keys(self) -> set[str]:
        return {s.lower() for s in [self.display_label, *self.segmentation_prompts, *self.aliases]}


def _no_prompt_twins(objects: list[dict]) -> None:
    """Due concetti con lo stesso insieme *completo* di prompt sono lo stesso concetto.

    Condividere UN prompt e' legittimo e previsto — un prompt e' una query per SAM 3, non
    un nome, e la disambiguazione la fa l'annotatore. Condividerli TUTTI no: le detection
    escono identiche byte a byte, e il dedup — che opera *dentro* un concetto — non le
    puo' fondere. In piu' la segmentazione gira due volte per niente.

    Avviso e non eccezione: il vocabolario e' un file che l'utente cura a mano e che lo
    stage 1 fa crescere, e non deve poter rompere la pipeline a meta' esecuzione.
    """
    visti: dict[frozenset, str] = {}
    for o in objects:
        chiave = frozenset(s.lower() for s in o["segmentation_prompts"])
        if chiave in visti:
            logger.warning(
                "«{}» e «{}» hanno gli stessi prompt {}: sono lo stesso concetto per il "
                "segmentatore. Fondili, e metti l'uno fra gli alias dell'altro.",
                o["display_label"], visti[chiave], sorted(chiave),
            )
        visti.setdefault(chiave, o["display_label"])


@dataclass(slots=True)
class Vocabulary:
    concepts: list[Concept]
    roi_prompts: list[str]
    roi_aliases: list[str] = field(default_factory=list)
    excluded: list[str] = field(default_factory=list)

    @classmethod
    def load(cls, path: Path) -> Vocabulary:
        import yaml

        raw = yaml.safe_load(path.read_text())
        _no_prompt_twins(raw["objects"])
        return cls(
            concepts=[
                Concept(
                    display_label=o["display_label"],
                    segmentation_prompts=list(o["segmentation_prompts"]),
                    aliases=list(o.get("aliases") or []),
                )
                for o in raw["objects"]
            ],
            roi_prompts=list(raw["roi"]["segmentation_prompts"]),
            roi_aliases=list(raw["roi"].get("aliases") or []),
            excluded=list(raw.get("exclude") or []),
        )

    def ignores(self, phrase: str) -> bool:
        """Phrase che non descrivono un'istanza: il piano stesso, e le parti.

        Il piano è il confine dell'inventario, non un suo contenuto. Le parti sono
        escluse dalla regola "oggetto funzionale intero" di CONTEXT.md.
        """
        return phrase.lower().strip() in {
            s.lower() for s in [*self.roi_prompts, *self.roi_aliases, *self.excluded]
        }

    def match(self, phrase: str) -> Concept | None:
        p = phrase.lower().strip()
        return next((c for c in self.concepts if p in c.keys), None)

    def resolve(self, phrase: str) -> Concept:
        """Concetto esistente, o nuovo concetto che usa la frase stessa come prompt.

        Un termine sconosciuto non viene scartato: l'inventario deve poter crescere.
        """
        hit = self.match(phrase)
        if hit:
            return hit
        c = Concept(display_label=phrase, segmentation_prompts=[phrase], discovered=True)
        self.concepts.append(c)
        return c
