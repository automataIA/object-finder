"""Stage 3 — da detection a inventario.

Tre problemi distinti, tenuti distinti:

1. **Confini della scena** — la ROI tavolo scarta pavimento, sedia e zaino a terra
   con una regola geometrica invece che con una lista di parole.
2. **Duplicazione** — stessa istanza vista da più tile o da più prompt.
3. **Contenimento** — NON è duplicazione. IoS(clip, contenitore) = 1.0: una
   soppressione ingenua cancellerebbe esattamente la minuteria che dobbiamo trovare.
   Per questo la soppressione opera **solo dentro lo stesso concetto**.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field, replace
from functools import reduce
from itertools import combinations

import numpy as np
from loguru import logger

from object_finder import geometry as g
from object_finder.types import Detection, Instance, Tile


@dataclass(frozen=True)
class Params:
    """Soglie e interruttori della riconciliazione. I default *sono* la pipeline.

    Gli interruttori esistono per le ablation di `bench --report`: ognuno spegne una delle
    scelte documentate in questo modulo, così il suo contributo si misura sul dev set
    invece di affermarlo.
    """

    suppress: float = 0.70  # stesso concetto, sovrapposizione alta → duplicato
    ios_nest: float = 0.85  # concetti diversi, contenuto quasi tutto dentro → parent/child
    area_ratio_nest: float = 0.5  # il figlio deve essere nettamente più piccolo del genitore
    box_prefilter: float = 0.30
    roi_coverage: float = 0.20  # quota della maschera che deve cadere sul piano perché l'oggetto sia «sul tavolo»
    stitch_band: float = 0.85  # accordo minimo nella cucitura perché due frammenti siano lo stesso oggetto
    min_band_px: int = 200  # sotto, nella banda non c'è abbastanza da confrontare: il rapporto è rumore

    tiles: bool = True  # False: solo la passata full, cioè SAM 3 senza tiling
    ownership: bool = True  # False: anche le detection dei tile fuori dal proprio core_box
    roi: bool = True  # False: nessun confine di scena
    dedup_metric: str = "ios"  # "iou": soppressione come una NMS classica
    stitch: bool = True
    full_as_bridge: bool = False  # True: la full che copre più gruppi li fonde (il vecchio difetto)
    merge_ambiguous: bool = True

    def same(self, a: Detection, b: Detection) -> bool:
        """Stesso oggetto, dentro un concetto: prefiltro sui box, poi le maschere."""
        if g.box_ios(a.box, b.box) < self.box_prefilter:
            return False
        overlap = g.mask_iou if self.dedup_metric == "iou" else g.mask_ios
        return overlap(a.mask_rle, b.mask_rle) >= self.suppress


DEFAULT = Params()


@dataclass
class _Node:
    """Istanza candidata: una detection eletta a rappresentante + le sue conferme."""

    det: Detection
    labels: list[str]
    provenance: list[dict] = field(default_factory=list)
    stitched: bool = False  # assemblato da frammenti di tile diversi
    # Il rappresentante e' UNA delle detection del gruppo: la sua maschera non e' quella
    # del gruppo, e il suo `tile_index` non e' l'elenco dei tile che l'hanno visto. Per
    # decidere una cucitura serve il gruppo intero — 21 dei 126 gruppi di `foto.jpg`
    # hanno membri da piu' di un tile, quindi la differenza non e' teorica.
    parti: dict = field(default_factory=dict)   # unione delle maschere dei membri
    tiles: set[int | None] = field(default_factory=set)  # None: la passata full

    @property
    def area(self) -> int:
        return g.mask_area(self.det.mask_rle)


def _prov(d: Detection) -> dict:
    return {
        "prompt": d.prompt,
        "label": d.display_label,
        "source": d.source,
        "tile": d.tile_index,
        "score": round(d.score, 4),
    }


def roi_array(roi_dets: list[Detection], size: tuple[int, int]) -> np.ndarray:
    """Unione delle maschere ROI della passata full. Nessuna ROI → tutta l'immagine."""
    w, h = size
    if not roi_dets:
        logger.warning("nessuna ROI rilevata: inventario non delimitato")
        return np.ones((h, w), dtype=bool)
    out = np.zeros((h, w), dtype=bool)
    for d in roi_dets:
        out |= g.decode_mask(d.mask_rle)
    visible = out.mean()
    out = g.convex_hull_mask(out)
    logger.info(
        "ROI: {} maschere, {:.1%} di piano visibile → {:.1%} dopo lo scafo convesso",
        len(roi_dets), visible, out.mean(),
    )
    return out


def _inside(mask_rle: dict, roi_rle: dict, p: Params) -> bool:
    """Un oggetto è sul tavolo se una quota della sua maschera ci cade dentro.

    Era il centroide del box, e su un oggetto a cavallo del bordo sbagliava: lo scafo
    convesso è calcolato sul legno **visibile**, e un oggetto grande appoggiato al bordo
    nasconde proprio il legno che estenderebbe lo scafo sotto di sé. Più oggetto c'è,
    meno ROI c'è. Un punto solo non sa niente della forma; la frazione sì.

    La soglia è a massimo margine: sulla foto di riferimento la copertura è bimodale con
    un vuoto in [0.05, 0.35] e 0.20 ne è il centro. Non esiste un valore di principio —
    da una maschera vista dall'alto non si deduce se l'oggetto *poggia* sul tavolo —
    quindi resta un parametro da tarare sul dev set.
    """
    return g.mask_coverage(mask_rle, roi_rle) >= p.roi_coverage


def _group_tiles(dets: list[Detection], p: Params) -> list[_Node]:
    """Fase A — dedup fra sole detection da tile. Greedy e non transitivo.

    I tile interi vengono prima dei frammenti: un frammento sopravvive solo se nessuna
    vista intera lo copre. Le detection full qui non entrano affatto — è il difetto che
    questa fase chiude. Finché la full partecipava all'ordinamento, due oggetti adiacenti
    **entrambi** tagliati dai bordi tile non avevano nessuna vista intera davanti, la
    full arrivava per prima, diventava rappresentante e li assorbiva tutti e due:
    `mask_ios(frammento, full) = 1.0` sempre, per costruzione.
    """
    nodes: list[_Node] = []
    for d in sorted(dets, key=lambda x: (x.touches_inner_edge, -x.score)):
        hit = next((n for n in nodes if p.same(d, n.det)), None)
        if hit:
            hit.provenance.append(_prov(d))
            hit.parti = g.mask_union(hit.parti, d.mask_rle)
            hit.tiles.add(d.tile_index)
        else:
            nodes.append(
                _Node(
                    det=d,
                    labels=[d.display_label],
                    provenance=[_prov(d)],
                    parti=d.mask_rle,
                    tiles={d.tile_index},
                )
            )
    return nodes


def _band_agreement(a: dict, b: dict, band: dict, p: Params) -> float:
    """Quanto due maschere concordano sui pixel che **entrambi** i tile hanno visto.

    Fuori dalla banda condivisa ognuno vede cio' che all'altro e' stato ritagliato via, e
    l'IoS globale misura quella differenza — cioe' misura il taglio, non il disaccordo.
    Il documento id 55/56 di `foto.jpg` lo dice in due numeri: IoS globale **0.541**,
    sotto la soglia di soppressione, contro **0.995** di accordo dentro la banda t8~t9.

    Dentro la banda la metrica e' **IoU e non IoS**. La banda esiste per togliere
    l'asimmetria del ritaglio: usarci dentro `intersezione / area minore` la
    rimetterebbe, perche' una maschera interamente contenuta nell'altra segna 1.0 anche
    quando le due viste discordano su tutto il resto — contenimento, non accordo. Sulla
    fixture la differenza e' netta e ha un solo colore: le coppie che l'IoS tiene e l'IoU
    scarta sono **tutte del cavo**, l'oggetto le cui viste per tile sono davvero porzioni
    diverse; le continuazioni vere stanno tutte sopra 0.947.

    Con meno di `min_band_px` px per parte non c'e' evidenza e il rapporto e' rumore:
    restituisce 0.0, che e' anche cio' che serve a non saldare.
    """
    ab, bb = g.mask_and(a, band), g.mask_and(b, band)
    if min(g.mask_area(ab), g.mask_area(bb)) < p.min_band_px:
        return 0.0
    return g.mask_iou(ab, bb)


def _seam(a: Tile, b: Tile, size: tuple[int, int]) -> dict | None:
    """La cucitura fra due tile: la striscia che entrambi hanno ritagliato, in RLE.

    Vale solo per tile **ortogonali**. Due tile in diagonale si intersecano in un angolo
    di 256x256: e' poco, ed e' la zona piu' lontana dal centro di entrambi i ritagli —
    esattamente dove le maschere sono peggiori. Sulla fixture quell'angolo produceva gia'
    una saldatura, sul cavo. Il criterio e' geometrico e non una soglia: la striscia deve
    attraversare per intero una delle due dimensioni di **entrambi** i ritagli.
    """
    box = g.box_intersection(a.crop_box, b.crop_box)
    if box is None:
        return None
    lati = lambda t: (t.crop_box[2] - t.crop_box[0], t.crop_box[3] - t.crop_box[1])  # noqa: E731
    bw, bh = box[2] - box[0], box[3] - box[1]
    if not (all(bh == lati(t)[1] for t in (a, b)) or all(bw == lati(t)[0] for t in (a, b))):
        return None
    return g.box_to_rle(box, size)


def _stitch(nodes: list[_Node], tiles: dict[int, Tile], size: tuple[int, int], p: Params) -> list[_Node]:
    """Fase B — salda i frammenti che si continuano a cavallo di una cucitura di tile.

    Ogni legame e' verificato per conto suo, **solo** fra tile ortogonali e **solo**
    dentro la loro cucitura: non e' il "merge di frammenti arbitrari" che il piano vieta,
    che sarebbe una fusione per prossimita'. Qui la prossimita' non basta mai: serve che i
    due tile abbiano visto gli stessi pixel e siano d'accordo su cosa c'era.

    Il confronto usa `parti` e `tiles` del gruppo, non la detection rappresentante: il
    rappresentante e' uno dei membri, e cio' che la fase A gli ha assorbito da altri tile
    sarebbe invisibile qui.

    Nessun prefiltro sui box. Due frammenti larghi quanto il tile su una cucitura di 256
    px hanno IoS di box ~0.25, sotto `box_prefilter`: il prefiltro scarterebbe proprio le
    continuazioni piu' grandi. Il minimo di area nella cucitura fa gia' da filtro, ed e'
    un filtro sulle maschere invece che sui rettangoli.

    L'unione e' transitiva (union-find) perche' un oggetto puo' attraversare piu'
    cuciture, ma la transitivita' cammina solo su legami gia' verificati uno per uno.
    """
    cuciture: dict[tuple[int, int], dict | None] = {}

    def seam_of(i: int, j: int) -> dict | None:
        k = (min(i, j), max(i, j))
        if k not in cuciture:
            cuciture[k] = _seam(tiles[k[0]], tiles[k[1]], size)
        return cuciture[k]

    def accordo(a: _Node, b: _Node) -> float:
        """Il meglio su tutte le cuciture che separano un tile di `a` da uno di `b`."""
        migliore = 0.0
        for ti in a.tiles:
            for tj in b.tiles:
                if ti == tj or ti is None or tj is None:
                    continue
                seam = seam_of(ti, tj)
                if seam is not None:
                    migliore = max(migliore, _band_agreement(a.parti, b.parti, seam, p))
        return migliore

    padre = list(range(len(nodes)))

    def trova(x: int) -> int:
        while padre[x] != x:
            padre[x] = padre[padre[x]]
            x = padre[x]
        return x

    saldati = 0
    for i, j in combinations(range(len(nodes)), 2):
        a, b = nodes[i], nodes[j]
        if not (a.det.touches_inner_edge and b.det.touches_inner_edge):
            continue  # solo cio' che e' tagliato puo' continuare altrove
        if a.tiles == b.tiles:
            continue  # stessi tile: se fossero lo stesso oggetto li avrebbe fusi la fase A
        if accordo(a, b) >= p.stitch_band:
            ri, rj = trova(i), trova(j)
            if ri != rj:
                padre[rj] = ri
                saldati += 1

    if not saldati:
        return nodes

    gruppi: dict[int, list[_Node]] = defaultdict(list)
    for k, n in enumerate(nodes):
        gruppi[trova(k)].append(n)

    out: list[_Node] = []
    for membri in gruppi.values():
        if len(membri) == 1:
            out.append(membri[0])
            continue
        rep = max(membri, key=lambda n: n.area)
        mask = reduce(g.mask_union, [n.parti for n in membri])
        box = g.box_hull([n.det.box for n in membri])
        # `touches_inner_edge` va ricalcolato: il rappresentante e' un membro, e la sua
        # dice che *lui* era tagliato — cosa vera per costruzione, perche' solo i tagliati
        # entrano in una cucitura. Dopo la saldatura conta il ritaglio del gruppo. Il
        # rettangolo che racchiude i ritagli sopravvaluta la copertura se il gruppo e' a
        # L; con due tile e' esatto, ed e' il caso di tutti i gruppi di `foto.jpg`.
        visto = g.box_hull([tiles[i].crop_box for n in membri for i in n.tiles if i is not None])
        out.append(
            _Node(
                det=replace(
                    rep.det, box=box, mask_rle=mask,
                    touches_inner_edge=g.touches_crop_edge(box, visto, size),
                ),
                labels=list(rep.labels),
                provenance=[p for n in membri for p in n.provenance],
                stitched=True,
                parti=mask,
                tiles={x for n in membri for x in n.tiles},
            )
        )
    logger.debug("stitching: {} legami, {} → {} nodi", saldati, len(nodes), len(out))
    return out


def _attach_fulls(nodes: list[_Node], fulls: list[Detection], p: Params) -> list[_Node]:
    """Fase C — la full è fallback, mai autorità, e mai ponte.

    Quanti gruppi copre? Nessuno: è l'oggetto grande che nessun tile tiene intero, e
    diventa un nodo suo. Uno: lo conferma, e ne prende il posto come rappresentante se
    la sua maschera è più grande. **Due o più: fa da ponte e si scarta** — è così che
    due clip adiacenti diventano una clip sola.

    Deve girare **dopo** lo stitching. Lo zaino di `foto.jpg` è la prova: i frammenti
    di t18 e t19 hanno IoS reciproca 0.25, quindi da soli restano due gruppi, la full ne
    coprirebbe due e verrebbe scartata come ponte — rimettendo lo zaino a pezzi. Saldati
    prima, sono un gruppo solo e la full lo conferma.
    """
    for d in sorted(fulls, key=lambda x: -x.score):
        coperti = [n for n in nodes if p.same(d, n.det)]
        if not coperti:
            nodes.append(_Node(det=d, labels=[d.display_label], provenance=[_prov(d)]))
        elif len(coperti) == 1:
            n = coperti[0]
            n.provenance.append(_prov(d))
            if g.mask_area(d.mask_rle) > n.area:
                n.det = d
        elif p.full_as_bridge:
            # Solo per l'ablation: il comportamento che questa fase ha sostituito.
            for n in coperti[1:]:
                coperti[0].provenance += n.provenance
                nodes.remove(n)
            coperti[0].det = d
            coperti[0].provenance.append(_prov(d))
        else:
            logger.debug(
                "full «{}» scartata: farebbe da ponte fra {} gruppi", d.prompt, len(coperti)
            )
    return nodes


def _dedup_within_concept(
    dets: list[Detection], tiles: dict[int, Tile], size: tuple[int, int], p: Params
) -> list[_Node]:
    nodes = _group_tiles([d for d in dets if d.source == "tile"], p)
    if p.stitch:
        nodes = _stitch(nodes, tiles, size, p)
    return _attach_fulls(nodes, [d for d in dets if d.source == "full"], p)


def _merge_ambiguous(nodes: list[_Node], p: Params) -> list[_Node]:
    """Concetti diversi sullo **stesso** oggetto: una istanza, piu' label candidate.

    Il criterio resta IoS piu' un rapporto d'area, perche' e' il criterio giusto: due
    prompt diversi sullo stesso oggetto danno spesso maschere di estensione diversa —
    «molletta per capelli» ritaglia il corpo, «clip metallica» prende anche i bracci — e
    l'IoU le separerebbe pur essendo lo stesso oggetto. Sulla fixture l'IoU perdeva
    esattamente quella coppia: IoS 0.981, due istanze per un oggetto solo.

    Il ponte non si chiude irrigidendo la metrica ma guardando il **grafo**. Una maschera
    grossolana di area 2A su due oggetti adiacenti di area A ha IoS 1.0 con entrambi e
    supera qualunque rapporto d'area: cio' che la tradisce e' che i due non si toccano fra
    loro. Quindi si procede **dal piu' piccolo al piu' grande** e chi copre due gruppi gia'
    distinti non entra in nessuno dei due: non e' una prova di identita', e' evidenza
    ambigua, e resta una istanza a se' invece di fonderne due in una.

    Vince la label con lo score SAM piu' alto; a parita', l'ordine alfabetico. Contare le
    conferme sembrava piu' prudente, ma le conferme contano i *prompt*: un concetto del
    seme con due prompt batteva la frase scoperta, che ne ha uno ed e' piu' specifica. Su
    D2S le label palesemente sbagliate scendono da 22 a 5 («backpack» su un sacchetto di
    pasta: da 14 a 4); sulla foto di sviluppo, su cui il seme e' tarato, da 71 a 67 giuste
    su 73.
    """
    out: list[_Node] = []
    for n in sorted(nodes, key=lambda x: x.area):
        coperti = [
            m
            for m in out
            if g.box_ios(n.det.box, m.det.box) >= p.box_prefilter
            and g.mask_ios(n.det.mask_rle, m.det.mask_rle) >= p.ios_nest
            and min(n.area, m.area) >= p.area_ratio_nest * max(n.area, m.area)
        ]
        if len(coperti) != 1:
            if len(coperti) > 1:
                logger.debug(
                    "«{}» copre {} gruppi distinti: evidenza ambigua, non fusa",
                    n.labels[0], len(coperti),
                )
            out.append(n)
            continue
        hit = coperti[0]
        # L'ordine di scansione e' dal piu' piccolo: serve alla regola sul grafo, non a
        # scegliere la geometria. Il rappresentante resta la maschera piu' grande, come
        # in `_attach_fulls`, altrimenti la fusione rimpicciolirebbe l'istanza.
        if n.area > hit.area:
            hit.det, hit.parti, hit.stitched = n.det, n.parti, n.stitched
            hit.tiles = set(n.tiles)
        hit.provenance += n.provenance
        for label in n.labels:
            if label not in hit.labels:
                hit.labels.append(label)
        hit.labels.sort(key=lambda label: (-max(p["score"] for p in hit.provenance if p["label"] == label), label))
    return out


def _assign_parents(instances: list[Instance], p: Params) -> None:
    """Contenimento fra concetti diversi: relazione, non duplicato.

    Genitore = il più piccolo che contiene. Un oggetto in un contenitore dentro una
    scatola deve appendersi al contenitore, non alla scatola.
    """
    order = sorted(instances, key=lambda i: g.mask_area(i.mask_rle))
    for i, child in enumerate(order):
        ca = g.mask_area(child.mask_rle)
        for parent in order[i + 1 :]:
            pa = g.mask_area(parent.mask_rle)
            if ca >= p.area_ratio_nest * pa:
                continue
            if g.box_ios(child.box, parent.box) < p.box_prefilter:
                continue
            if g.mask_ios(child.mask_rle, parent.mask_rle) >= p.ios_nest:
                child.parent_id = parent.id
                break


def reconcile(
    dets: list[Detection], roi_dets: list[Detection], size: tuple[int, int], p: Params = DEFAULT
) -> list[Instance]:
    if not p.tiles:
        dets = [d for d in dets if d.source == "full"]

    owned = [d for d in dets if d.source == "full" or d.authoritative or not p.ownership]
    logger.info("ownership: {}/{} detection autorevoli", len(owned), len(dets))

    if p.roi:
        roi_rle = g.encode_mask(roi_array(roi_dets, size))
        inside = [d for d in owned if _inside(d.mask_rle, roi_rle, p)]
    else:
        inside = owned
    logger.info("ROI: {}/{} detection sul tavolo", len(inside), len(owned))

    groups: dict[str, list[Detection]] = defaultdict(list)
    for d in inside:
        groups[d.display_label].append(d)

    tiles = {t.index: t for t in g.tiles(size)}
    nodes: list[_Node] = []
    for label, ds in groups.items():
        kept = _dedup_within_concept(ds, tiles, size, p)
        logger.debug("{}: {} detection → {} istanze", label, len(ds), len(kept))
        nodes += kept
    logger.info("dedup per concetto: {} → {} istanze", len(inside), len(nodes))

    if p.merge_ambiguous:
        nodes = _merge_ambiguous(nodes, p)
        logger.info("merge ambigui: {} istanze", len(nodes))

    instances = [
        Instance(
            id=i,
            display_label=n.labels[0],
            box=n.det.box,
            mask_rle=n.det.mask_rle,
            score=max(p["score"] for p in n.provenance),
            candidate_labels=n.labels[1:],
            flags=(["fragment"] if n.det.touches_inner_edge else [])
            + (["stitched"] if n.stitched else [])
            # dalla provenance, non dal rappresentante: una full confermata da un tile
            # non è «solo full», e il flag mentirebbe.
            + (["full_only"] if all(p["source"] == "full" for p in n.provenance) else []),
            provenance=n.provenance,
        )
        for i, n in enumerate(sorted(nodes, key=lambda x: (x.labels[0], x.det.box)), start=1)
    ]
    _assign_parents(instances, p)
    logger.info("nesting: {} istanze con parent", sum(i.parent_id is not None for i in instances))
    return instances
