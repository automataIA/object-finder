//! Stage 3 — da detection a inventario: `object_finder/reconcile.py` coi soli default.
//!
//! Le ablation (`Params` con gli interruttori) restano in Python, in `bench --report`:
//! qui c'è il percorso di prodotto. I commenti sul *perché* di ogni fase stanno nel
//! modulo Python; qui solo quello che serve a non divergere da lui.
//!
//! Ordini e pareggi sono quelli di Python: `sorted` è stabile, `max`/`min` per chiave
//! tengono il primo a parità. Tutti e due decidono quale detection rappresenta un gruppo.

use crate::geometry as g;
use crate::rle::Rle;
use crate::types::{BoxI, Detection, Instance, Prov, Tile, round4};
use image::RgbImage;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

const SUPPRESS: f64 = 0.70;
const IOS_NEST: f64 = 0.85;
const AREA_RATIO_NEST: f64 = 0.5;
const BOX_PREFILTER: f64 = 0.30;
const ROI_COVERAGE: f64 = 0.20;
const STITCH_BAND: f64 = 0.85;
const MIN_BAND_PX: u64 = 200;
const PART_COVERAGE: f64 = 0.5;
/// Oggetto sottile: la maschera copre meno di questa quota del suo box (cavo 0.02–0.16,
/// documenti ~0.48 su `foto`). Un oggetto sottile e dritto ha il box pieno e qui non entra.
const THIN_FILL: f64 = 0.20;
/// Due pezzi sottili si toccano se le maschere distano al più tanti pixel (Chebyshev).
const TOUCH_PX: i64 = 2;
/// Colori mediani più lontani di così (distanza RGB 0–255) sono oggetti diversi.
const COLOUR_MAX: f64 = 40.0;
/// Un frammento delle sole tile coperto almeno così dalle altre istanze è un doppione.
const FRAGMENT_COVERED: f64 = 0.85;

fn same(a: &Detection, b: &Detection) -> bool {
    g::box_ios(a.bbox, b.bbox) >= BOX_PREFILTER && a.mask_rle.ios(&b.mask_rle) >= SUPPRESS
}

struct Node {
    det: Detection,
    labels: Vec<String>,
    provenance: Vec<Prov>,
    stitched: bool,
    joined: bool,
    parti: Option<Rle>, // None: nodo nato da una full, fuori dalla cucitura
    tiles: BTreeSet<Option<usize>>,
}

impl Node {
    fn area(&self) -> u64 {
        self.det.mask_rle.area()
    }
}

fn prov(d: &Detection) -> Prov {
    Prov {
        prompt: d.prompt.clone(),
        label: d.display_label.clone(),
        source: d.source.clone(),
        tile: d.tile_index,
        score: round4(d.score),
    }
}

/// Indici ordinati per chiave, a parità nell'ordine d'ingresso (`sorted` di Python).
fn order_by<K: PartialOrd>(n: usize, key: impl Fn(usize) -> K) -> Vec<usize> {
    let keys: Vec<K> = (0..n).map(key).collect();
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&a, &b| keys[a].partial_cmp(&keys[b]).expect("chiavi senza NaN"));
    idx
}

/// Indice del primo massimo, come `max(key=...)` di Python.
fn first_max<T>(items: &[T], key: impl Fn(&T) -> u64) -> usize {
    let mut best = 0;
    for (i, x) in items.iter().enumerate().skip(1) {
        if key(x) > key(&items[best]) {
            best = i;
        }
    }
    best
}

/// Unione delle maschere ROI della passata full, poi lo scafo convesso.
fn roi_mask(roi: &[Detection], size: (i64, i64)) -> Rle {
    let (w, h) = (size.0 as usize, size.1 as usize);
    if roi.is_empty() {
        eprintln!("no ROI detected: inventory not bounded");
        return Rle { h: h as u32, w: w as u32, counts: vec![0, (h * w) as u32] };
    }
    let mut dense = vec![false; h * w];
    for d in roi {
        d.mask_rle.decode_into(&mut dense);
    }
    Rle::encode(&g::convex_hull_mask(&dense, h, w), h as u32, w as u32)
}

/// Fase A — dedup fra sole detection da tile; gli interi prima dei frammenti.
fn group_tiles(dets: Vec<Detection>) -> Vec<Node> {
    let order = order_by(dets.len(), |i| (dets[i].touches_inner_edge, -dets[i].score));
    let mut nodes: Vec<Node> = Vec::new();
    for i in order {
        let d = &dets[i];
        if let Some(hit) = nodes.iter_mut().find(|n| same(d, &n.det)) {
            hit.provenance.push(prov(d));
            hit.parti = hit.parti.as_ref().map(|p| p.merge(&d.mask_rle, false));
            hit.tiles.insert(d.tile_index);
        } else {
            nodes.push(Node {
                det: d.clone(),
                labels: vec![d.display_label.clone()],
                provenance: vec![prov(d)],
                stitched: false,
                joined: false,
                parti: Some(d.mask_rle.clone()),
                tiles: BTreeSet::from([d.tile_index]),
            });
        }
    }
    nodes
}

/// Accordo (IoU) di due maschere dentro la cucitura; sotto `MIN_BAND_PX` è rumore: 0.
fn band_agreement(a: &Rle, b: &Rle, band: &Rle) -> f64 {
    let (ab, bb) = (a.merge(band, true), b.merge(band, true));
    if ab.area().min(bb.area()) < MIN_BAND_PX {
        return 0.0;
    }
    ab.iou(&bb)
}

/// La cucitura fra due tile ortogonali: la striscia che entrambi hanno ritagliato.
fn seam(a: &Tile, b: &Tile, size: (i64, i64)) -> Option<Rle> {
    let bx = g::box_intersection(a.crop_box, b.crop_box)?;
    let sides = |t: &Tile| (t.crop_box[2] - t.crop_box[0], t.crop_box[3] - t.crop_box[1]);
    let (bw, bh) = (bx[2] - bx[0], bx[3] - bx[1]);
    let full_h = [a, b].iter().all(|t| bh == sides(t).1);
    let full_w = [a, b].iter().all(|t| bw == sides(t).0);
    if !(full_h || full_w) {
        return None;
    }
    Some(Rle::from_box(g::clip_box(bx, size), size.1 as u32, size.0 as u32))
}

/// Radice di `x` nella union-find, con dimezzamento del cammino.
fn find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

/// Fase B — salda i frammenti che si continuano a cavallo di una cucitura.
fn stitch(nodes: Vec<Node>, tiles: &HashMap<usize, Tile>, size: (i64, i64)) -> Vec<Node> {
    let mut seams: HashMap<(usize, usize), Option<Rle>> = HashMap::new();
    let mut agreement = |a: &Node, b: &Node| -> f64 {
        let mut best = 0.0f64;
        for &ti in &a.tiles {
            for &tj in &b.tiles {
                let (Some(ti), Some(tj)) = (ti, tj) else { continue };
                if ti == tj {
                    continue;
                }
                let k = (ti.min(tj), ti.max(tj));
                let s = seams.entry(k).or_insert_with(|| seam(&tiles[&k.0], &tiles[&k.1], size));
                if let (Some(s), Some(pa), Some(pb)) = (s.as_ref(), &a.parti, &b.parti) {
                    best = best.max(band_agreement(pa, pb, s));
                }
            }
        }
        best
    };

    let mut parent: Vec<usize> = (0..nodes.len()).collect();
    let mut welded = 0;
    for i in 0..nodes.len() {
        for j in i + 1..nodes.len() {
            let (a, b) = (&nodes[i], &nodes[j]);
            if !(a.det.touches_inner_edge && b.det.touches_inner_edge) || a.tiles == b.tiles {
                continue;
            }
            if agreement(a, b) >= STITCH_BAND {
                let (ri, rj) = (find(&mut parent, i), find(&mut parent, j));
                if ri != rj {
                    parent[rj] = ri;
                    welded += 1;
                }
            }
        }
    }
    if welded == 0 {
        return nodes;
    }

    // gruppi nell'ordine in cui compare la loro radice, come il dict di Python
    let mut roots: Vec<usize> = Vec::new();
    let mut groups: HashMap<usize, Vec<Node>> = HashMap::new();
    for (k, n) in nodes.into_iter().enumerate() {
        let r = find(&mut parent, k);
        if !groups.contains_key(&r) {
            roots.push(r);
        }
        groups.entry(r).or_default().push(n);
    }
    let mut out = Vec::new();
    for r in roots {
        let mut members = groups.remove(&r).expect("radice registrata");
        if members.len() == 1 {
            out.push(members.pop().expect("un membro"));
            continue;
        }
        let rep = first_max(&members, Node::area);
        let mut mask = members[0].parti.clone().expect("i nodi da tile hanno le parti");
        for n in &members[1..] {
            mask = mask.merge(n.parti.as_ref().expect("i nodi da tile hanno le parti"), false);
        }
        let bbox = g::box_hull(members.iter().map(|n| &n.det.bbox));
        let crops: Vec<BoxI> = members
            .iter()
            .flat_map(|n| n.tiles.iter().flatten().map(|i| tiles[i].crop_box))
            .collect();
        let seen = g::box_hull(&crops);
        let mut det = members[rep].det.clone();
        det.bbox = bbox;
        det.mask_rle = mask.clone();
        det.touches_inner_edge = g::touches_crop_edge(bbox, seen, size);
        out.push(Node {
            det,
            labels: members[rep].labels.clone(),
            provenance: members.iter().flat_map(|n| n.provenance.iter().cloned()).collect(),
            stitched: true,
            joined: false,
            parti: Some(mask),
            tiles: members.iter().flat_map(|n| n.tiles.iter().copied()).collect(),
        });
    }
    out
}

/// Fase C — la full è fallback, mai autorità, e mai ponte.
fn attach_fulls(mut nodes: Vec<Node>, fulls: Vec<Detection>) -> Vec<Node> {
    let order = order_by(fulls.len(), |i| -fulls[i].score);
    for i in order {
        let d = &fulls[i];
        let covered: Vec<usize> = (0..nodes.len()).filter(|&k| same(d, &nodes[k].det)).collect();
        match covered.as_slice() {
            [] => nodes.push(Node {
                det: d.clone(),
                labels: vec![d.display_label.clone()],
                provenance: vec![prov(d)],
                stitched: false,
                joined: false,
                parti: None,
                tiles: BTreeSet::new(),
            }),
            [k] => {
                let n = &mut nodes[*k];
                n.provenance.push(prov(d));
                if d.mask_rle.area() > n.area() {
                    n.det = d.clone();
                }
            }
            _ => {} // farebbe da ponte fra più gruppi: si scarta
        }
    }
    nodes
}

/// Fase C1 — il ponte confermato. Una detection che copre più gruppi dello stesso concetto
/// di solito fonde oggetti diversi, e `attach_fulls` la scarta; ma se lo stesso ponte lo
/// vedono due viste diverse (la full e una tile, o due tile), i gruppi sono pezzi di un
/// oggetto solo: un foglio in parte all'ombra, spezzato in tre. Il gruppo prende anche la
/// maschera del ponte con lo score più alto. Il ponte di una vista sola resta scartato.
fn join_bridges(mut nodes: Vec<Node>, dets: &[Detection]) -> Vec<Node> {
    // per coppia di nodi: le viste (tile, `None` la full) che la coprono e la detection migliore
    type Views = (BTreeSet<Option<usize>>, usize);
    let mut pairs: BTreeMap<(usize, usize), Views> = BTreeMap::new();
    for (k, d) in dets.iter().enumerate() {
        let covered: Vec<usize> = (0..nodes.len()).filter(|&i| same(d, &nodes[i].det)).collect();
        for (x, &a) in covered.iter().enumerate() {
            for &b in &covered[x + 1..] {
                let e = pairs.entry((a, b)).or_insert_with(|| (BTreeSet::new(), k));
                e.0.insert(d.tile_index);
                if d.score > dets[e.1].score {
                    e.1 = k;
                }
            }
        }
    }
    let bridges: Vec<(usize, usize, usize)> =
        pairs.into_iter().filter(|(_, (views, _))| views.len() >= 2).map(|((a, b), (_, k))| (a, b, k)).collect();
    if bridges.is_empty() {
        return nodes;
    }
    let mut parent: Vec<usize> = (0..nodes.len()).collect();
    for &(a, b, _) in &bridges {
        let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
        if ra != rb {
            parent[rb] = ra;
        }
    }
    let mut best: BTreeMap<usize, usize> = BTreeMap::new();
    for &(a, _, k) in &bridges {
        let e = best.entry(find(&mut parent, a)).or_insert(k);
        if dets[k].score > dets[*e].score {
            *e = k;
        }
    }
    let before = nodes.len();
    for (r, k) in best {
        let d = &dets[k];
        // una tile è già nella provenance del gruppo che l'ha raccolta; la full era scartata
        let provenance = if d.source == "full" { vec![prov(d)] } else { vec![] };
        nodes.push(Node {
            det: d.clone(),
            labels: vec![d.display_label.clone()],
            provenance,
            stitched: false,
            joined: false,
            parti: Some(d.mask_rle.clone()),
            tiles: d.tile_index.into_iter().map(Some).collect(),
        });
        parent.push(r);
    }
    let out = weld(nodes, &mut parent);
    eprintln!("bridges confirmed by several views: {} → {} instances", before, out.len());
    out
}

fn is_thin(n: &Node) -> bool {
    let bb = n.det.bbox;
    let box_area = (bb[2] - bb[0]) * (bb[3] - bb[1]);
    box_area > 0 && (n.area() as f64) < THIN_FILL * box_area as f64
}

/// Un pezzo di maschera: densa nel box allargato di `TOUCH_PX`, e il colore mediano dei
/// pixel dell'immagine sotto la maschera.
struct Thin {
    b: BoxI,
    m: Vec<bool>,
    rgb: [f64; 3],
}

impl Thin {
    fn new(n: &Node, img: &RgbImage, buf: &mut [bool]) -> Self {
        let (w, h) = (i64::from(img.width()), i64::from(img.height()));
        let bb = n.det.bbox;
        let b = g::clip_box([bb[0] - TOUCH_PX, bb[1] - TOUCH_PX, bb[2] + TOUCH_PX, bb[3] + TOUCH_PX], (w, h));
        n.det.mask_rle.decode_into(buf);
        let (bw, bh) = ((b[2] - b[0]) as usize, (b[3] - b[1]) as usize);
        let mut m = vec![false; bw * bh];
        let mut ch: [Vec<u8>; 3] = Default::default();
        for y in 0..bh {
            for x in 0..bw {
                let (gx, gy) = (b[0] as usize + x, b[1] as usize + y);
                let k = gy * w as usize + gx;
                if buf[k] {
                    buf[k] = false; // la maschera sta nel box: così il buffer torna vuoto
                    m[y * bw + x] = true;
                    let px = img.get_pixel(gx as u32, gy as u32).0;
                    (0..3).for_each(|c| ch[c].push(px[c]));
                }
            }
        }
        let median = |v: &mut Vec<u8>| {
            let mid = v.len() / 2;
            f64::from(*v.select_nth_unstable(mid).1)
        };
        let rgb = [median(&mut ch[0]), median(&mut ch[1]), median(&mut ch[2])];
        Self { b, m, rgb }
    }

    fn at(&self, x: i64, y: i64) -> bool {
        let bw = self.b[2] - self.b[0];
        self.m[((y - self.b[1]) * bw + x - self.b[0]) as usize]
    }

    /// Un pixel di `other` sta a non più di `TOUCH_PX` da un pixel di `self`.
    fn touches(&self, other: &Thin) -> bool {
        let Some(i) = g::box_intersection(self.b, other.b) else { return false };
        for y in i[1]..i[3] {
            for x in i[0]..i[2] {
                if !other.at(x, y) {
                    continue;
                }
                let (y0, y1) = ((y - TOUCH_PX).max(self.b[1]), (y + TOUCH_PX + 1).min(self.b[3]));
                let (x0, x1) = ((x - TOUCH_PX).max(self.b[0]), (x + TOUCH_PX + 1).min(self.b[2]));
                if (y0..y1).any(|yy| (x0..x1).any(|xx| self.at(xx, yy))) {
                    return true;
                }
            }
        }
        false
    }

    fn same_colour(&self, other: &Thin) -> bool {
        let d2: f64 = (0..3).map(|c| (self.rgb[c] - other.rgb[c]).powi(2)).sum();
        d2.sqrt() <= COLOUR_MAX
    }
}

/// Fase B2 — i pezzi di un oggetto sottile (un cavo) dello stesso concetto, che si toccano
/// e hanno lo stesso colore, sono un oggetto solo. La cucitura non basta: due tile
/// restituiscono tratti diversi del cavo, che nella banda di overlap non coincidono.
fn join_thin(nodes: Vec<Node>, img: &RgbImage) -> Vec<Node> {
    let mut buf = vec![false; img.width() as usize * img.height() as usize];
    let thin: Vec<Option<Thin>> = nodes.iter().map(|n| is_thin(n).then(|| Thin::new(n, img, &mut buf))).collect();
    let mut parent: Vec<usize> = (0..nodes.len()).collect();
    let mut joined = 0;
    for i in 0..nodes.len() {
        for j in i + 1..nodes.len() {
            let (Some(a), Some(b)) = (&thin[i], &thin[j]) else { continue };
            if nodes[i].labels[0] != nodes[j].labels[0] || !a.same_colour(b) || !a.touches(b) {
                continue;
            }
            let (ri, rj) = (find(&mut parent, i), find(&mut parent, j));
            if ri != rj {
                parent[rj] = ri;
                joined += 1;
            }
        }
    }
    if joined == 0 {
        return nodes;
    }
    let out = weld(nodes, &mut parent);
    eprintln!("thin objects joined: {joined} links ({} → {} instances)", joined + out.len(), out.len());
    out
}

/// Un nodo per gruppo della union-find: maschere unite, box inviluppo, provenance di tutti.
fn weld(nodes: Vec<Node>, parent: &mut [usize]) -> Vec<Node> {
    let mut roots: Vec<usize> = Vec::new();
    let mut groups: HashMap<usize, Vec<Node>> = HashMap::new();
    for (k, n) in nodes.into_iter().enumerate() {
        let r = find(parent, k);
        if !groups.contains_key(&r) {
            roots.push(r);
        }
        groups.entry(r).or_default().push(n);
    }
    let mut out = Vec::new();
    for r in roots {
        let mut members = groups.remove(&r).expect("radice registrata");
        if members.len() == 1 {
            out.push(members.pop().expect("un membro"));
            continue;
        }
        let rep = first_max(&members, Node::area);
        let mask = members[1..].iter().fold(members[0].det.mask_rle.clone(), |m, n| m.merge(&n.det.mask_rle, false));
        let mut det = members[rep].det.clone();
        det.bbox = g::box_hull(members.iter().map(|n| &n.det.bbox));
        det.mask_rle = mask.clone();
        det.touches_inner_edge = members.iter().any(|n| n.det.touches_inner_edge);
        out.push(Node {
            det,
            labels: members[rep].labels.clone(),
            provenance: members.iter().flat_map(|n| n.provenance.iter().cloned()).collect(),
            stitched: members.iter().any(|n| n.stitched),
            joined: true,
            parti: Some(mask),
            tiles: members.iter().flat_map(|n| n.tiles.iter().copied()).collect(),
        });
    }
    out
}

/// Fase C2 — un connettore (la spina) è la testa del cavo che tocca: si fonde nel pezzo
/// sottile più grande che tocca, dello stesso colore e più grande di lui. Non sta
/// *dentro* il cavo, quindi l'annidamento e le parti non lo vedono.
fn attach_connectors(mut nodes: Vec<Node>, img: &RgbImage, connectors: &HashSet<String>) -> Vec<Node> {
    let mut buf = vec![false; img.width() as usize * img.height() as usize];
    let plug = |n: &Node| connectors.contains(&n.labels[0]);
    let thin: Vec<Option<Thin>> =
        nodes.iter().map(|n| (is_thin(n) && !plug(n)).then(|| Thin::new(n, img, &mut buf))).collect();
    let mut into: Vec<(usize, usize)> = Vec::new();
    for i in (0..nodes.len()).filter(|&i| plug(&nodes[i])) {
        let p = Thin::new(&nodes[i], img, &mut buf);
        let hosts: Vec<usize> = (0..nodes.len())
            .filter(|&j| {
                thin[j].as_ref().is_some_and(|c| nodes[j].area() > nodes[i].area() && c.same_colour(&p) && c.touches(&p))
            })
            .collect();
        if !hosts.is_empty() {
            into.push((i, hosts[first_max(&hosts, |&j| nodes[j].area())]));
        }
    }
    if into.is_empty() {
        return nodes;
    }
    for &(i, j) in &into {
        let (mask, bbox, inner) = (nodes[i].det.mask_rle.clone(), nodes[i].det.bbox, nodes[i].det.touches_inner_edge);
        let (prov, tiles) = (nodes[i].provenance.clone(), nodes[i].tiles.clone());
        let host = &mut nodes[j];
        host.det.mask_rle = host.det.mask_rle.merge(&mask, false);
        host.det.bbox = g::box_hull([&host.det.bbox, &bbox]);
        host.det.touches_inner_edge |= inner;
        host.parti = Some(host.det.mask_rle.clone());
        host.provenance.extend(prov);
        host.tiles.extend(tiles);
        host.joined = true;
    }
    eprintln!("connectors joined to their cable: {}", into.len());
    let dead: HashSet<usize> = into.iter().map(|&(i, _)| i).collect();
    nodes.into_iter().enumerate().filter(|(k, _)| !dead.contains(k)).map(|(_, n)| n).collect()
}

/// Fase C3 — un frammento (tagliato dal bordo interno di una tile) visto solo dalle tile,
/// già coperto dalle altre istanze, è un loro doppione con un altro nome: un tratto di cavo
/// chiamato `black object`, una busta che fa da ponte fra due documenti. Si toglie e la
/// sua provenance passa a chi ne copre più pixel. Un oggetto intero dentro un
/// contenitore non tocca il bordo della tile e resta.
fn drop_covered_fragments(mut nodes: Vec<Node>) -> Vec<Node> {
    let order = order_by(nodes.len(), |i| nodes[i].area());
    let mut dead = vec![false; nodes.len()];
    for i in order {
        let n = &nodes[i];
        if !n.det.touches_inner_edge || n.provenance.iter().any(|p| p.source != "tile") {
            continue;
        }
        let others: Vec<usize> = (0..nodes.len())
            .filter(|&k| k != i && !dead[k] && g::box_intersection(n.det.bbox, nodes[k].det.bbox).is_some())
            .collect();
        let Some((&first, rest)) = others.split_first() else { continue };
        let union = rest.iter().fold(nodes[first].det.mask_rle.clone(), |m, &k| m.merge(&nodes[k].det.mask_rle, false));
        if n.det.mask_rle.coverage(&union) < FRAGMENT_COVERED {
            continue;
        }
        let inter: Vec<u64> = others.iter().map(|&k| n.det.mask_rle.inter_union(&nodes[k].det.mask_rle).0).collect();
        let host = others[first_max(&inter, |&v| v)];
        dead[i] = true;
        let moved = nodes[i].provenance.clone();
        nodes[host].provenance.extend(moved);
    }
    let dropped = dead.iter().filter(|&&d| d).count();
    if dropped > 0 {
        eprintln!("covered fragments dropped: {dropped} ({} → {} instances)", nodes.len(), nodes.len() - dropped);
    }
    nodes.into_iter().zip(dead).filter(|(_, d)| !d).map(|(n, _)| n).collect()
}

/// Concetti diversi sullo stesso oggetto: un'istanza, più label candidate.
fn merge_ambiguous(nodes: Vec<Node>) -> Vec<Node> {
    let order = order_by(nodes.len(), |i| nodes[i].area());
    let mut slots: Vec<Option<Node>> = nodes.into_iter().map(Some).collect();
    let mut out: Vec<Node> = Vec::new();
    for i in order {
        let n = slots[i].take().expect("ogni nodo una volta");
        let na = n.area();
        let covered: Vec<usize> = (0..out.len())
            .filter(|&k| {
                let m = &out[k];
                let ma = m.area();
                g::box_ios(n.det.bbox, m.det.bbox) >= BOX_PREFILTER
                    && n.det.mask_rle.ios(&m.det.mask_rle) >= IOS_NEST
                    && na.min(ma) as f64 >= AREA_RATIO_NEST * na.max(ma) as f64
            })
            .collect();
        let [k] = covered.as_slice() else {
            out.push(n);
            continue;
        };
        let hit = &mut out[*k];
        if na > hit.area() {
            hit.det = n.det;
            hit.parti = n.parti;
            hit.stitched = n.stitched;
            hit.joined = n.joined;
            hit.tiles = n.tiles;
        }
        hit.provenance.extend(n.provenance);
        for label in n.labels {
            if !hit.labels.contains(&label) {
                hit.labels.push(label);
            }
        }
        let best = |label: &str| {
            hit.provenance
                .iter()
                .filter(|p| p.label == label)
                .map(|p| p.score)
                .fold(f64::NEG_INFINITY, f64::max)
        };
        let keys: Vec<(f64, String)> = hit.labels.iter().map(|l| (-best(l), l.clone())).collect();
        let mut idx: Vec<usize> = (0..keys.len()).collect();
        idx.sort_by(|&a, &b| keys[a].partial_cmp(&keys[b]).expect("score senza NaN"));
        hit.labels = idx.into_iter().map(|i| keys[i].1.clone()).collect();
    }
    out
}

/// Fase D — la parte o la materia del genitore non è un contenuto: si assorbe.
fn absorb_parts(mut nodes: Vec<Node>, materials: &HashSet<String>) -> Vec<Node> {
    let order = order_by(nodes.len(), |i| nodes[i].area());
    let mut dead = vec![false; nodes.len()];
    for i in order {
        if dead[i] {
            continue;
        }
        let (n, na) = (&nodes[i], nodes[i].area());
        let containers: Vec<usize> = (0..nodes.len())
            .filter(|&k| {
                let m = &nodes[k];
                k != i
                    && !dead[k]
                    && g::box_ios(n.det.bbox, m.det.bbox) >= BOX_PREFILTER
                    && n.det.mask_rle.ios(&m.det.mask_rle) >= IOS_NEST
                    && (na as f64) < AREA_RATIO_NEST * m.area() as f64
            })
            .collect();
        if containers.is_empty() {
            continue;
        }
        // il più piccolo che contiene, il primo a parità come `min` di Python
        let mut parent = containers[0];
        for &k in &containers[1..] {
            if nodes[k].area() < nodes[parent].area() {
                parent = k;
            }
        }
        let skin = nodes[parent].det.mask_rle.coverage(&n.det.mask_rle) >= PART_COVERAGE;
        if !(materials.contains(&n.labels[0]) || skin) {
            continue;
        }
        dead[i] = true;
        let moved = nodes[i].provenance.clone();
        nodes[parent].provenance.extend(moved);
    }
    let absorbed = dead.iter().filter(|&&d| d).count();
    if absorbed > 0 {
        eprintln!("parts absorbed: {absorbed} ({} → {} instances)", nodes.len(), nodes.len() - absorbed);
    }
    nodes.into_iter().zip(dead).filter(|(_, d)| !d).map(|(n, _)| n).collect()
}

/// Contenimento fra concetti diversi: il genitore è il più piccolo che contiene.
fn assign_parents(instances: &mut [Instance]) {
    let areas: Vec<u64> = instances.iter().map(|i| i.mask_rle.area()).collect();
    let order = order_by(instances.len(), |i| areas[i]);
    for (pos, &c) in order.iter().enumerate() {
        for &p in &order[pos + 1..] {
            if areas[c] as f64 >= AREA_RATIO_NEST * areas[p] as f64 {
                continue;
            }
            if g::box_ios(instances[c].bbox, instances[p].bbox) < BOX_PREFILTER {
                continue;
            }
            if instances[c].mask_rle.ios(&instances[p].mask_rle) >= IOS_NEST {
                instances[c].parent_id = Some(instances[p].id);
                break;
            }
        }
    }
}

pub fn reconcile(
    dets: Vec<Detection>,
    roi: &[Detection],
    img: &RgbImage,
    materials: &HashSet<String>,
    connectors: &HashSet<String>,
) -> Vec<Instance> {
    let size = (i64::from(img.width()), i64::from(img.height()));
    let n_dets = dets.len();
    let owned: Vec<Detection> = dets.into_iter().filter(|d| d.source == "full" || d.authoritative).collect();
    eprintln!("ownership: {}/{n_dets} authoritative detections", owned.len());

    let roi_rle = roi_mask(roi, size);
    let n_owned = owned.len();
    let inside: Vec<Detection> =
        owned.into_iter().filter(|d| d.mask_rle.coverage(&roi_rle) >= ROI_COVERAGE).collect();
    eprintln!("ROI: {}/{n_owned} detections on the table", inside.len());

    let n_inside = inside.len();
    let mut labels: Vec<String> = Vec::new();
    let mut groups: HashMap<String, Vec<Detection>> = HashMap::new();
    for d in inside {
        if !groups.contains_key(&d.display_label) {
            labels.push(d.display_label.clone());
        }
        groups.entry(d.display_label.clone()).or_default().push(d);
    }

    let tiles: HashMap<usize, Tile> = g::tiles(size).into_iter().map(|t| (t.index, t)).collect();
    let mut nodes: Vec<Node> = Vec::new();
    for label in &labels {
        let ds = groups.remove(label).expect("etichetta registrata");
        let (tile_dets, fulls): (Vec<Detection>, Vec<Detection>) = ds.iter().cloned().partition(|d| d.source == "tile");
        let grouped = stitch(group_tiles(tile_dets), &tiles, size);
        nodes.extend(join_bridges(attach_fulls(grouped, fulls), &ds));
    }
    eprintln!("dedup per concept: {n_inside} → {} instances", nodes.len());
    let nodes = join_thin(nodes, img);

    let nodes = merge_ambiguous(nodes);
    eprintln!("ambiguous merges: {} instances", nodes.len());
    // dopo il merge: la spina vista anche come `black object` è già un nodo solo
    let nodes = attach_connectors(nodes, img, connectors);
    let nodes = drop_covered_fragments(nodes);
    let nodes = absorb_parts(nodes, materials);

    let order = order_by(nodes.len(), |i| (nodes[i].labels[0].clone(), nodes[i].det.bbox));
    let mut slots: Vec<Option<Node>> = nodes.into_iter().map(Some).collect();
    let mut instances: Vec<Instance> = order
        .into_iter()
        .enumerate()
        .map(|(k, i)| {
            let n = slots[i].take().expect("ogni nodo una volta");
            let mut flags = Vec::new();
            if n.det.touches_inner_edge {
                flags.push("fragment".to_string());
            }
            if n.stitched {
                flags.push("stitched".to_string());
            }
            if n.joined {
                flags.push("joined".to_string());
            }
            if n.provenance.iter().all(|p| p.source == "full") {
                flags.push("full_only".to_string());
            }
            Instance {
                id: k + 1,
                bbox: n.det.bbox,
                mask_rle: n.det.mask_rle,
                display_label: Some(n.labels[0].clone()),
                score: n.provenance.iter().map(|p| p.score).fold(f64::NEG_INFINITY, f64::max),
                candidate_labels: n.labels[1..].to_vec(),
                parent_id: None,
                flags,
                provenance: n.provenance,
            }
        })
        .collect();
    assign_parents(&mut instances);
    eprintln!("nesting: {} instances with a parent", instances.iter().filter(|i| i.parent_id.is_some()).count());
    instances
}

#[cfg(test)]
mod tests {
    use super::*;

    const W: u32 = 40;

    /// Un tratto diagonale da `(x0, x0)` a `(x1 - 1, x1 - 1)`, spesso un pixel: box quasi vuoto.
    fn diag(label: &str, x0: usize, x1: usize) -> Node {
        let mut m = vec![false; (W * W) as usize];
        (x0..x1).for_each(|i| m[i * W as usize + i] = true);
        let (a, b) = (x0 as i64, x1 as i64);
        let det = Detection {
            prompt: label.into(),
            display_label: label.into(),
            bbox: [a, a, b, b],
            mask_rle: Rle::encode(&m, W, W),
            score: 0.9,
            source: "tile".into(),
            tile_index: Some(0),
            authoritative: true,
            touches_inner_edge: false,
        };
        Node {
            labels: vec![label.into()],
            provenance: vec![prov(&det)],
            stitched: false,
            joined: false,
            parti: Some(det.mask_rle.clone()),
            tiles: BTreeSet::from([Some(0)]),
            det,
        }
    }

    fn black() -> RgbImage {
        RgbImage::from_pixel(W, W, image::Rgb([30, 30, 30]))
    }

    #[test]
    fn pezzi_sottili_che_si_toccano_diventano_uno() {
        let out = join_thin(vec![diag("cable", 0, 12), diag("cable", 13, 30)], &black());
        assert_eq!(out.len(), 1);
        assert!(out[0].joined);
        assert_eq!(out[0].det.bbox, [0, 0, 30, 30]);
        assert_eq!(out[0].area(), 29);
        assert_eq!(out[0].provenance.len(), 2);
    }

    #[test]
    fn restano_separati_se_lontani_di_colore_diverso_o_di_concetto_diverso() {
        let lontani = join_thin(vec![diag("cable", 0, 12), diag("cable", 16, 30)], &black());
        assert_eq!(lontani.len(), 2);

        let mut img = black();
        (16..30).for_each(|i| img.put_pixel(i, i, image::Rgb([200, 200, 200])));
        let colori = join_thin(vec![diag("cable", 0, 15), diag("cable", 16, 30)], &img);
        assert_eq!(colori.len(), 2);

        let concetti = join_thin(vec![diag("cable", 0, 15), diag("rope", 16, 30)], &black());
        assert_eq!(concetti.len(), 2);
    }

    #[test]
    fn un_box_pieno_non_e_sottile() {
        let mut n = diag("cable", 0, 2); // 2 pixel su un box 2×2: copertura 0.5
        assert!(!is_thin(&n));
        n.det.bbox = [0, 0, 20, 20];
        assert!(is_thin(&n));
    }

    /// Un rettangolo pieno `[x0, x1) × [y0, y1)`.
    fn rect(label: &str, [x0, y0, x1, y1]: [usize; 4]) -> Node {
        let mut n = diag(label, 0, 1);
        let mut m = vec![false; (W * W) as usize];
        (y0..y1).for_each(|y| (x0..x1).for_each(|x| m[y * W as usize + x] = true));
        n.det.mask_rle = Rle::encode(&m, W, W);
        n.det.bbox = [x0 as i64, y0 as i64, x1 as i64, y1 as i64];
        n
    }

    /// Un quadrato pieno `[x0, x1)²`: un connettore compatto.
    fn blob(label: &str, x0: usize, x1: usize) -> Node {
        rect(label, [x0, x0, x1, x1])
    }

    #[test]
    fn la_spina_che_tocca_il_cavo_si_fonde() {
        let plug = HashSet::from(["plug".to_string()]);
        let out = attach_connectors(vec![diag("cable", 0, 30), blob("plug", 31, 34)], &black(), &plug);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].labels[0], "cable");
        assert_eq!(out[0].det.bbox, [0, 0, 34, 34]);
        assert_eq!(out[0].area(), 30 + 9);
        assert!(out[0].joined);
    }

    #[test]
    fn la_spina_resta_se_lontana_di_colore_diverso_o_piu_grande_del_cavo() {
        let plug = HashSet::from(["plug".to_string()]);
        let lontana = attach_connectors(vec![diag("cable", 0, 30), blob("plug", 34, 37)], &black(), &plug);
        assert_eq!(lontana.len(), 2);

        let mut img = black();
        (31..34).for_each(|y| (31..34).for_each(|x| img.put_pixel(x, y, image::Rgb([240, 240, 240]))));
        let bianca = attach_connectors(vec![diag("cable", 0, 30), blob("plug", 31, 34)], &img, &plug);
        assert_eq!(bianca.len(), 2);

        let grande = attach_connectors(vec![diag("cable", 0, 10), blob("plug", 11, 20)], &black(), &plug);
        assert_eq!(grande.len(), 2);
    }

    fn view(n: Node, source: &str, tile: Option<usize>) -> Detection {
        let mut d = n.det;
        d.source = source.into();
        d.tile_index = tile;
        d
    }

    #[test]
    fn il_ponte_visto_da_due_viste_unisce_i_pezzi() {
        let pezzi = || vec![rect("document", [0, 0, 10, 20]), rect("document", [10, 0, 20, 20])];
        let foglio = || rect("document", [0, 0, 20, 20]);
        let out = join_bridges(pezzi(), &[view(foglio(), "full", None), view(foglio(), "tile", Some(3))]);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].area(), 400);
        assert_eq!(out[0].det.bbox, [0, 0, 20, 20]);
        assert!(out[0].joined);

        // due detection della stessa tile sono una vista sola: il ponte resta scartato
        let una = join_bridges(pezzi(), &[view(foglio(), "tile", Some(3)), view(foglio(), "tile", Some(3))]);
        assert_eq!(una.len(), 2);
    }

    fn fragment(label: &str, x0: usize, x1: usize) -> Node {
        let mut n = blob(label, x0, x1);
        n.det.touches_inner_edge = true;
        n
    }

    #[test]
    fn il_frammento_gia_coperto_si_toglie_e_cede_la_provenance() {
        let out = drop_covered_fragments(vec![blob("cable", 0, 20), fragment("black object", 2, 8)]);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].labels[0], "cable");
        assert_eq!(out[0].provenance.len(), 2);

        // coperto da due istanze insieme: il ponte fra due documenti
        let mut busta = rect("envelope", [5, 5, 15, 15]);
        busta.det.touches_inner_edge = true;
        let ponte = drop_covered_fragments(vec![rect("document", [0, 0, 10, 20]), rect("document", [10, 0, 20, 20]), busta]);
        assert_eq!(ponte.len(), 2);
    }

    #[test]
    fn restano_il_frammento_scoperto_l_oggetto_intero_e_chi_ha_la_full() {
        let scoperto = drop_covered_fragments(vec![blob("cable", 0, 10), fragment("document", 5, 25)]);
        assert_eq!(scoperto.len(), 2);

        let intero = drop_covered_fragments(vec![blob("box", 0, 20), blob("clip", 2, 8)]);
        assert_eq!(intero.len(), 2);

        let mut full = fragment("black object", 2, 8);
        full.provenance[0].source = "full".into();
        assert_eq!(drop_covered_fragments(vec![blob("cable", 0, 20), full]).len(), 2);
    }
}
