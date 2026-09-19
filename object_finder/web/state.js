/** Il documento in corso di modifica, più annulla.
 *
 * Nessun DOM qui dentro: `view.js` legge, `app.js` scrive. Le maschere non ci sono
 * mai — restano RLE sul server e arrivano come PNG.
 */

const UNDO_DEPTH = 200;

export const S = {
  stem: "", image: "", width: 0, height: 0,
  digest: "", saved: false,
  instances: [], vocabulary: [], flags: [], photos: [],
  /** forma osservata (minuscola) → **lista** dei concetti che la usano. Uno solo:
   *  equivalenza dichiarata a mano nel vocabolario, si applica da sola. Due o più:
   *  omografo, e allora si chiede — nessuna sostituzione al buio. */
  aliases: {},
  sel: null, dirty: false, undo: [], nextTemp: -1,
  /** Istanze «accese»: box, etichetta e maschera si disegnano solo per queste, più
   *  quella selezionata e quella sotto il puntatore. L'interruttore «tutte» non è uno
   *  stato a parte — è questo insieme pieno o vuoto, così non ci sono due verità da
   *  tenere allineate. */
  pinned: new Set(),
};

/** `keep` = id da lasciare accesi. `null` accende tutto (apertura, o interruttore su «tutte»). */
export function load(d, keep = null) {
  Object.assign(S, {
    stem: d.stem, image: d.image, width: d.width, height: d.height,
    digest: d.digest ?? S.digest, saved: d.saved,
    instances: d.instances.map((i) => ({ ...i, flags: [...i.flags] })),
    vocabulary: d.vocabulary ?? S.vocabulary,
    aliases: d.aliases ?? S.aliases,
    flags: d.flags ?? S.flags,
    photos: d.photos ?? S.photos,
    sel: null, dirty: false, undo: [], nextTemp: -1,
    pinned: new Set(keep ?? d.instances.map((i) => i.id)),
  });
}

/** Da chiamare **prima** di ogni modifica. */
export function snapshot() {
  S.undo.push(JSON.stringify(S.instances));
  if (S.undo.length > UNDO_DEPTH) S.undo.shift();
  S.dirty = true;
}

export function undo() {
  const s = S.undo.pop();
  if (s === undefined) return false;
  S.instances = JSON.parse(s);
  if (!S.instances.some((i) => i.id === S.sel)) S.sel = null;
  return true;
}

export const byId = (id) => S.instances.find((i) => i.id === id) ?? null;
export const childrenOf = (id) => S.instances.filter((i) => i.parent === id);
export const area = (b) => (b[2] - b[0]) * (b[3] - b[1]);

/** Discendenti di `id`, sé stesso incluso: sono i genitori vietati, altrimenti si
 *  chiude un ciclo e il server rifiuta il salvataggio con un 400. */
export function subtree(id) {
  const out = new Set([id]);
  for (let grew = true; grew; ) {
    grew = false;
    for (const i of S.instances)
      if (i.parent !== null && out.has(i.parent) && !out.has(i.id)) { out.add(i.id); grew = true; }
  }
  return out;
}

export function addPolygon(pts, label) {
  const xs = pts.filter((_, k) => k % 2 === 0), ys = pts.filter((_, k) => k % 2 === 1);
  const inst = {
    id: S.nextTemp--,
    label,
    box: [Math.floor(Math.min(...xs)), Math.floor(Math.min(...ys)),
          Math.ceil(Math.max(...xs)), Math.ceil(Math.max(...ys))],
    parent: null,
    flags: [],
    polygon: pts,
  };
  S.instances.push(inst);
  S.pinned.add(inst.id);   // quello che hai appena disegnato lo vuoi vedere
  return inst;
}

/** Istanze → corpo del POST. Le esistenti immutate viaggiano col solo `id`: la
 *  geometria la riprende il server dal disco, così l'RLE non passa mai di qui. */
export const payload = () =>
  S.instances.map((i) => {
    const base = { label: i.label, parent: i.parent, flags: i.flags };
    if (i.polygon) return i.id >= 0 ? { id: i.id, polygon: i.polygon, ...base } : { polygon: i.polygon, ...base };
    return { id: i.id, ...base };
  });

/** Colore stabile per label. Non deve combaciare con l'overlay della pipeline:
 *  serve solo a distinguere a occhio due istanze vicine. */
export function colour(label) {
  let h = 2166136261;
  for (const c of label) { h ^= c.charCodeAt(0); h = Math.imul(h, 16777619); }
  return `hsl(${(h >>> 0) % 360} 85% 62%)`;
}
