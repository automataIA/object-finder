/** Collegamenti: eventi → stato → disegno.
 *
 * Qui non c'è geometria e non ci sono richieste HTTP: solo la traduzione dei gesti in
 * modifiche a `state`, e la chiamata al ridisegno.
 */

import { getState, postSave, postVocabulary } from "./api.js";
import * as St from "./state.js";
import { S } from "./state.js";
import * as Poly from "./poly.js";
import { P } from "./poly.js";
import * as V from "./view.js";
import { el, view, toast } from "./view.js";

let lastLabel = "";
let stack = [], stackIdx = 0;

// --- caricamento ---

async function open(stem) {
  const { status, data } = await getState(stem);
  if (status !== 200) return toast(data.error, { bad: true });
  St.load(data);
  V.resetMasks();
  V.setHover(null);
  const img = el("photo-img");
  img.src = `/image/${S.stem}`;
  el("scene").style.width = `${S.width}px`;
  el("scene").style.height = `${S.height}px`;
  img.width = S.width;
  img.height = S.height;
  V.renderVocab();
  V.fit();
  V.renderAll();
}

// --- modifiche ---

function select(id) {
  S.sel = id;
  V.renderAll();
}

/** L'interruttore «tutte» accende o spegne l'insieme: non c'è una seconda modalità. */
function setAll(on) {
  S.pinned = on ? new Set(S.instances.map((i) => i.id)) : new Set();
  V.renderAll();
}

const clamp = (v, hi) => Math.min(hi, Math.max(0, v));

function remove(id) {
  const i = St.byId(id);
  if (!i) return;
  const kids = St.childrenOf(id);
  St.snapshot();
  // il server rifiuta un genitore inesistente con un 400: i figli vanno liberati qui.
  for (const k of kids) k.parent = null;
  S.instances = S.instances.filter((x) => x.id !== id);
  S.pinned.delete(id);
  if (kids.length) toast(`${kids.length} istanze ora senza contenitore`);
  select(null);
}

function closePolygon() {
  const r = Poly.close();
  if (r.error) return toast(r.error, { bad: true });
  const target = P.target;
  St.snapshot();
  if (target === null) {
    const i = St.addPolygon(r.pts, lastLabel || S.vocabulary[0] || "oggetto");
    Poly.cancel();
    select(i.id);
    el("label").focus();
    el("label").select();
  } else {
    const i = St.byId(target);
    const xs = r.pts.filter((_, k) => k % 2 === 0), ys = r.pts.filter((_, k) => k % 2 === 1);
    i.polygon = r.pts;
    i.box = [Math.floor(Math.min(...xs)), Math.floor(Math.min(...ys)),
             Math.ceil(Math.max(...xs)), Math.ceil(Math.max(...ys))];
    Poly.cancel();
    select(target);
  }
  document.body.classList.remove("drawing");
  el("poly").setAttribute("aria-pressed", "false");
}

function startPolygon(target = null) {
  Poly.start(target);
  document.body.classList.add("drawing");
  el("poly").setAttribute("aria-pressed", String(target === null));
  V.renderScene();
}

function stopPolygon() {
  Poly.cancel();
  document.body.classList.remove("drawing");
  el("poly").setAttribute("aria-pressed", "false");
  V.renderScene();
}

// --- salvataggio ---

async function save(force = false) {
  const { status, data } = await postSave({
    stem: S.stem, digest: S.digest, instances: St.payload(),
  });
  if (status === 200) {
    // `_merge` conserva l'ordine di invio: la k-esima istanza che torna è la k-esima
    // mandata. È l'unico modo di riportare gli accesi sui nuovi id assegnati dal server.
    const tutte = S.pinned.size === S.instances.length;
    const keep = tutte
      ? null
      : S.instances.flatMap((i, k) => (S.pinned.has(i.id) ? [data.instances[k].id] : []));
    St.load({ ...data, vocabulary: S.vocabulary, flags: S.flags, photos: S.photos }, keep);
    V.resetMasks();
    const p = S.photos.find((x) => x.stem === S.stem);
    if (p) p.saved = true;
    V.renderVocab();
    V.renderAll();
    return toast(`salvate ${data.instances.length} istanze`);
  }
  if (status === 409) {
    // la bozza resta: decide chi sta guardando la pagina, non il server.
    return toast(data.error, {
      bad: true,
      actions: [
        ["sovrascrivi", () => { S.digest = data.digest; save(true); }],
        ["ricarica e perdi le modifiche", () => open(S.stem)],
      ],
    });
  }
  toast(data.error ?? `errore ${status}`, { bad: true });
}

// --- puntatore ---

let drag = null;

el("stage").addEventListener("pointerdown", (ev) => {
  el("stage").setPointerCapture(ev.pointerId);
  drag = { x: ev.clientX, y: ev.clientY, tx: view.tx, ty: view.ty, moved: false, pan: ev.button === 1 };
});

el("stage").addEventListener("pointermove", (ev) => {
  if (drag) {
    if (Math.abs(ev.clientX - drag.x) + Math.abs(ev.clientY - drag.y) > 4) drag.moved = true;
    if (drag.moved && (drag.pan || !P.on)) {
      view.tx = drag.tx + (ev.clientX - drag.x);
      view.ty = drag.ty + (ev.clientY - drag.y);
      V.applyView();
      return;
    }
  }
  if (P.on) { P.cursor = V.toImage(ev); return V.renderDraft(); }
  const hit = V.hitsAt(...V.toImage(ev))[0]?.id ?? null;
  if (hit !== V.hover) { V.setHover(hit); V.renderScene(); }
});

el("stage").addEventListener("pointerleave", () => {
  if (V.hover !== null) { V.setHover(null); V.renderScene(); }
});

el("stage").addEventListener("pointerup", (ev) => {
  const d = drag;
  drag = null;
  if (!d || d.moved) return;
  const [x, y] = V.toImage(ev);
  if (P.on) {
    if (Poly.nearFirst(x, y, 8 / view.k)) return closePolygon();
    // un vertice fuori dall'immagine il server lo rifiuta, e giustamente: `frPyObjects`
    // lo ritaglierebbe in silenzio. Si aggancia al pixel interno più vicino.
    Poly.add(clamp(x, S.width - 1), clamp(y, S.height - 1));
    return V.renderDraft();
  }
  const hits = V.hitsAt(x, y);
  stack = hits.map((i) => i.id);
  stackIdx = 0;
  if (!stack.length) return select(null);
  const id = stack[0];
  if (S.sel === id && S.pinned.has(id)) { S.pinned.delete(id); return select(null); }
  S.pinned.add(id);   // il clic la lascia accesa anche quando la selezione se ne va
  select(id);
});

el("stage").addEventListener("wheel", (ev) => {
  ev.preventDefault();
  V.zoomAt(ev.clientX, ev.clientY, ev.deltaY < 0 ? 1.15 : 1 / 1.15);
  V.renderScene();   // raggio dei vertici e posizione delle etichette dipendono da k
}, { passive: false });

// --- barra laterale ---

el("list").addEventListener("click", (ev) => {
  const li = ev.target.closest("li");
  if (!li) return;
  const id = Number(li.dataset.id);
  if (ev.target.classList.contains("pin")) {
    S.pinned.has(id) ? S.pinned.delete(id) : S.pinned.add(id);
    return V.renderAll();
  }
  select(id);
});

el("list").addEventListener("pointerover", (ev) => {
  const li = ev.target.closest("li");
  const id = li ? Number(li.dataset.id) : null;
  if (id !== V.hover) { V.setHover(id); V.renderScene(); }
});

el("list").addEventListener("pointerleave", () => {
  if (V.hover !== null) { V.setHover(null); V.renderScene(); }
});

el("all").addEventListener("change", (ev) => setAll(ev.target.checked));

el("filter").addEventListener("input", V.renderList);
el("photo").addEventListener("change", (ev) => leave(() => open(ev.target.value)));
el("poly").addEventListener("click", () => (P.on && P.target === null ? stopPolygon() : startPolygon()));
el("redraw").addEventListener("click", () => {
  if (S.sel === null) return toast("seleziona prima un'istanza", { bad: true });
  startPolygon(S.sel);
});
el("save").addEventListener("click", () => save());
el("del").addEventListener("click", () => remove(S.sel));

/** Scrive la label sull'istanza selezionata, risolvendo prima gli **alias dichiarati**.
 *
 * La ricerca è identica a `Vocabulary.match` del server — minuscole e basta, nessuna
 * piegatura di accenti — perché il ground truth deve contenere la stessa stringa che
 * produrrebbe la pipeline. Le metriche confrontano label per stringa esatta: una
 * variante non è un dettaglio estetico, è recall persa in `label_accuracy` e un errore
 * di conteggio in `count_mae`.
 */
function setLabel(raw) {
  const i = St.byId(S.sel);
  const testo = raw.trim();
  if (!i || !testo) return V.renderEditor();
  // due concetti che usano la stessa forma non si risolvono a maggioranza né a caso:
  // resta scritto quel che hai scritto, e il pannello ti fa scegliere.
  const usi = S.aliases[testo.toLowerCase()] ?? [];
  const canonico = usi.length === 1 ? usi[0] : testo;
  St.snapshot();
  i.label = lastLabel = canonico;
  V.renderAll();
  if (canonico !== testo) toast(`«${testo}» → «${canonico}» (alias dichiarato)`);
}

el("label").addEventListener("change", (ev) => setLabel(ev.target.value));

// i suggerimenti si applicano solo qui: con un clic, mai da soli.
el("chips").addEventListener("click", (ev) => {
  const c = ev.target.closest(".chip");
  if (c) setLabel(c.dataset.label);
});

el("addvoc").addEventListener("click", async () => {
  const i = St.byId(S.sel);
  if (!i) return;
  const of = el("addas").value;
  const raw = i.label;   // `setLabel` la sostituisce col canonico: va letta adesso
  const { status, data } = await postVocabulary({ label: raw, of });
  if (status !== 200) return toast(data.error, { bad: true });
  S.vocabulary = data.vocabulary;
  S.aliases = data.aliases;
  V.renderVocab();
  setLabel(data.label);
  toast(of ? `«${raw}» è ora alias di «${data.label}»` : `«${data.label}» è nel vocabolario`);
});

el("parent").addEventListener("change", (ev) => {
  const i = St.byId(S.sel);
  if (!i) return;
  St.snapshot();
  i.parent = ev.target.value === "" ? null : Number(ev.target.value);
  V.renderAll();
});

el("flags").addEventListener("change", (ev) => {
  const i = St.byId(S.sel);
  if (!i) return;
  St.snapshot();
  i.flags = [...el("flags").querySelectorAll("input:checked")].map((c) => c.value);
  V.renderList();
});

// --- tastiera ---

// solo i campi in cui si *scrive* mangiano le scorciatoie: dopo aver cliccato
// l'interruttore o una spunta il fuoco resta lì, e `m` deve continuare a funzionare.
const typing = (t) =>
  t.tagName === "TEXTAREA" ||
  t.tagName === "SELECT" ||
  (t.tagName === "INPUT" && !["checkbox", "radio"].includes(t.type));

addEventListener("keydown", (ev) => {
  if (ev.key === "s" && (ev.ctrlKey || ev.metaKey)) { ev.preventDefault(); return save(); }
  if (typing(ev.target)) {
    if (ev.key === "Escape") ev.target.blur();
    return;
  }
  const k = ev.key;
  if (k === "z" && (ev.ctrlKey || ev.metaKey)) {
    ev.preventDefault();
    return St.undo() ? V.renderAll() : toast("niente da annullare");
  }
  if (k === "p") return P.on ? stopPolygon() : startPolygon();
  if (k === "Enter" && P.on) return closePolygon();
  if (k === "Backspace" && P.on) { Poly.pop(); return V.renderDraft(); }
  if (k === "Escape") return P.on ? stopPolygon() : select(null);
  if (k === "Delete" && S.sel !== null) return remove(S.sel);
  if (k === "m") return setAll(!el("all").checked);
  if (k === "f") return (V.fit(), V.renderScene());
  if (k === "1") { view.k = 1; V.applyView(); return V.renderScene(); }
  if (k === "Tab") { ev.preventDefault(); return cycle(ev.shiftKey ? -1 : 1); }
  if (k === "[" || k === "]") return switchPhoto(k === "]" ? 1 : -1);
});

function cycle(step) {
  const pool = stack.length > 1 ? stack : S.instances.map((i) => i.id);
  if (!pool.length) return;
  stackIdx = (pool.indexOf(S.sel) + step + pool.length) % pool.length;
  select(pool[stackIdx]);
}

function switchPhoto(step) {
  const idx = S.photos.findIndex((p) => p.stem === S.stem);
  const next = S.photos[(idx + step + S.photos.length) % S.photos.length];
  if (next) leave(() => open(next.stem));
}

/** Cambiare foto con modifiche pendenti le perde: si chiede. */
function leave(fn) {
  if (!S.dirty || confirm("Ci sono modifiche non salvate. Cambiare foto e perderle?")) fn();
  else V.renderVocab();
}

addEventListener("beforeunload", (ev) => { if (S.dirty) ev.preventDefault(); });
addEventListener("resize", () => { V.fit(); V.renderScene(); });

open();
