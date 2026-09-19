/** Disegno. Legge `state`, non lo modifica mai.
 *
 * La scena è un solo `transform` CSS su `#scene`: foto, maschere e SVG stanno dentro e
 * si muovono insieme. Niente canvas — a 4096×3072 il backing store sarebbe ~192 MB per
 * strato e il lavoro HiDPI andrebbe rifatto a mano.
 */

import { S, byId, colour, area, subtree } from "./state.js";
import { P, vertices } from "./poly.js";
import { suggest } from "./nlp.js";

export const el = (id) => document.getElementById(id);
const stage = el("stage"), scene = el("scene"), svg = el("svg"), masks = el("masks");
const gmain = document.createElementNS("http://www.w3.org/2000/svg", "g");
const gdraft = document.createElementNS("http://www.w3.org/2000/svg", "g");
svg.append(gmain, gdraft);

export const view = { k: 1, tx: 0, ty: 0 };

export let hover = null;
export const setHover = (id) => { hover = id; };

/** Un'istanza si disegna se è accesa, oppure se è quella selezionata o quella sotto il
 *  puntatore: su quelle stai lavorando, tenerle spente sarebbe assurdo. */
const visible = (i) => S.pinned.has(i.id) || i.id === S.sel || i.id === hover;

const esc = (s) => s.replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]));

// --- trasformazione ---

export function applyView() {
  scene.style.transform = `translate(${view.tx}px, ${view.ty}px) scale(${view.k})`;
  svg.style.fontSize = `${12 / view.k}px`;   // le etichette restano leggibili a ogni zoom
  el("zoom").textContent = `${Math.round(view.k * 100)}%`;
}

export function fit() {
  const r = stage.getBoundingClientRect();
  view.k = Math.min(r.width / S.width, r.height / S.height) * 0.98;
  view.tx = (r.width - S.width * view.k) / 2;
  view.ty = (r.height - S.height * view.k) / 2;
  applyView();
}

export function zoomAt(clientX, clientY, factor) {
  const r = stage.getBoundingClientRect();
  const [px, py] = [clientX - r.left, clientY - r.top];
  const k = Math.min(40, Math.max(0.02, view.k * factor));
  view.tx = px - (px - view.tx) * (k / view.k);
  view.ty = py - (py - view.ty) * (k / view.k);
  view.k = k;
  applyView();
}

/** Coordinate del puntatore in pixel dell'immagine. */
export function toImage(ev) {
  const r = scene.getBoundingClientRect();
  return [(ev.clientX - r.left) / view.k, (ev.clientY - r.top) / view.k];
}

// --- scena ---

export function renderScene() {
  const parts = [];
  for (const i of S.instances) {
    if (!visible(i)) continue;
    const c = colour(i.label), sel = i.id === S.sel;
    const [x0, y0, x1, y1] = i.box;
    if (i.polygon) {
      // geometria non ancora sul server: si mostra il poligono, non la maschera vecchia
      parts.push(`<polygon class="draft" points="${pointsAttr(i.polygon)}"/>`);
    }
    parts.push(
      `<rect class="box${sel ? " sel" : i.id === hover ? " hot" : ""}" data-id="${i.id}" x="${x0}" y="${y0}" ` +
      `width="${x1 - x0}" height="${y1 - y0}" stroke="${c}"/>`
    );
    const inside = y0 < 14 / view.k;
    parts.push(
      `<text class="tag" x="${x0 + 2}" y="${inside ? y0 + 14 / view.k : y0 - 2 / view.k}">` +
      `${esc(i.label)}${i.parent !== null ? " ⊂" : ""}</text>`
    );
  }
  gmain.innerHTML = parts.join("");
  renderDraft();
  renderMasks();
}

const pointsAttr = (pts) => {
  const out = [];
  for (let k = 0; k < pts.length; k += 2) out.push(`${pts[k]},${pts[k + 1]}`);
  return out.join(" ");
};

/** Solo il tratto in corso: si ridisegna a ogni mossa del mouse, i box no. */
export function renderDraft() {
  if (!P.on || !P.pts.length) { gdraft.innerHTML = ""; return; }
  const v = vertices();
  const line = P.cursor ? [...v, P.cursor] : v;
  const r = 4 / view.k;
  gdraft.innerHTML =
    `<polyline class="draft" fill="none" points="${line.map((p) => p.join(",")).join(" ")}"/>` +
    v.map((p, k) => `<circle class="vtx${k === 0 ? " first" : ""}" cx="${p[0]}" cy="${p[1]}" r="${r}"/>`).join("");
}

/** Le maschere si scaricano su richiesta e gli elementi si riusano per id: passando il
 *  mouse su una scena tutta accesa si ricostruirebbero 76 `div` a ogni movimento, e
 *  ogni ricostruzione ricarica il PNG (il server risponde `no-store`). */
const maskEls = new Map();

export function resetMasks() {
  maskEls.clear();
  masks.innerHTML = "";
}

function renderMasks() {
  const want = new Map(
    S.instances.filter((i) => !i.polygon && visible(i)).map((i) => [i.id, i])
  );
  for (const [id, d] of maskEls)
    if (!want.has(id)) { d.remove(); maskEls.delete(id); }
  for (const [id, i] of want) {
    let d = maskEls.get(id);
    if (!d) {
      const [x0, y0, x1, y1] = i.box;
      d = document.createElement("div");
      d.style.cssText =
        `left:${x0}px;top:${y0}px;width:${x1 - x0}px;height:${y1 - y0}px;` +
        `-webkit-mask:url(/mask/${S.stem}/${id}.png) center/100% 100% no-repeat;` +
        `mask:url(/mask/${S.stem}/${id}.png) center/100% 100% no-repeat`;
      masks.append(d);
      maskEls.set(id, d);
    }
    d.style.background = colour(i.label);
    d.style.opacity = id === S.sel || id === hover ? 0.6 : 0.28;
  }
}

// --- barra laterale ---

export function renderList() {
  const q = el("filter").value.trim().toLowerCase();
  const list = el("list");
  list.innerHTML = "";
  for (const i of S.instances) {
    if (q && !i.label.toLowerCase().includes(q)) continue;
    const li = document.createElement("li");
    li.dataset.id = i.id;
    li.setAttribute("aria-selected", String(i.id === S.sel));
    const oov = !S.vocabulary.includes(i.label);
    li.innerHTML =
      `<input type="checkbox" class="pin"${S.pinned.has(i.id) ? " checked" : ""} title="accendi">` +
      `<span class="swatch" style="background:${colour(i.label)}"></span>` +
      `<span class="id">${i.id < 0 ? "nuovo" : i.id}</span>` +
      `<span class="${i.parent !== null ? "child " : ""}${oov ? "oov" : ""}">${esc(i.label)}</span>`;
    list.append(li);
  }
  const sel = list.querySelector('[aria-selected="true"]');
  if (sel) sel.scrollIntoView({ block: "nearest" });

  // l'interruttore non ha uno stato proprio: dice se sono accese tutte.
  el("all").checked = S.instances.length > 0 && S.pinned.size === S.instances.length;

  const nested = S.instances.filter((i) => i.parent !== null).length;
  el("progress").textContent =
    `${S.instances.length} istanze · ${nested} annidate · ` +
    (S.dirty ? "non salvato" : S.saved ? "salvato" : "mai salvato");
  document.body.classList.toggle("dirty", S.dirty);
}

export function renderEditor() {
  const i = byId(S.sel);
  el("editor").hidden = !i;
  el("oov").hidden = true;
  if (!i) return;

  el("label").value = i.label;
  const fuori = !S.vocabulary.includes(i.label);
  el("label").classList.toggle("oov", fuori);
  if (fuori) renderOov(i.label);
  else el("oov").hidden = true;

  const vietati = subtree(i.id);
  const p = el("parent");
  p.innerHTML = '<option value="">— nessuno</option>';
  for (const o of S.instances) {
    if (vietati.has(o.id)) continue;
    const opt = document.createElement("option");
    opt.value = String(o.id);
    opt.textContent = `${o.id < 0 ? "nuovo" : o.id} · ${o.label}`;
    // un'istanza non ancora salvata non ha un id che il server conosca: non può
    // fare da contenitore finché non lo prende.
    if (o.id < 0) { opt.disabled = true; opt.textContent += " (da salvare)"; }
    p.append(opt);
  }
  p.value = i.parent === null ? "" : String(i.parent);

  const fs = el("flags");
  fs.innerHTML = "";
  for (const f of S.flags) {
    const lab = document.createElement("label");
    lab.innerHTML = `<input type="checkbox" value="${f}"${i.flags.includes(f) ? " checked" : ""}>${f}`;
    fs.append(lab);
  }
}

/** Il pannello della label fuori vocabolario: cosa *si potrebbe* intendere, e come
 *  chiudere il cerchio. I suggerimenti non si applicano da soli — nessuna somiglianza
 *  di stringhe sa se `sacchetto` e `contenitore` sono la stessa cosa. Deciderlo è il
 *  lavoro dell'annotatore, e il bottone lo rende definitivo scrivendolo nel file. */
function renderOov(label) {
  el("oov").hidden = false;
  const usi = S.aliases[label.toLowerCase().trim()] ?? [];
  const omografo = usi.length > 1;

  // due casi diversi, e vale la pena distinguerli: una forma sconosciuta ha bisogno
  // di suggerimenti, una forma *ambigua* no — i candidati sono già scritti nel
  // vocabolario, manca solo la tua scelta.
  el("oov").querySelector(".msg").textContent = omografo
    ? `«${label}» è di ${usi.length} voci: scegli quale`
    : "label fuori vocabolario: entrerà comunque nel ground truth";

  const voci = omografo
    ? usi.map((v) => ({ label: v, via: label, score: 1 }))
    : suggest(label, S.aliases);
  el("chips").innerHTML = voci
    .map((s) => `<button class="chip" data-label="${esc(s.label)}" title="${omografo ? "usa questa forma" : `somiglianza ${s.score.toFixed(2)} con «${esc(s.via)}»`}">${esc(s.label)}</button>`)
    .join("");

  // una forma già nel vocabolario non si può aggiungere: il server la rifiuterebbe.
  el("addrow").hidden = usi.length > 0;
  el("addas").innerHTML =
    '<option value="">— come voce nuova —</option>' +
    S.vocabulary.map((v) => `<option value="${esc(v)}">alias di ${esc(v)}</option>`).join("");
}

export function renderVocab() {
  el("vocab").innerHTML = S.vocabulary.map((v) => `<option value="${esc(v)}">`).join("");
  const sel = el("photo");
  sel.innerHTML = S.photos
    .map((p) => `<option value="${esc(p.stem)}"${p.stem === S.stem ? " selected" : ""}>${esc(p.stem)}${p.saved ? " ✓" : ""}</option>`)
    .join("");
}

export function renderAll() { renderScene(); renderList(); renderEditor(); }

// --- messaggi ---

let toastTimer;
export function toast(msg, { bad = false, actions = [] } = {}) {
  const t = el("toast");
  clearTimeout(toastTimer);
  t.hidden = false;
  t.classList.toggle("bad", bad);
  t.textContent = msg;
  for (const [text, fn] of actions) {
    const b = document.createElement("button");
    b.textContent = text;
    b.onclick = () => { t.hidden = true; fn(); };
    t.append(" ", b);
  }
  if (!actions.length) toastTimer = setTimeout(() => (t.hidden = true), 4000);
}

export const hitsAt = (x, y) =>
  S.instances
    .filter((i) => x >= i.box[0] && x < i.box[2] && y >= i.box[1] && y < i.box[3])
    .sort((a, b) => area(a.box) - area(b.box));   // la più piccola per prima: le grandi si prendono da sole
