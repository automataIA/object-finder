/** Suggerimenti lessicali per una label fuori vocabolario.
 *
 * Trigrammi di caratteri + coefficiente di Dice, con un bonus per il prefisso comune.
 * Niente embedding: qui si ordinano un centinaio di stringhe corte, e un modello
 * aggiungerebbe un download, del nondeterminismo e — sulle coppie che contano davvero
 * (`sacchetto di plastica` / `contenitore di plastica trasparente`) — sbaglierebbe
 * comunque. La somiglianza di superficie è onesta su cosa sa: dice che due parole si
 * *scrivono* simili, non che siano la stessa cosa.
 *
 * Per questo i suggerimenti **non si applicano da soli**: sono pillole da cliccare.
 * Un aggancio automatico alzerebbe `label_accuracy` senza che il modello sia
 * migliorato — lo stesso autoinganno del conteggio.
 */

/** Minuscole, accenti via, tutto ciò che non è lettera o cifra diventa spazio.
 *  Solo per il *punteggio*: la risoluzione degli alias resta byte a byte come
 *  `Vocabulary.match`, che gli accenti non li piega. */
const norm = (s) =>
  s.toLowerCase().normalize("NFD").replace(/[\u0300-\u036f]/g, "")
    .replace(/[^a-z0-9]+/g, " ").trim();

const trigrams = (s) => {
  const p = `  ${s} `;
  const out = new Set();
  for (let k = 0; k + 3 <= p.length; k++) out.add(p.slice(k, k + 3));
  return out;
};

const dice = (a, b) => {
  let inter = 0;
  for (const t of a) if (b.has(t)) inter++;
  return (2 * inter) / (a.size + b.size);
};

/** Le migliori `n` voci del vocabolario per `label`, una sola per canonico.
 *  `aliases` è la mappa forma→concetti servita da `/api/state`. */
export function suggest(label, aliases, n = 3, min = 0.34) {
  const q = norm(label);
  if (!q) return [];
  const qt = trigrams(q);
  const best = new Map();
  for (const [form, canonici] of Object.entries(aliases)) {
    const f = norm(form);
    if (!f || f === q) continue;
    let s = dice(qt, trigrams(f));
    // un prefisso comune vale più di trigrammi sparsi: `molletta` → `molletta per
    // capelli` sta a Dice 0.62, `clip` → `clip metallica` a 0.55.
    if (f.startsWith(q) || q.startsWith(f)) s = Math.min(1, s + 0.15);
    if (s < min) continue;
    for (const canonical of canonici) {
      const cur = best.get(canonical);
      if (!cur || s > cur.score) best.set(canonical, { label: canonical, via: form, score: s });
    }
  }
  return [...best.values()].sort((a, b) => b.score - a.score).slice(0, n);
}
