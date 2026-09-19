/** Lo strumento poligono: solo stato e geometria, nessun DOM.
 *
 * I controlli qui sono un doppione *voluto* di `geometry.polygon_to_rle`: servono a
 * dire «si attraversa» mentre disegni, non dopo il salvataggio. L'autorità resta il
 * server — se le due implementazioni divergessero, vince la sua.
 */

export const P = { on: false, pts: [], target: null, cursor: null };

export function start(target = null) {
  Object.assign(P, { on: true, pts: [], target, cursor: null });
}

export function cancel() {
  Object.assign(P, { on: false, pts: [], target: null, cursor: null });
}

export function add(x, y) {
  const n = P.pts.length;
  if (n && Math.round(P.pts[n - 2]) === Math.round(x) && Math.round(P.pts[n - 1]) === Math.round(y)) return;
  P.pts.push(x, y);
}

export const pop = () => P.pts.splice(-2);

export const vertices = () => {
  const out = [];
  for (let k = 0; k < P.pts.length; k += 2) out.push([P.pts[k], P.pts[k + 1]]);
  return out;
};

/** Vero se (x, y) è entro `tol` unità immagine dal primo vertice: chiudere cliccandolo
 *  è il gesto naturale, e non richiede un doppio clic (che con lo zoom sbaglia bersaglio). */
export function nearFirst(x, y, tol) {
  if (P.pts.length < 6) return false;
  return Math.hypot(x - P.pts[0], y - P.pts[1]) <= tol;
}

const side = (p, q, r) => Math.sign((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]));

const crosses = (a, b, c, d) => {
  const same = (u, v) => u[0] === v[0] && u[1] === v[1];
  if (same(a, c) || same(a, d) || same(b, c) || same(b, d)) return false;
  return side(a, b, c) * side(a, b, d) < 0 && side(c, d, a) * side(c, d, b) < 0;
};

export function selfIntersects(pts) {
  const v = [];
  for (let k = 0; k < pts.length; k += 2) v.push([pts[k], pts[k + 1]]);
  const e = v.map((p, k) => [p, v[(k + 1) % v.length]]);
  for (let i = 0; i < e.length; i++)
    for (let j = i + 2; j < e.length; j++)
      if (crosses(e[i][0], e[i][1], e[j][0], e[j][1])) return true;
  return false;
}

/** Chiude il poligono. Ritorna `{ pts }` oppure `{ error }`. */
export function close() {
  const pts = P.pts.slice();
  if (pts.length < 6) return { error: "servono almeno 3 vertici" };
  if (selfIntersects(pts)) return { error: "il poligono si attraversa" };
  return { pts };
}
