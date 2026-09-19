/** Unico punto di contatto col server. Nessun altro modulo chiama `fetch`. */

const parse = async (r) => ({ status: r.status, data: await r.json() });

export const getState = (stem) =>
  fetch("/api/state" + (stem ? `?stem=${encodeURIComponent(stem)}` : "")).then(parse);

export const postSave = (body) =>
  fetch("/api/save", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  }).then(parse);
export const postVocabulary = (body) => fetch("/api/vocabulary", { method: "POST",
  headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }).then(parse);
