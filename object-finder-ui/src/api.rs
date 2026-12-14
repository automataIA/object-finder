//! Le richieste a `object-finder-rs/src/ui.rs`.

use crate::inventory::Item;
use gloo_net::http::{Request, Response};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
pub struct Status {
    pub phase: String,
    pub done: u64,
    pub total: u64,
    pub error: Option<String>,
    /// l'errore è avvenuto all'avvio: non si può fare altro
    pub fatal: bool,
    /// l'id della foto aperta, 0 se non ce n'è
    pub run: u64,
    pub checks: Vec<Check>,
}

/// Una voce del controllo del sistema.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Check {
    pub what: String,
    pub level: String,
    pub detail: String,
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Photo {
    pub width: f64,
    pub height: f64,
    pub instances: Vec<Instance>,
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Instance {
    pub id: usize,
    pub label: Option<String>,
    pub parent: Option<usize>,
    pub area: u64,
    /// x0, y0, x1, y1 in pixel della foto
    #[serde(rename = "box")]
    pub bbox: [f64; 4],
    /// il contorno della maschera, path SVG in pixel della foto
    pub path: Arc<str>,
}

/// Un punto per SAM 3, pixel della foto; `on`: sopra l'oggetto, o fuori.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Point {
    pub x: f64,
    pub y: f64,
    pub on: bool,
}

#[derive(Serialize)]
#[serde(untagged)]
pub enum Edit {
    /// con `keep` l'oggetto ha un nome e resta, senza è un'anteprima
    Segment { points: Vec<Point>, keep: bool },
    Merge { merge: Vec<usize> },
}

/// Una foto dello storico.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Entry {
    pub id: u64,
    pub title: String,
    pub group: Option<String>,
    /// quanti oggetti
    pub count: usize,
}

#[derive(Deserialize)]
struct Refusal {
    error: String,
}

async fn read<T: DeserializeOwned>(r: Result<Response, gloo_net::Error>) -> Result<T, String> {
    let r = r.map_err(|_| "The program is not responding: was it closed? Start it again.".to_string())?;
    if r.ok() {
        return r.json().await.map_err(|e| e.to_string());
    }
    Err(r.json::<Refusal>().await.map_or_else(|_| format!("Error {}", r.status()), |e| e.error))
}

pub async fn status() -> Result<Status, String> {
    read(Request::get("/api/status").send().await).await
}

async fn done(r: Result<Response, gloo_net::Error>) -> Result<(), String> {
    read::<serde::de::IgnoredAny>(r).await.map(|_| ())
}

pub async fn photos() -> Result<Vec<Entry>, String> {
    read(Request::get("/api/photos").send().await).await
}

/// Misure della foto e oggetti, con le correzioni se ce ne sono.
pub async fn photo(id: u64) -> Result<(f64, f64, Vec<Item>), String> {
    let found: Photo = read(Request::get(&format!("/api/result?id={id}")).send().await).await?;
    let edits: Option<Vec<Item>> = read(Request::get(&format!("/api/edits?id={id}")).send().await).await?;
    let items = edits.unwrap_or_else(|| found.instances.into_iter().map(Item::from).collect());
    Ok((found.width, found.height, items))
}

/// Fa del programma quello che modifica la foto `id`.
pub async fn open(id: u64) -> Result<(), String> {
    done(Request::post(&format!("/api/open?id={id}")).send().await).await
}

pub async fn save(id: u64, items: &[Item]) -> Result<(), String> {
    let req = Request::put(&format!("/api/edits?id={id}")).json(items).map_err(|e| e.to_string())?;
    done(req.send().await).await
}

pub async fn describe(e: &Entry) -> Result<(), String> {
    #[derive(Serialize)]
    struct Named<'a> {
        title: &'a str,
        group: Option<&'a str>,
    }
    let named = Named { title: &e.title, group: e.group.as_deref() };
    let req = Request::put(&format!("/api/photo?id={}", e.id)).json(&named).map_err(|e| e.to_string())?;
    done(req.send().await).await
}

pub async fn delete(id: u64) -> Result<(), String> {
    done(Request::delete(&format!("/api/photo?id={id}")).send().await).await
}

pub async fn edit(e: &Edit) -> Result<Instance, String> {
    let req = Request::post("/api/edit").json(e).map_err(|e| e.to_string())?;
    read(req.send().await).await
}

pub async fn run(file: web_sys::File, quality: bool) -> Result<(), String> {
    let name = file.name();
    let title = name.rsplit_once('.').map_or(name.as_str(), |(stem, _)| stem);
    let url = format!("/api/run?quality={}&title={}", u8::from(quality), String::from(web_sys::js_sys::encode_uri_component(title)));
    let req = Request::post(&url).body(file).map_err(|e| e.to_string())?;
    done(req.send().await).await
}
