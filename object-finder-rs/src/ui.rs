//! Interfaccia nel browser: un server su 127.0.0.1 con la pagina incorporata nel binario e
//! un thread che scarica i modelli all'avvio, poi esegue una foto alla volta. Il browser
//! interroga `/api/status` ogni secondo; se smette (pagina chiusa) il programma esce.
//! Dopo una foto, `/api/edit` ritaglia l'oggetto indicato da uno o più punti (SAM 3,
//! nome dal VLM) o unisce due maschere. Foto, oggetti e correzioni restano nello storico
//! (`library.rs`): `run` è l'id della foto aperta.

use crate::library::{Library, Masks, Meta};
use crate::points::Clicker;
use crate::rle::Rle;
use crate::types::{Error, Inventory};
use image::RgbImage;
use sam3_vulkan::Click;
use serde::Deserialize;
use serde_json::{Value, json};
use std::io::Read;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::{Mutex, MutexGuard, mpsc};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tiny_http::{Header, Method, Request, Response, Server};

/// La pagina di `object-finder-ui/`: prima di compilare qui serve `trunk build --release` lì.
macro_rules! page {
    ($($url:literal $file:literal $ctype:literal)*) => {
        &[$(($url, $ctype, include_bytes!(concat!("../../object-finder-ui/dist/", $file)))),*]
    };
}
const PAGE: &[(&str, &str, &[u8])] = page! {
    "/" "index.html" "text/html; charset=utf-8"
    "/app.css" "app.css" "text/css; charset=utf-8"
    "/favicon.svg" "favicon.svg" "image/svg+xml"
    "/object-finder-ui.js" "object-finder-ui.js" "text/javascript; charset=utf-8"
    "/object-finder-ui_bg.wasm" "object-finder-ui_bg.wasm" "application/wasm"
    "/fonts/fira-Regular.woff2" "fonts/fira-Regular.woff2" "font/woff2"
    "/fonts/fira-SemiBold.woff2" "fonts/fira-SemiBold.woff2" "font/woff2"
};

/// Foto più grandi di così non sono foto di un tavolo.
const MAX_UPLOAD: u64 = 100 << 20;
/// Senza richieste dal browser per tanto, e senza lavoro in corso, si esce.
const IDLE: Duration = Duration::from_secs(120);
/// Lato lungo della foto mandata al browser, e della miniatura.
const VIEW: u32 = 4096;
const THUMB: u32 = 480;

#[derive(Default)]
struct State {
    /// `starting`, `download`, `ready`, `discovery`, `segmentation`, `reconcile`, `point`,
    /// `opening`, `done`, `error`
    phase: String,
    done: u64,
    total: u64,
    error: Option<String>,
    /// l'errore è avvenuto all'avvio: senza GPU o modelli non si può fare altro
    fatal: bool,
    /// l'id della foto aperta, 0 se non ce n'è
    run: u64,
    /// esito del controllo del sistema all'avvio
    checks: Vec<crate::check::Item>,
}

impl State {
    fn busy(&self) -> bool {
        matches!(self.phase.as_str(), "starting" | "download" | "discovery" | "segmentation" | "reconcile" | "point" | "opening")
    }
}

fn lock(m: &Mutex<State>) -> MutexGuard<'_, State> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Con `OBJECT_FINDER_PORT` la porta è fissa e il browser non si apre: serve a `trunk serve`
/// in `object-finder-ui/`, che gira qui le richieste a `/api/`.
pub fn serve() -> Result<(), Error> {
    let port = std::env::var("OBJECT_FINDER_PORT").ok();
    let server = Server::http(format!("127.0.0.1:{}", port.as_deref().unwrap_or("0"))).map_err(|e| e.to_string())?;
    let addr = server.server_addr().to_ip().ok_or("server address")?;
    let url = format!("http://{addr}/");
    let library: &'static Library = Box::leak(Box::new(Library::open()?));
    let state: &'static Mutex<State> = Box::leak(Box::new(Mutex::new(State { phase: "starting".into(), ..State::default() })));
    let (tx, rx) = mpsc::channel::<Job>();
    std::thread::spawn(move || worker(state, library, &rx));

    println!("Object Finder is on {url} (close the page and the program exits by itself)");
    if port.is_none() {
        let opened = Command::new("xdg-open").arg(&url).stdout(Stdio::null()).stderr(Stdio::null()).spawn();
        if opened.is_err() {
            println!("open {url} in your browser");
        }
    }
    let mut last = Instant::now();
    loop {
        match server.recv_timeout(Duration::from_secs(1))? {
            Some(req) => {
                last = Instant::now();
                if let Err(e) = handle(req, state, library, &tx) {
                    eprintln!("request failed: {e}");
                }
            }
            None if last.elapsed() > IDLE && !lock(state).busy() => {
                println!("no page open for {}s: exiting", IDLE.as_secs());
                return Ok(());
            }
            None => {}
        }
    }
}

/// Il lavoro per il worker. A chi apre o modifica una foto risponde lui, quando ha finito.
enum Job {
    Photo { data: Vec<u8>, quality: bool, title: String },
    /// una foto dello storico
    Open(u64, Request),
    Edit(Edit, Request),
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Edit {
    /// l'oggetto indicato dai punti, pixel della foto; con `keep` ha un nome e resta
    Segment { points: Vec<Point>, keep: bool },
    /// un oggetto solo dalle maschere di questi
    Merge { merge: Vec<usize> },
}

#[derive(Deserialize)]
struct Point {
    x: f32,
    y: f32,
    /// sopra l'oggetto, o fuori
    on: bool,
}

fn body(req: &mut Request, max: u64) -> std::io::Result<Vec<u8>> {
    let mut data = Vec::new();
    req.as_reader().take(max).read_to_end(&mut data)?;
    Ok(data)
}

fn reply(req: Request, code: u16, ctype: &str, body: Vec<u8>) -> std::io::Result<()> {
    let header = Header::from_bytes("Content-Type", ctype).expect("Content-Type ASCII");
    let no_cache = Header::from_bytes("Cache-Control", "no-store").expect("Cache-Control ASCII");
    req.respond(Response::from_data(body).with_status_code(code).with_header(header).with_header(no_cache))
}

fn handle(mut req: Request, state: &Mutex<State>, library: &Library, tx: &mpsc::Sender<Job>) -> std::io::Result<()> {
    const JSON: &str = "application/json";
    let method = req.method().clone();
    let (url, query) = req.url().split_once('?').unwrap_or((req.url(), ""));
    let (url, query) = (url.to_string(), query.to_string());
    let id = param(&query, "id").and_then(|v| v.parse::<u64>().ok()).unwrap_or(0);
    let file = |name: &str, ctype: &'static str| match std::fs::read(library.path(id, name)) {
        Ok(data) => (200, ctype, data),
        Err(_) => (404, JSON, refuse("this photo is not in the history")),
    };
    let done = |r: Result<(), Error>| match r {
        Ok(()) => (200, JSON, b"{}".to_vec()),
        Err(e) => (500, JSON, refuse(&e.to_string())),
    };
    let (code, ctype, data): (u16, &str, Vec<u8>) = match (method, url.as_str()) {
        (Method::Get, "/api/status") => {
            let s = lock(state);
            let v = json!({"phase": s.phase, "done": s.done, "total": s.total, "error": s.error, "fatal": s.fatal, "run": s.run, "checks": s.checks});
            (200, JSON, v.to_string().into())
        }
        (Method::Get, "/api/photos") => match library.list() {
            Ok(l) => (200, JSON, Value::from(l).to_string().into()),
            Err(e) => (500, JSON, refuse(&e.to_string())),
        },
        (Method::Put, "/api/photo") => {
            let named = serde_json::from_slice::<Named>(&body(&mut req, 1 << 16)?).map_err(Error::from);
            done(named.and_then(|n| library.set_meta(id, &Meta { title: n.title, group: n.group, ..library.meta(id)? })))
        }
        (Method::Delete, "/api/photo") => {
            let mut s = lock(state);
            if s.run == id {
                s.run = 0;
            }
            done(library.remove(id))
        }
        (Method::Get, "/api/image") => file("view.jpg", "image/jpeg"),
        (Method::Get, "/api/thumb") => file("thumb.jpg", "image/jpeg"),
        (Method::Get, "/api/result") => file("result.json", JSON),
        (Method::Get, "/api/edits") => match file("edits.json", JSON) {
            (404, ..) => (200, JSON, b"null".to_vec()),
            found => found,
        },
        (Method::Put, "/api/edits") => {
            let data = body(&mut req, MAX_UPLOAD)?;
            done(library.set_edits(id, &data))
        }
        (Method::Post, "/api/open") => {
            let mut s = lock(state);
            if s.busy() || s.fatal {
                (409, JSON, refuse("already working: wait until it finishes"))
            } else {
                s.phase = "opening".into();
                let _ = tx.send(Job::Open(id, req));
                return Ok(());
            }
        }
        (Method::Post, "/api/run") => {
            let data = body(&mut req, MAX_UPLOAD + 1)?;
            let mut s = lock(state);
            if s.busy() || s.fatal {
                (409, JSON, refuse("already working: wait until it finishes"))
            } else if data.len() as u64 > MAX_UPLOAD {
                (413, JSON, refuse("photo too large (100 MB maximum)"))
            } else if extension(&data).is_none() {
                (415, JSON, refuse("a JPEG or PNG photo is required"))
            } else {
                *s = State { phase: "discovery".into(), ..State::default() };
                let quality = param(&query, "quality").as_deref() == Some("1");
                let title = param(&query, "title").filter(|t| !t.is_empty()).unwrap_or_else(|| "Photo".into());
                let _ = tx.send(Job::Photo { data, quality, title });
                (202, JSON, b"{}".to_vec())
            }
        }
        (Method::Post, "/api/edit") => {
            let edit = serde_json::from_slice::<Edit>(&body(&mut req, 1 << 20)?);
            let mut s = lock(state);
            match edit {
                _ if s.busy() || s.fatal => (409, JSON, refuse("already working: wait until it finishes")),
                Ok(edit) => {
                    s.phase = "point".into();
                    let _ = tx.send(Job::Edit(edit, req));
                    return Ok(());
                }
                Err(e) => (400, JSON, refuse(&e.to_string())),
            }
        }
        (Method::Get, path) => match PAGE.iter().find(|(url, ..)| *url == path) {
            Some((_, ctype, file)) => (200, ctype, file.to_vec()),
            None => (404, "text/plain", vec![]),
        },
        _ => (404, "text/plain", vec![]),
    };
    reply(req, code, ctype, data)
}

#[derive(Deserialize)]
struct Named {
    title: String,
    group: Option<String>,
}

/// Il valore di `name` nella query, senza i `%XX`.
fn param(query: &str, name: &str) -> Option<String> {
    let v = query.split('&').find_map(|kv| kv.split_once('=').filter(|(k, _)| *k == name))?.1.as_bytes();
    let (mut out, mut i) = (Vec::with_capacity(v.len()), 0);
    while i < v.len() {
        let hex = (v[i] == b'%').then(|| std::str::from_utf8(v.get(i + 1..i + 3)?).ok()).flatten();
        match hex.and_then(|h| u8::from_str_radix(h, 16).ok()) {
            Some(b) => {
                out.push(b);
                i += 3;
            }
            None => {
                out.push(v[i]);
                i += 1;
            }
        }
    }
    String::from_utf8(out).ok()
}

fn refuse(msg: &str) -> Vec<u8> {
    json!({"error": msg}).to_string().into_bytes()
}

/// Il file dell'utente nello storico: l'estensione dice come si legge.
const ORIGINALS: [&str; 2] = ["original.jpg", "original.png"];

/// JPEG o PNG dai primi byte.
fn extension(data: &[u8]) -> Option<&'static str> {
    if data.starts_with(&[0xFF, 0xD8, 0xFF]) {
        Some("jpg")
    } else if data.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some("png")
    } else {
        None
    }
}

fn worker(state: &Mutex<State>, library: &'static Library, rx: &mpsc::Receiver<Job>) {
    let mut progress = |phase: &str, done: u64, total: u64| {
        let mut s = lock(state);
        s.phase = phase.to_string();
        (s.done, s.total) = (done, total);
    };
    let ready = crate::pick_vlm(false, None, None, None, false).and_then(|vlm| {
        crate::prepare(&vlm, true, &mut |items| lock(state).checks = items.to_vec(), &mut progress)
    });
    if let Err(e) = ready {
        eprintln!("start failed: {e}");
        let mut s = lock(state);
        (s.phase, s.error, s.fatal) = ("error".into(), Some(e.to_string()), true);
        return;
    }
    progress("ready", 0, 0);
    let mut photo: Option<Photo> = None;
    for job in rx {
        match job {
            Job::Photo { data, quality, title } => {
                photo = None; // SAM a punti e llama-server lasciano la VRAM alla pipeline
                let out = crate::pick_vlm(false, None, None, None, quality).and_then(|vlm| {
                    // Qwen: controllo della memoria video e download al primo uso; LFM è già pronto
                    if quality {
                        crate::prepare(&vlm, false, &mut |items| lock(state).checks = items.to_vec(), &mut progress)?;
                    }
                    run(&data, vlm, library, title, &mut progress)
                });
                let mut s = lock(state);
                match out {
                    Ok(p) => {
                        (s.phase, s.run) = ("done".into(), p.id);
                        photo = Some(p);
                    }
                    Err(e) => {
                        eprintln!("photo failed: {e}");
                        (s.phase, s.error) = ("error".into(), Some(e.to_string()));
                    }
                }
            }
            Job::Open(id, req) => {
                photo = None; // SAM a punti tiene le feature della foto di prima
                let out = Photo::open(library, id);
                let mut s = lock(state);
                (s.phase, s.error) = ("ready".into(), None);
                s.run = 0;
                let out = out.map(|p| {
                    (s.phase, s.run) = ("done".into(), p.id);
                    photo = Some(p);
                    json!({})
                });
                drop(s);
                answer(req, out);
            }
            Job::Edit(edit, req) => {
                let out = photo.as_mut().ok_or_else(|| Error::from("open a photo first")).and_then(|p| p.edit(edit));
                // l'errore di una modifica va nella risposta: la foto resta valida
                lock(state).phase = if photo.is_some() { "done" } else { "ready" }.into();
                answer(req, out);
            }
        }
    }
}

fn answer(req: Request, out: Result<Value, Error>) {
    let (code, data) = match out {
        Ok(v) => (200, v.to_string().into_bytes()),
        Err(e) => {
            eprintln!("request refused: {e}");
            (422, refuse(&e.to_string()))
        }
    };
    if let Err(e) = reply(req, code, "application/json", data) {
        eprintln!("request failed: {e}");
    }
}

/// La foto aperta, per le modifiche: SAM a punti e llama-server partono al primo uso e
/// restano carichi fino alla foto seguente. Le maschere non cambiano mai: una
/// modifica ne aggiunge una con un id nuovo, così la pagina può annullarla.
struct Photo {
    library: &'static Library,
    id: u64,
    img: RgbImage,
    masks: Masks,
    clicker: Option<Clicker>,
    llama: Option<crate::discovery::LlamaServer>,
}

impl Photo {
    fn open(library: &'static Library, id: u64) -> Result<Self, Error> {
        let masks = library.masks(id).map_err(|e| format!("this photo cannot be opened: {e}"))?;
        let img = crate::preprocess::load_rgb(&ORIGINALS.map(|f| library.path(id, f)).into_iter().find(|p| p.exists()).ok_or("the photo file is missing")?)?;
        Ok(Self { library, id, img, masks, clicker: None, llama: None })
    }

    /// L'oggetto nuovo, già nel formato della pagina.
    fn edit(&mut self, edit: Edit) -> Result<Value, Error> {
        let (rle, label) = match edit {
            Edit::Segment { points, keep } => {
                let (w, h) = (self.img.width() as f32, self.img.height() as f32);
                if points.iter().any(|p| !(0.0..w).contains(&p.x) || !(0.0..h).contains(&p.y)) {
                    return Err("the points must be inside the photo".into());
                }
                let clicks: Vec<Click> = points.iter().map(|p| Click { x: p.x / w, y: p.y / h, on: p.on }).collect();
                if self.clicker.is_none() {
                    self.clicker = Some(Clicker::new(&self.img)?);
                }
                let found = self.clicker.as_mut().expect("appena caricato").mask(&clicks)?;
                let (rle, b) = found.ok_or("no object found there: try a point well inside it")?;
                if !keep {
                    return Ok(instance(0, None, None, &rle, &mut Vec::new()));
                }
                let label = self.name(b).unwrap_or_else(|e| {
                    eprintln!("naming failed: {e}");
                    None
                });
                let label = match label {
                    Some(n) => crate::vocabulary::Vocabulary::load(None)?.resolve(&n).display_label,
                    None => "object".into(),
                };
                (rle, Some(label))
            }
            Edit::Merge { merge } => {
                let mut masks = merge.iter().map(|id| self.masks.get(id).ok_or("unknown object"));
                let first = masks.next().ok_or("nothing to merge")??.clone();
                (masks.try_fold(first, |a, m| Ok::<_, Error>(a.merge(m?, false)))?, None)
            }
        };
        let id = self.masks.keys().max().map_or(0, |m| m + 1);
        let v = instance(id, label.as_deref(), None, &rle, &mut Vec::new());
        self.masks.insert(id, rle);
        self.library.set_masks(self.id, &self.masks)?;
        Ok(v)
    }

    fn name(&mut self, b: crate::types::BoxI) -> Result<Option<String>, Error> {
        if self.llama.is_none() {
            // sempre LFM: accanto a SAM a punti Qwen non sta nei 12 GB
            let crate::Vlm::Gguf(model, mmproj) = crate::pick_vlm(false, None, None, None, false)? else {
                return Ok(None);
            };
            self.llama = Some(crate::discovery::LlamaServer::start(&model, &mmproj)?);
        }
        let ep = &self.llama.as_ref().expect("appena avviato").endpoint;
        let crop = crate::preprocess::crop(&self.img, crate::points::context(b, self.img.dimensions()));
        crate::discovery::name(ep, &crop)
    }
}

/// Una foto: pipeline completa, poi nello storico. La foto per la pagina è il frame su cui
/// sono calcolate le maschere (senza rotazione EXIF, come la pipeline).
fn run(data: &[u8], vlm: crate::Vlm, library: &'static Library, title: String, progress: &mut dyn FnMut(&str, u64, u64)) -> Result<Photo, Error> {
    let dir: PathBuf = std::env::temp_dir().join("object-finder");
    std::fs::create_dir_all(&dir)?;
    let ext = extension(data).ok_or("unknown format")?;
    let path = dir.join(format!("foto.{ext}"));
    std::fs::write(&path, data)?;
    let found = crate::find(std::slice::from_ref(&path), &dir, None, vlm, None, progress);
    let img = crate::preprocess::load_rgb(&path);
    std::fs::remove_dir_all(&dir)?; // l'unica copia che resta è quella dello storico
    let (inv, img) = (found?.pop().ok_or("no result")?, img?);
    let id = SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis() as u64;
    let meta = Meta { title, group: None, count: inv.instances.len() };
    let json = result(&inv).to_string();
    let masks: Masks = inv.instances.into_iter().map(|i| (i.id, i.mask_rle)).collect();
    let files: [(&str, &[u8]); 4] =
        [(&format!("original.{ext}"), data), ("view.jpg", &jpeg(&img, VIEW)?), ("thumb.jpg", &jpeg(&img, THUMB)?), ("result.json", json.as_bytes())];
    library.add(id, &meta, &masks, &files)?;
    Ok(Photo { library, id, img, masks, clicker: None, llama: None })
}

/// JPEG col lato lungo di `side` pixel al massimo.
fn jpeg(img: &RgbImage, side: u32) -> Result<Vec<u8>, Error> {
    let (w, h) = img.dimensions();
    let small = (w.max(h) > side).then(|| {
        let k = f64::from(side) / f64::from(w.max(h));
        let size = |v: u32| ((f64::from(v) * k).round() as u32).max(1);
        image::imageops::resize(img, size(w), size(h), image::imageops::FilterType::Triangle)
    });
    Ok(turbojpeg::compress_image(small.as_ref().unwrap_or(img), 85, turbojpeg::Subsamp::Sub2x2)?.to_vec())
}

fn result(inv: &Inventory) -> Value {
    let mut buf = Vec::new();
    let instances: Vec<Value> =
        inv.instances.iter().map(|i| instance(i.id, i.display_label.as_deref(), i.parent_id, &i.mask_rle, &mut buf)).collect();
    json!({"width": inv.width, "height": inv.height, "instances": instances})
}

/// Un'istanza come la legge la pagina.
fn instance(id: usize, label: Option<&str>, parent: Option<usize>, rle: &Rle, buf: &mut Vec<bool>) -> Value {
    let (path, bbox) = crate::outline::outline(rle, buf);
    json!({"id": id, "label": label, "parent": parent, "area": rle.area(), "box": bbox, "path": path})
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modifiche_dal_json() {
        let e = |s: &str| serde_json::from_str::<Edit>(s);
        assert!(matches!(e(r#"{"merge":[1,2]}"#), Ok(Edit::Merge { merge }) if merge == [1, 2]));
        assert!(matches!(e(r#"{"points":[{"x":1,"y":2.5,"on":true}],"keep":false}"#), Ok(Edit::Segment { points, keep: false }) if points.len() == 1));
        assert!(e(r#"{"x":1}"#).is_err());
    }

    #[test]
    fn valori_dalla_query() {
        let q = "quality=1&title=sala%20%C3%A8%20100%&id=12";
        assert_eq!(param(q, "quality").as_deref(), Some("1"));
        assert_eq!(param(q, "title").as_deref(), Some("sala è 100%"));
        assert_eq!(param(q, "id").as_deref(), Some("12"));
        assert_eq!(param("xquality=1", "quality"), None);
        assert_eq!(param("", "id"), None);
    }

    #[test]
    fn solo_jpeg_e_png() {
        assert_eq!(extension(&[0xFF, 0xD8, 0xFF, 0xE0]), Some("jpg"));
        assert_eq!(extension(b"\x89PNG\r\n\x1a\n...."), Some("png"));
        assert_eq!(extension(b"GIF89a"), None);
    }
}
