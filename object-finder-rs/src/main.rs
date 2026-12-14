//! object-finder in Rust: `find` (discovery, segmentazione, riconciliazione, output) e
//! `reconcile` sugli stage2 salvati, `bench` contro le label fatte a mano. Non c'è annotazione.

mod bench;
mod check;
mod discovery;
mod geometry;
mod library;
mod models;
mod outline;
mod output;
mod points;
mod preprocess;
mod reconcile;
mod rle;
mod segmentation;
mod types;
mod ui;
mod vocabulary;

use clap::{Parser, Subcommand};
use std::collections::HashSet;
use image::RgbImage;
use std::path::{Path, PathBuf};
use std::time::Instant;
use types::{Error, Inventory, Stage2};
use vocabulary::Vocabulary;

#[derive(Parser)]
#[command(name = "object-finder-rs")]
struct Cli {
    /// without a command the browser interface opens
    #[command(subcommand)]
    cmd: Option<Cmd>,
}

#[derive(Subcommand)]
enum Cmd {
    /// Inventory of one or more photos (or folders): VLM discovery, SAM 3 int8 on Vulkan,
    /// reconciliation
    Find {
        #[arg(required = true)]
        images: Vec<PathBuf>,
        #[arg(long, default_value = "out")]
        out: PathBuf,
        /// seed vocabulary (default: the built-in one)
        #[arg(long)]
        vocabulary: Option<PathBuf>,
        /// skip stage 1 and use only the seed vocabulary
        #[arg(long)]
        skip_discovery: bool,
        /// higher accuracy: discovery with Qwen3-VL-8B instead of LFM2.5-VL-3B (downloaded on
        /// first use, 7.9 GB). About twice as slow, needs about 11 GB of free video memory
        #[arg(long, conflicts_with_all = ["skip_discovery", "vlm", "vlm_url"])]
        quality: bool,
        /// discovery VLM GGUF (default: LFM2.5-VL-3B, downloaded on first use)
        #[arg(long, env = "OBJECT_FINDER_VLM", requires = "mmproj")]
        vlm: Option<PathBuf>,
        /// vision projector GGUF
        #[arg(long, env = "OBJECT_FINDER_MMPROJ", requires = "vlm")]
        mmproj: Option<PathBuf>,
        /// already running OpenAI-compatible server instead of the GGUFs, `/v1` included (e.g.
        /// http://localhost:11434/v1 for Ollama). Key in $OBJECT_FINDER_VLM_API_KEY
        #[arg(long, env = "OBJECT_FINDER_VLM_URL", value_name = "URL")]
        vlm_url: Option<String>,
        /// model on the --vlm-url server (e.g. qwen3-vl:8b)
        #[arg(long, env = "OBJECT_FINDER_VLM_MODEL", value_name = "NAME")]
        vlm_model: Option<String>,
        /// save the raw detections of each photo here, for `reconcile`
        #[arg(long, value_name = "DIR")]
        stage2: Option<PathBuf>,
    },
    /// Check whether this computer can run `find` (graphics card, engine, memory, disk
    /// space for the models), without downloading anything
    Check,
    /// Score inventories written by `find` against the hand-made labels: precision, recall,
    /// F1 (greedy 1-to-1 matching at box IoU ≥ 0.5), label accuracy, recall by size
    Bench {
        #[arg(required = true)]
        inventories: Vec<PathBuf>,
        /// folder with the labels, one `<photo stem>.json` per photo
        #[arg(long, default_value = "data/labels")]
        labels: PathBuf,
        /// score only the instances without a parent, for flat ground truth such as D2S
        #[arg(long)]
        top_level: bool,
    },
    /// Inventory (JSON and PNG) from the detections saved by `find --stage2`, without GPU
    Reconcile {
        stage2: Vec<PathBuf>,
        #[arg(long, default_value = "out")]
        out: PathBuf,
        /// seed vocabulary (default: the built-in one)
        #[arg(long)]
        vocabulary: Option<PathBuf>,
        /// photo folder, for the colour of thin objects
        #[arg(long, default_value = "data/images")]
        images: PathBuf,
    },
}

/// Da dove viene il VLM della discovery.
enum Vlm {
    None,
    Gguf(PathBuf, PathBuf),
    Remote(discovery::Endpoint),
}

/// Le foto delle cartelle, in ordine; i file così come sono.
fn expand(paths: &[PathBuf]) -> Result<Vec<PathBuf>, Error> {
    let mut out = Vec::new();
    for p in paths {
        if p.is_dir() {
            let mut v: Vec<PathBuf> = std::fs::read_dir(p)?
                .map(|e| e.map(|e| e.path()))
                .collect::<Result<_, _>>()?;
            v.retain(|q| {
                let ext = q.extension().and_then(|e| e.to_str()).map(str::to_lowercase);
                matches!(ext.as_deref(), Some("jpg" | "jpeg" | "png" | "webp" | "bmp"))
            });
            v.sort();
            out.extend(v);
        } else {
            out.push(p.clone());
        }
    }
    if out.is_empty() {
        return Err("no image found".into());
    }
    Ok(out)
}

/// `pipeline.run`. I due modelli non sono mai coresidenti (llama-server ~10 GB, SAM 3
/// ~2 GB su 12): batch per stage, il server si ferma prima che SAM 3 si carichi.
/// `progress(fase, fatti, totale)`: fasi `discovery`, `segmentation`, `reconcile`.
fn find(
    images: &[PathBuf],
    out: &Path,
    vocab_path: Option<&Path>,
    vlm: Vlm,
    stage2: Option<&Path>,
    progress: &mut dyn FnMut(&str, u64, u64),
) -> Result<Vec<Inventory>, Error> {
    let mut vocab = Vocabulary::load(vocab_path)?;
    let materials: HashSet<String> = vocab.materials.iter().cloned().collect();
    let connectors: HashSet<String> = vocab.connectors.iter().cloned().collect();
    let mut opened = Vec::with_capacity(images.len());
    for p in images {
        let name = p.file_name().and_then(|n| n.to_str()).ok_or("file name is not UTF-8")?.to_string();
        let stem = p.file_stem().and_then(|n| n.to_str()).ok_or("file name is not UTF-8")?.to_string();
        opened.push((name, stem, preprocess::load_rgb(p)?));
    }
    let tile_crops = |img: &RgbImage| -> Vec<RgbImage> {
        geometry::tiles((i64::from(img.width()), i64::from(img.height())))
            .iter()
            .map(|t| preprocess::crop(img, t.crop_box))
            .collect()
    };

    // --- stage 1: cosa c'è ---
    let discovered = !matches!(vlm, Vlm::None);
    let mut seconds: Vec<Vec<(&str, f64)>> = vec![vec![]; images.len()];
    let per_image: Vec<Vec<vocabulary::Concept>> = match vlm {
        Vlm::None => {
            eprintln!("discovery skipped: using the seed vocabulary ({} concepts)", vocab.concepts.len());
            vec![vocab.concepts.clone(); images.len()]
        }
        vlm => {
            let server;
            let ep = match vlm {
                Vlm::Remote(ep) => {
                    if !ep.is_local() {
                        eprintln!("discovery on a remote server: photos leave this machine ({})", ep.url);
                    }
                    ep
                }
                Vlm::Gguf(m, p) => {
                    server = discovery::LlamaServer::start(&m, &p)?;
                    let e = &server.endpoint;
                    discovery::Endpoint { url: e.url.clone(), model: None, api_key: None }
                }
                Vlm::None => unreachable!(),
            };
            let mut v = Vec::with_capacity(images.len());
            for (i, (name, _, img)) in opened.iter().enumerate() {
                let t0 = Instant::now();
                let c = discovery::discover(img, &tile_crops(img), &mut vocab, &ep, &mut |d, t| {
                    progress("discovery", d as u64, t as u64)
                })?;
                seconds[i].push(("discovery", t0.elapsed().as_secs_f64()));
                eprintln!("{name}: {} concepts in {:.0}s", c.len(), t0.elapsed().as_secs_f64());
                v.push(c);
            }
            v
        } // il server si ferma qui
    };

    // --- stage 2 + 3: dove, e chi è chi ---
    let mut seg = segmentation::Segmenter::load()?;
    let mut invs = Vec::with_capacity(images.len());
    for (i, (name, stem, img)) in opened.iter().enumerate() {
        let size = (i64::from(img.width()), i64::from(img.height()));
        let t0 = Instant::now();
        let (dets, roi) = seg.segment(img, &per_image[i], &vocab.roi_prompts, &mut |d, t| {
            progress("segmentation", d as u64, t as u64)
        })?;
        progress("reconcile", 0, 1);
        let t1 = Instant::now();
        let stage2_copy = stage2.map(|_| (dets.clone(), roi.clone()));
        let instances = reconcile::reconcile(dets, &roi, img, &materials, &connectors);
        seconds[i].push(("segmentation", (t1 - t0).as_secs_f64()));
        seconds[i].push(("reconcile", t1.elapsed().as_secs_f64()));
        let times: Vec<String> = seconds[i].iter().map(|(k, v)| format!("{k} {v:.1}s")).collect();
        eprintln!("{name}: times {}", times.join("  "));
        if let (Some(dir), Some((dets, roi))) = (stage2, stage2_copy) {
            std::fs::create_dir_all(dir)?;
            let secs: serde_json::Map<String, serde_json::Value> =
                seconds[i].iter().map(|(k, v)| (k.to_string(), serde_json::json!(types::round2(*v)))).collect();
            let meta = serde_json::json!({
                "concepts": per_image[i].iter().map(|c| &c.display_label).collect::<Vec<_>>(),
                "discovery": discovered,
                "seconds": secs,
            });
            let s = Stage2 { image: name.clone(), size, dets, roi, meta };
            std::fs::write(dir.join(format!("{stem}.stage2.json")), serde_json::to_string(&s)?)?;
        }
        let inv = Inventory { image: name.clone(), width: size.0, height: size.1, instances };
        output::write(&inv, img, out, stem)?; // scritto prima della foto successiva
        invs.push(inv);
    }
    Ok(invs)
}

/// Prima di una corsa: GPU Vulkan, llama-server se serve, pesi (scaricati se mancano).
/// `progress("download", byte, totale)`.
/// Il controllo del sistema per questo VLM: `report` riceve l'esito, un `Fail` ferma
/// tutto. Poi scarica i modelli che mancano; `points`: anche quelli dei clic sulla pagina.
fn prepare(
    vlm: &Vlm,
    points: bool,
    report: &mut dyn FnMut(&[check::Item]),
    progress: &mut dyn FnMut(&str, u64, u64),
) -> Result<(), Error> {
    let mut files: Vec<&models::File> = models::SAM.iter().collect();
    if points {
        files.extend(&models::SAM_POINTS);
    }
    let mut llama = None;
    if let Vlm::Gguf(m, _) = vlm {
        llama = Some(check::Vlm::Default);
        if *m == models::path(&models::LFM[0])? {
            files.extend(&models::LFM);
        } else if *m == models::path(&models::QWEN[0])? {
            files.extend(&models::QWEN);
            llama = Some(check::Vlm::Quality);
        }
    }
    let items = check::system(llama, &files);
    report(&items);
    if let Some(fail) = items.iter().find(|i| i.level == check::Level::Fail) {
        return Err(format!("{}: {}", fail.what, fail.detail).into());
    }
    models::ensure(&files, &mut |d, t| progress("download", d, t))
}

fn print_checks(items: &[check::Item]) {
    for i in items {
        let mark = match i.level {
            check::Level::Ok => "ok  ",
            check::Level::Warn => "note",
            check::Level::Fail => "FAIL",
        };
        eprintln!("[{mark}] {}: {}", i.what, i.detail);
    }
}

/// Il VLM scelto dagli argomenti: di default LFM2.5-VL-3B nella cache HF, con `quality`
/// Qwen3-VL-8B.
fn pick_vlm(
    skip_discovery: bool,
    url: Option<String>,
    model: Option<String>,
    gguf: Option<(PathBuf, PathBuf)>,
    quality: bool,
) -> Result<Vlm, Error> {
    Ok(match (skip_discovery, url, gguf) {
        (true, _, _) => Vlm::None,
        (false, Some(url), _) => Vlm::Remote(discovery::Endpoint {
            url: url.trim_end_matches('/').to_string(),
            model,
            api_key: std::env::var("OBJECT_FINDER_VLM_API_KEY").ok(),
        }),
        (false, None, Some((m, p))) => {
            for f in [&m, &p] {
                if !f.is_file() {
                    return Err(format!("{} does not exist", f.display()).into());
                }
            }
            Vlm::Gguf(m, p)
        }
        (false, None, None) => {
            let f = if quality { &models::QWEN } else { &models::LFM };
            Vlm::Gguf(models::path(&f[0])?, models::path(&f[1])?)
        }
    })
}

fn main() -> Result<(), Error> {
    // attenzione in f16: 2.4 → 1.2 s a tile, la configurazione del F1 0.976 pubblicato
    if std::env::var_os("ONNX_VULKAN_ATTENTION_FP16").is_none() {
        // SAFETY: prima riga di main, nessun altro thread esiste ancora
        unsafe { std::env::set_var("ONNX_VULKAN_ATTENTION_FP16", "1") };
    }
    match Cli::parse().cmd {
        None => ui::serve(),
        Some(Cmd::Find { images, out, vocabulary, skip_discovery, quality, vlm, mmproj, vlm_url, vlm_model, stage2 }) => {
            let vlm = pick_vlm(skip_discovery, vlm_url, vlm_model, vlm.zip(mmproj), quality)?;
            let mut shown = u64::MAX;
            prepare(&vlm, false, &mut print_checks, &mut |_, d, t| {
                // una riga ogni 100 MB, non ogni MB
                if d / 100_000_000 != shown {
                    shown = d / 100_000_000;
                    eprintln!("downloaded {:.1}/{:.1} GB", d as f64 / 1e9, t as f64 / 1e9);
                }
            })?;
            let images = expand(&images)?;
            for inv in find(&images, &out, vocabulary.as_deref(), vlm, stage2.as_deref(), &mut |_, _, _| {})? {
                println!("{}", output::summary(&inv));
            }
            Ok(())
        }
        Some(Cmd::Check) => {
            let files: Vec<&models::File> = models::SAM.iter().chain(&models::SAM_POINTS).chain(&models::LFM).collect();
            let items = check::system(Some(check::Vlm::Default), &files);
            print_checks(&items);
            if items.iter().any(|i| i.level == check::Level::Fail) {
                return Err("this computer cannot run Object Finder".into());
            }
            Ok(())
        }
        Some(Cmd::Bench { inventories, labels, top_level }) => bench::run(&inventories, &labels, top_level),
        Some(Cmd::Reconcile { stage2, out, vocabulary, images }) => {
            let vocab = Vocabulary::load(vocabulary.as_deref())?;
            let materials: HashSet<String> = vocab.materials.iter().cloned().collect();
            let connectors: HashSet<String> = vocab.connectors.iter().cloned().collect();
            std::fs::create_dir_all(&out)?;
            for path in stage2 {
                let s: Stage2 = serde_json::from_str(&std::fs::read_to_string(&path)?)?;
                let img = preprocess::load_rgb(&images.join(&s.image))?;
                if (i64::from(img.width()), i64::from(img.height())) != s.size {
                    return Err(format!("{}: size differs from the stage2 file", s.image).into());
                }
                let instances = reconcile::reconcile(s.dets, &s.roi, &img, &materials, &connectors);
                let name = path.file_name().and_then(|n| n.to_str()).ok_or("file name is not UTF-8")?;
                let stem = name.strip_suffix(".stage2.json").unwrap_or(name);
                let inv = Inventory { image: s.image, width: s.size.0, height: s.size.1, instances };
                output::write(&inv, &img, &out, stem)?;
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quality_sceglie_qwen() {
        let gguf = |quality| match pick_vlm(false, None, None, None, quality).unwrap() {
            Vlm::Gguf(m, p) => (m, p),
            _ => panic!("atteso un GGUF"),
        };
        assert_eq!(gguf(false), (models::path(&models::LFM[0]).unwrap(), models::path(&models::LFM[1]).unwrap()));
        assert_eq!(gguf(true), (models::path(&models::QWEN[0]).unwrap(), models::path(&models::QWEN[1]).unwrap()));
        assert!(matches!(pick_vlm(true, None, None, None, false).unwrap(), Vlm::None));
    }
}
