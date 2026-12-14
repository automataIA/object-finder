//! Il computer può far girare la pipeline? Scheda video per SAM 3, motore della discovery,
//! memoria video, spazio per i modelli. Ogni voce dice cosa ha trovato; solo `Fail`
//! impedisce di partire.

use crate::discovery;
use crate::models;
use serde::Serialize;

/// Il VLM che llama-server caricherà, per la memoria video che serve.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Vlm {
    /// LFM2.5-VL-3B o un GGUF scelto a mano: picco 4.0 GB su `foto.jpg` (RTX 4070), SAM 3
    /// int8 3.5 GB, mai insieme. Sotto la soglia solo un avviso.
    Default,
    /// Qwen3-VL-8B (`--quality`): picco 9.5 GB. Sotto la soglia non si parte: llama-server
    /// riempirebbe la memoria video.
    Quality,
}

impl Vlm {
    fn need_mib(self) -> u64 {
        match self {
            Vlm::Default => 4096,
            Vlm::Quality => 10240,
        }
    }
}

#[derive(Serialize, Clone, Copy, PartialEq, Eq, Debug)]
#[serde(rename_all = "lowercase")]
pub enum Level {
    Ok,
    Warn,
    Fail,
}

#[derive(Serialize, Clone, Debug)]
pub struct Item {
    pub what: &'static str,
    pub level: Level,
    pub detail: String,
}

fn item(what: &'static str, level: Level, detail: String) -> Item {
    Item { what, level, detail }
}

fn gb(bytes: u64) -> String {
    format!("{:.1} GB", bytes as f64 / 1e9)
}

/// `llama`: il VLM, se la discovery gira su un llama-server locale; `files`: i modelli che
/// servono.
pub fn system(llama: Option<Vlm>, files: &[&models::File]) -> Vec<Item> {
    let mut out = Vec::new();
    let sam_gpu = sam3_vulkan::device_name();
    out.push(match &sam_gpu {
        Ok(name) => item("Graphics card", Level::Ok, name.to_string()),
        Err(e) => item(
            "Graphics card",
            Level::Fail,
            format!("no usable Vulkan graphics card ({e}): a graphics card with its Vulkan drivers is required"),
        ),
    });
    if let Some(vlm) = llama {
        match discovery::engine() {
            Ok(engine) => {
                // la scheda di SAM 3, se il motore la vede; altrimenti quella con più memoria libera
                let sam_name = sam_gpu.as_ref().map_or("", |n| &**n);
                let gpu = engine
                    .gpus
                    .iter()
                    .find(|g| !sam_name.is_empty() && g.name.starts_with(sam_name))
                    .or_else(|| engine.gpus.iter().max_by_key(|g| g.free_mib))
                    .expect("engine() ha almeno una GPU");
                out.push(if gpu.backend == "Vulkan" && engine.cuda_unusable && gpu.name.contains("NVIDIA") {
                    item(
                        "Recognition",
                        Level::Warn,
                        "CUDA not available, using Vulkan: slower and less accurate. Update the NVIDIA driver".into(),
                    )
                } else {
                    item("Recognition", Level::Ok, format!("{} on {}", gpu.backend, gpu.name))
                });
                let free = gb(gpu.free_mib << 20);
                let need = vlm.need_mib();
                out.push(if gpu.free_mib >= need {
                    item("Video memory", Level::Ok, format!("{free} free"))
                } else if vlm == Vlm::Quality {
                    item(
                        "Video memory",
                        Level::Fail,
                        format!(
                            "{free} free, about {} needed for higher accuracy: close programs that use the \
                             graphics card, or use the normal mode",
                            gb(need << 20)
                        ),
                    )
                } else {
                    item(
                        "Video memory",
                        Level::Warn,
                        format!(
                            "{free} free, about {} needed: close programs that use the graphics card, or the run may fail",
                            gb(need << 20)
                        ),
                    )
                });
            }
            Err(e) => out.push(item("Recognition", Level::Fail, e.to_string())),
        }
    }
    out.push(disk(files));
    out
}

fn disk(files: &[&models::File]) -> Item {
    let need = match models::missing_bytes(files) {
        Ok(0) => return item("Models", Level::Ok, "already downloaded".into()),
        Ok(n) => n,
        Err(e) => return item("Models", Level::Fail, e.to_string()),
    };
    match models::free_space() {
        Ok((dir, free)) if free > need => item(
            "Models",
            Level::Ok,
            format!("{} to download (first run only), {} free in {}", gb(need), gb(free), dir.display()),
        ),
        Ok((dir, free)) => item(
            "Models",
            Level::Fail,
            format!("{} free space needed in {}, only {} available", gb(need), dir.display(), gb(free)),
        ),
        Err(e) => item("Models", Level::Fail, format!("cannot read free disk space: {e}")),
    }
}
