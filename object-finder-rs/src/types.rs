//! Tipi del dominio, come `object_finder/types.py` e `stage2.py`.

use crate::rle::Rle;
use serde::{Deserialize, Serialize};
use std::path::Path;

pub type Error = Box<dyn std::error::Error>;
pub type BoxI = [i64; 4]; // xyxy, half-open

#[derive(Clone, Debug)]
pub struct Tile {
    pub index: usize,
    pub crop_box: BoxI,
    pub core_box: BoxI,
}

impl Tile {
    pub fn offset(&self) -> (i64, i64) {
        (self.crop_box[0], self.crop_box[1])
    }
}

/// Ciò che SAM 3 produce per un prompt su una porzione. Non è una Instance.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Detection {
    pub prompt: String,
    pub display_label: String,
    #[serde(rename = "box")]
    pub bbox: BoxI,
    pub mask_rle: Rle,
    pub score: f64,
    pub source: String, // "full" | "tile"
    pub tile_index: Option<usize>,
    pub authoritative: bool,
    pub touches_inner_edge: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct Prov {
    pub prompt: String,
    pub label: String,
    pub source: String,
    pub tile: Option<usize>,
    pub score: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct Instance {
    pub id: usize,
    #[serde(rename = "box")]
    pub bbox: BoxI,
    pub mask_rle: Rle,
    pub display_label: Option<String>,
    pub score: f64,
    pub candidate_labels: Vec<String>,
    pub parent_id: Option<usize>,
    pub flags: Vec<String>,
    pub provenance: Vec<Prov>,
}

#[derive(Serialize)]
pub struct Inventory {
    pub image: String,
    pub width: i64,
    pub height: i64,
    pub instances: Vec<Instance>,
}

impl Inventory {
    /// Lo stesso JSON di `json.dumps(indent=2, ensure_ascii=False)`.
    pub fn write(&self, path: &Path) -> Result<(), Error> {
        std::fs::write(path, serde_json::to_string_pretty(self)?)?;
        Ok(())
    }
}

/// Cache dello stage 2 (`stage2.py`): le detection grezze di una foto.
#[derive(Serialize, Deserialize)]
pub struct Stage2 {
    pub image: String,
    pub size: (i64, i64),
    pub dets: Vec<Detection>,
    pub roi: Vec<Detection>,
    #[serde(default)]
    pub meta: serde_json::Value,
}

/// `round(x, 2)` di Python, per i tempi.
pub fn round2(x: f64) -> f64 {
    format!("{x:.2}").parse().expect("un float formattato si rilegge")
}

/// `round(x, 4)` di Python: arrotondamento corretto sul valore decimale esatto.
pub fn round4(x: f64) -> f64 {
    format!("{x:.4}").parse().expect("un float formattato si rilegge")
}
