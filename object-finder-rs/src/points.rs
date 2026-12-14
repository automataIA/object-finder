//! Un oggetto dal clic sulla pagina: SAM 3 a punti (`tracker_vision_encoder` +
//! `prompt_decoder`) sull'intera foto. Su `foto.jpg`, con un clic dentro ciascuna delle
//! 63 istanze della pipeline, IoU mediano 0.84 (piccole) e 0.82 (grandi) con la sua
//! maschera; una finestra attorno al clic non faceva meglio.

use crate::preprocess::{pixel_values, upscale_mask};
use crate::rle::Rle;
use crate::types::{BoxI, Error};
use image::RgbImage;
use sam3_vulkan::{Click, Embeddings, Points};

const MASK: usize = 288;

/// I due grafi e le feature di una foto, calcolate una volta: ogni clic poi costa il
/// solo decoder.
pub struct Clicker {
    sam: Points,
    emb: Embeddings,
    size: (u32, u32),
}

impl Clicker {
    pub fn new(img: &RgbImage) -> Result<Self, Error> {
        let mut sam = Points::load(&crate::models::sam_root()?)?;
        let emb = sam.embed(&pixel_values(img))?;
        Ok(Self { sam, emb, size: img.dimensions() })
    }

    /// Maschera e box dell'oggetto indicato dai punti; `None` se il decoder non vede un
    /// oggetto lì.
    pub fn mask(&mut self, clicks: &[Click]) -> Result<Option<(Rle, BoxI)>, Error> {
        let (w, h) = (self.size.0 as usize, self.size.1 as usize);
        let seg = self.sam.segment(&self.emb, clicks)?;
        let m = upscale_mask(&seg.logits, MASK, w, h);
        Ok(bbox(&m, w).filter(|_| seg.present).map(|b| (Rle::encode(&m, h as u32, w as u32), b)))
    }
}

/// Il ritaglio da far nominare al VLM: il box con un quarto del lato in più per parte
/// (almeno 32 px), entro la foto `w`×`h`.
pub fn context([x0, y0, x1, y1]: BoxI, (w, h): (u32, u32)) -> BoxI {
    let (mx, my) = (((x1 - x0) / 4).max(32), ((y1 - y0) / 4).max(32));
    [(x0 - mx).max(0), (y0 - my).max(0), (x1 + mx).min(i64::from(w)), (y1 + my).min(i64::from(h))]
}

/// Il box `[x0, y0, x1, y1)` dei pixel accesi di una maschera larga `w`.
fn bbox(m: &[bool], w: usize) -> Option<BoxI> {
    let mut b: Option<BoxI> = None;
    for (i, _) in m.iter().enumerate().filter(|&(_, &on)| on) {
        let (x, y) = ((i % w) as i64, (i / w) as i64);
        b = Some(match b {
            None => [x, y, x + 1, y + 1],
            Some([x0, y0, x1, y1]) => [x0.min(x), y0.min(y), x1.max(x + 1), y1.max(y + 1)],
        });
    }
    b
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn box_dei_pixel_accesi() {
        let mut m = vec![false; 5 * 4];
        assert_eq!(bbox(&m, 5), None);
        m[5 + 1] = true; // (1, 1)
        m[2 * 5 + 3] = true; // (3, 2)
        assert_eq!(bbox(&m, 5), Some([1, 1, 4, 3]));
    }

    #[test]
    fn contesto_entro_la_foto() {
        assert_eq!(context([10, 100, 210, 140], (1000, 1000)), [0, 68, 260, 172]);
        assert_eq!(context([900, 900, 1000, 1000], (1000, 1000)), [868, 868, 1000, 1000]);
    }
}
