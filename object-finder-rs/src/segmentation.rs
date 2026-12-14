//! Stage 2 — dove sono tutte le istanze di ogni concetto: `segmentation.py` più
//! `sam3_vulkan.py`, col modello in-process (crate `sam3-vulkan`) invece che dietro una pipe.

use crate::geometry as g;
use crate::preprocess::{Tokens, pixel_values, upscale_window};
use crate::rle::Rle;
use crate::types::{BoxI, Detection, Error, Tile};
use crate::vocabulary::Concept;
use image::RgbImage;
use sam3_vulkan::{MASK_BYTES, Prompt, Request, Sam3};

const THRESHOLD: f32 = 0.5;
const MASK: usize = 288;

/// Il valore che Python legge dal JSON del binario: il decimale più corto dell'f32, in f64.
fn as_python(x: f32) -> f64 {
    x.to_string().parse().expect("un f32 formattato si rilegge")
}

type Found = (Rle, BoxI, f64);

/// `f` su ogni elemento, in ordine, sui core della macchina: i thread prendono gli
/// elementi a turno, così le maschere grandi non finiscono tutte su uno.
fn par_map<T: Sync, U: Send>(items: &[T], f: impl Fn(&T) -> U + Sync) -> Vec<U> {
    let n = std::thread::available_parallelism().map_or(1, std::num::NonZero::get).min(items.len()).max(1);
    let f = &f;
    let parts: Vec<Vec<U>> = std::thread::scope(|s| {
        let hs: Vec<_> =
            (0..n).map(|t| s.spawn(move || items.iter().skip(t).step_by(n).map(f).collect())).collect();
        hs.into_iter().map(|h| h.join().expect("thread del post-processing")).collect()
    });
    let mut its: Vec<_> = parts.into_iter().map(Vec::into_iter).collect();
    (0..items.len()).map(|i| its[i % n].next().expect("un risultato per elemento")).collect()
}

pub struct Segmenter {
    sam: Sam3,
    tokens: Tokens,
}

impl Segmenter {
    pub fn load() -> Result<Self, Error> {
        let root = crate::models::sam_root()?;
        let sam = Sam3::load(&root)?;
        eprintln!("SAM 3 int8 Vulkan on {}", sam3_vulkan::device_name()?);
        Ok(Self { sam, tokens: Tokens::load(&root.join("tokenizer/tokenizer.json"))? })
    }

    /// Le istanze di ciascun prompt su una porzione: maschera come RLE della foto `size`
    /// (la porzione sta in `off`), box in pixel della porzione (troncati come `int()`), score.
    fn detect(
        &mut self,
        crop: &RgbImage,
        prompts: &[&str],
        off: (usize, usize),
        size: (usize, usize),
    ) -> Result<Vec<Vec<Found>>, Error> {
        if prompts.is_empty() {
            return Ok(vec![]);
        }
        let mut req = Request { threshold: THRESHOLD, prompts: Vec::with_capacity(prompts.len()) };
        for &p in prompts {
            let (ids, mask) = self.tokens.encode(p)?;
            req.prompts.push(Prompt { text: p.to_string(), ids, mask });
        }
        let (found, masks) = self.sam.image(&req, &pixel_values(crop))?;
        let (w, h) = (crop.width() as usize, crop.height() as usize);
        let logits: Vec<f32> =
            masks.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        debug_assert_eq!(found.iter().map(Vec::len).sum::<usize>() * MASK_BYTES, masks.len());
        // upscale e RLE sono metà del tempo della segmentazione: su tutti i core
        let chunks: Vec<&[f32]> = logits.chunks_exact(MASK * MASK).collect();
        let mut rles = par_map(&chunks, |m| {
            let win = upscale_window(m, MASK, w, h);
            Rle::encode_at(&win.mask, win.w, win.h, (off.0 + win.x, off.1 + win.y), size.0, size.1)
        })
        .into_iter();
        let scale = [w, h, w, h];
        let mut out = Vec::with_capacity(found.len());
        for per_prompt in found {
            let mut v = Vec::with_capacity(per_prompt.len());
            for f in per_prompt {
                let bbox: BoxI = std::array::from_fn(|i| (as_python(f.bbox[i]) * scale[i] as f64) as i64);
                v.push((rles.next().expect("una maschera per istanza"), bbox, as_python(f.score)));
            }
            out.push(v);
        }
        Ok(out)
    }

    fn run_pass(
        &mut self,
        crop: &RgbImage,
        concepts: &[Concept],
        size: (i64, i64),
        tile: Option<&Tile>,
    ) -> Result<Vec<Detection>, Error> {
        let offset = tile.map_or((0, 0), Tile::offset);
        let pairs: Vec<(&Concept, &str)> =
            concepts.iter().flat_map(|c| c.segmentation_prompts.iter().map(move |p| (c, p.as_str()))).collect();
        let prompts: Vec<&str> = pairs.iter().map(|&(_, p)| p).collect();
        let off = (offset.0 as usize, offset.1 as usize);
        let found = self.detect(crop, &prompts, off, (size.0 as usize, size.1 as usize))?;
        let mut out = Vec::new();
        for (&(c, prompt), found) in pairs.iter().zip(found) {
            for (mask_rle, bbox, score) in found {
                let gbox = g::clip_box(g::to_global(bbox, offset), size);
                out.push(Detection {
                    prompt: prompt.to_string(),
                    display_label: c.display_label.clone(),
                    bbox: gbox,
                    mask_rle,
                    score,
                    source: if tile.is_some() { "tile" } else { "full" }.to_string(),
                    tile_index: tile.map(|t| t.index),
                    authoritative: tile.is_none_or(|t| g::contains(t.core_box, g::centroid(gbox))),
                    touches_inner_edge: tile.is_some_and(|t| g::touches_crop_edge(gbox, t.crop_box, size)),
                });
            }
        }
        Ok(out)
    }

    /// (detection, detection ROI). La ROI solo dalla passata full: ogni tile vede un
    /// pezzo di tavolo e lo chiama tavolo.
    pub fn segment(
        &mut self,
        img: &RgbImage,
        concepts: &[Concept],
        roi_prompts: &[String],
        on_pass: &mut dyn FnMut(usize, usize),
    ) -> Result<(Vec<Detection>, Vec<Detection>), Error> {
        let size = (i64::from(img.width()), i64::from(img.height()));
        let roi_label = "__roi__";
        let mut all = concepts.to_vec();
        all.push(Concept {
            display_label: roi_label.into(),
            segmentation_prompts: roi_prompts.to_vec(),
            aliases: vec![],
            discovered: false,
        });
        let tiles = g::tiles(size);
        on_pass(0, tiles.len() + 1);
        let full = self.run_pass(img, &all, size, None)?;
        on_pass(1, tiles.len() + 1);
        let (roi, mut dets): (Vec<Detection>, Vec<Detection>) =
            full.into_iter().partition(|d| d.display_label == roi_label);
        eprintln!("full: {} detections, {} roi", dets.len(), roi.len());
        for (i, t) in tiles.iter().enumerate() {
            let crop = crate::preprocess::crop(img, t.crop_box);
            let d = self.run_pass(&crop, concepts, size, Some(t))?;
            on_pass(i + 2, tiles.len() + 1);
            eprintln!("tile {}: {} detections ({} authoritative)", t.index, d.len(), d.iter().filter(|x| x.authoritative).count());
            dets.extend(d);
        }
        Ok((dets, roi))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn par_map_tiene_l_ordine() {
        for n in [0, 1, 5, 13, 100] {
            let v: Vec<usize> = (0..n).collect();
            assert_eq!(par_map(&v, |x| x * 3), v.iter().map(|x| x * 3).collect::<Vec<_>>());
        }
    }
}
