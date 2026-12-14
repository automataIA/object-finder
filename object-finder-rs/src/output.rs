//! Scrittura dei risultati (`output.py`). Sempre su path locali: niente upload, mai.

use crate::types::{Error, Instance, Inventory};
use ab_glyph::{Font, FontVec, PxScale, ScaleFont, point};
use image::RgbImage;
use sha2::{Digest, Sha256};
use std::path::Path;

const FONTS: [&str; 3] = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans.ttf",
];

/// Colore stabile della label (`_colour`): tinta dai primi 32 bit dello sha256, saturazione
/// 0.75; grigio fisso per le entità senza nome.
pub(crate) fn colour(label: Option<&str>) -> [u8; 3] {
    let Some(label) = label else { return [128, 128, 128] };
    let d = Sha256::digest(label.as_bytes());
    let h = f64::from(u32::from_be_bytes([d[0], d[1], d[2], d[3]]) % 360) / 360.0;
    // colorsys.hsv_to_rgb con v = 1
    let (s, v) = (0.75, 1.0);
    let i = (h * 6.0) as i64;
    let f = h * 6.0 - i as f64;
    let (p, q, t) = (v * (1.0 - s), v * (1.0 - s * f), v * (1.0 - s * (1.0 - f)));
    let (r, g, b) = match i % 6 {
        0 => (v, t, p),
        1 => (q, v, p),
        2 => (p, v, t),
        3 => (p, q, v),
        4 => (t, p, v),
        _ => (v, p, q),
    };
    [(r * 255.0) as u8, (g * 255.0) as u8, (b * 255.0) as u8]
}

/// Bordo di `ImageDraw.rectangle(box, width=w)`: spesso `w` verso l'interno, estremi inclusi.
fn rectangle(img: &mut RgbImage, [x0, y0, x1, y1]: [i64; 4], w: i64, c: [u8; 3]) {
    let (iw, ih) = (i64::from(img.width()), i64::from(img.height()));
    for y in y0.max(0)..=y1.min(ih - 1) {
        for x in x0.max(0)..=x1.min(iw - 1) {
            if x < x0 + w || x > x1 - w || y < y0 + w || y > y1 - w {
                img.put_pixel(x as u32, y as u32, image::Rgb(c));
            }
        }
    }
}

/// Testo con l'ascendente in `(x, y)`, come l'ancora "la" di Pillow.
fn text(img: &mut RgbImage, font: &FontVec, size: f32, (x, y): (f32, f32), s: &str, c: [u8; 3]) {
    let scale = PxScale::from(size * font.height_unscaled() / font.units_per_em().unwrap_or(2048.0));
    let sf = font.as_scaled(scale);
    let (mut pen, base) = (x, y + sf.ascent());
    let mut prev = None;
    for ch in s.chars() {
        let id = font.glyph_id(ch);
        if let Some(p) = prev {
            pen += sf.kern(p, id);
        }
        if let Some(g) = font.outline_glyph(id.with_scale_and_position(scale, point(pen, base))) {
            let b = g.px_bounds();
            g.draw(|gx, gy, a| {
                let (px, py) = (b.min.x as i64 + i64::from(gx), b.min.y as i64 + i64::from(gy));
                if px < 0 || py < 0 || px >= i64::from(img.width()) || py >= i64::from(img.height()) {
                    return;
                }
                let o = img.get_pixel_mut(px as u32, py as u32);
                for (v, &ck) in o.0.iter_mut().zip(&c) {
                    *v = (f32::from(ck) * a + f32::from(*v) * (1.0 - a)).round() as u8;
                }
            });
        }
        pen += sf.h_advance(id);
        prev = Some(id);
    }
}

/// Maschere velate al 45% del colore della label, box e tag `id label ⊂parent`.
pub fn overlay(img: &RgbImage, instances: &[Instance], path: &Path) -> Result<(), Error> {
    let (w, h) = (img.width() as usize, img.height() as usize);
    let mut tint: Vec<f32> = img.as_raw().iter().map(|&v| f32::from(v)).collect();
    let mut mask = vec![false; w * h];
    for inst in instances {
        let c = colour(inst.display_label.as_deref()).map(|v| 0.45f32 * f32::from(v));
        mask.fill(false);
        inst.mask_rle.decode_into(&mut mask);
        for (px, _) in tint.chunks_exact_mut(3).zip(&mask).filter(|(_, m)| **m) {
            for k in 0..3 {
                px[k] = 0.55f32 * px[k] + c[k];
            }
        }
    }
    let raw: Vec<u8> = tint.iter().map(|&v| v as u8).collect();
    let mut out = RgbImage::from_raw(w as u32, h as u32, raw).ok_or("overlay buffer")?;

    let font = FONTS.iter().find_map(|p| std::fs::read(p).ok()).and_then(|d| FontVec::try_from_vec(d).ok());
    if font.is_none() {
        eprintln!("DejaVuSans.ttf not found: overlay without labels");
    }
    let size = (w as i64 / 120).max(14);
    for inst in instances {
        let c = colour(inst.display_label.as_deref());
        rectangle(&mut out, inst.bbox, (w as i64 / 900).max(2), c);
        let mut tag = match &inst.display_label {
            Some(l) => format!("{} {l}", inst.id),
            None => format!("{} (unnamed)", inst.id),
        };
        if let Some(p) = inst.parent_id {
            tag += &format!(" ⊂{p}");
        }
        if let Some(f) = &font {
            let pos = ((inst.bbox[0] + 3) as f32, (inst.bbox[1] - size - 3).max(0) as f32);
            text(&mut out, f, size as f32, pos, &tag, c);
        }
    }
    out.save(path)?;
    eprintln!("overlay: {}", path.display());
    Ok(())
}

pub fn write(inv: &Inventory, img: &RgbImage, out_dir: &Path, stem: &str) -> Result<(), Error> {
    std::fs::create_dir_all(out_dir)?;
    let json = out_dir.join(format!("{stem}.json"));
    inv.write(&json)?;
    overlay(img, &inv.instances, &out_dir.join(format!("{stem}.png")))?;
    eprintln!("inventory: {} ({} instances)", json.display(), inv.instances.len());
    Ok(())
}

/// Il riepilogo a terminale: conteggi per label, dal più frequente (ordine stabile).
pub fn summary(inv: &Inventory) -> String {
    let mut lines = vec![format!("{}  {}x{}  {} instances", inv.image, inv.width, inv.height, inv.instances.len())];
    let mut counts: Vec<(Option<&str>, usize)> = Vec::new();
    for i in &inv.instances {
        let l = i.display_label.as_deref();
        match counts.iter_mut().find(|(k, _)| *k == l) {
            Some((_, n)) => *n += 1,
            None => counts.push((l, 1)),
        }
    }
    counts.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
    for (label, n) in counts {
        lines.push(format!("  {n:>3}  {}", label.unwrap_or("None")));
    }
    let nested = inv.instances.iter().filter(|i| i.parent_id.is_some()).count();
    if nested > 0 {
        let parents: std::collections::HashSet<_> = inv.instances.iter().filter_map(|i| i.parent_id).collect();
        lines.push(format!("  {nested} instances nested in {} containers", parents.len()));
    }
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn colori_come_python() {
        // `output._colour` su queste label
        assert_eq!(colour(None), [128, 128, 128]);
        assert_eq!(colour(Some("box")), [255, 63, 194]);
        assert_eq!(colour(Some("screwdriver")), [165, 63, 255]);
    }
}
