//! Tiling, box e scafo convesso: `object_finder/geometry.py`, senza logica di dominio.

use crate::types::{BoxI, Tile};

pub const TILE: i64 = 1024;
pub const STRIDE: i64 = 768;

/// Origini dei tile lungo un asse. Ultima allineata al bordo, senza duplicati.
fn starts(extent: i64, tile: i64, stride: i64) -> Vec<i64> {
    if extent <= tile {
        return vec![0];
    }
    let mut s: Vec<i64> = (0..extent).step_by(stride as usize).map(|s| s.min(extent - tile)).collect();
    s.sort_unstable();
    s.dedup();
    s
}

/// Intervalli di proprietà: partizionano [0, extent), il confine a metà dell'overlap.
fn cores(starts: &[i64], tile: i64, extent: i64) -> Vec<(i64, i64)> {
    let mut edges = vec![0];
    edges.extend(starts.windows(2).map(|ab| (ab[0] + tile + ab[1]).div_euclid(2)));
    edges.push(extent);
    edges.windows(2).map(|e| (e[0], e[1])).collect()
}

/// Griglia di tile per un'immagine (W, H), per righe.
pub fn tiles(size: (i64, i64)) -> Vec<Tile> {
    let (w, h) = size;
    let (xs, ys) = (starts(w, TILE, STRIDE), starts(h, TILE, STRIDE));
    let (cx, cy) = (cores(&xs, TILE, w), cores(&ys, TILE, h));
    let mut out = Vec::new();
    for (&y, &(cy0, cy1)) in ys.iter().zip(&cy) {
        for (&x, &(cx0, cx1)) in xs.iter().zip(&cx) {
            out.push(Tile {
                index: out.len(),
                crop_box: [x, y, (x + TILE).min(w), (y + TILE).min(h)],
                core_box: [cx0, cy0, cx1, cy1],
            });
        }
    }
    out
}

pub fn to_global(b: BoxI, offset: (i64, i64)) -> BoxI {
    [b[0] + offset.0, b[1] + offset.1, b[2] + offset.0, b[3] + offset.1]
}

pub fn clip_box(b: BoxI, size: (i64, i64)) -> BoxI {
    let (w, h) = size;
    [b[0].clamp(0, w), b[1].clamp(0, h), b[2].clamp(0, w), b[3].clamp(0, h)]
}

pub fn centroid(b: BoxI) -> (f64, f64) {
    ((b[0] + b[2]) as f64 / 2.0, (b[1] + b[3]) as f64 / 2.0)
}

/// Half-open: il punto sul bordo destro/basso appartiene al tile successivo.
pub fn contains(outer: BoxI, p: (f64, f64)) -> bool {
    outer[0] as f64 <= p.0 && p.0 < outer[2] as f64 && outer[1] as f64 <= p.1 && p.1 < outer[3] as f64
}

/// Il box tocca un bordo del ritaglio che non è anche bordo dell'immagine.
pub fn touches_crop_edge(b: BoxI, crop: BoxI, size: (i64, i64)) -> bool {
    const SLACK: i64 = 2;
    let (w, h) = size;
    (b[0] <= crop[0] + SLACK && crop[0] > 0)
        || (b[1] <= crop[1] + SLACK && crop[1] > 0)
        || (b[2] >= crop[2] - SLACK && crop[2] < w)
        || (b[3] >= crop[3] - SLACK && crop[3] < h)
}

fn inter(a: BoxI, b: BoxI) -> i64 {
    let ix = (a[2].min(b[2]) - a[0].max(b[0])).max(0);
    let iy = (a[3].min(b[3]) - a[1].max(b[1])).max(0);
    ix * iy
}

fn area(b: BoxI) -> i64 {
    (b[2] - b[0]) * (b[3] - b[1])
}

/// IoU dei box, per il matching di `bench`.
pub fn box_iou(a: BoxI, b: BoxI) -> f64 {
    let i = inter(a, b);
    let u = area(a) + area(b) - i;
    if u <= 0 { 0.0 } else { i as f64 / u as f64 }
}

/// Prefiltro economico prima dell'IoS sulle maschere.
pub fn box_ios(a: BoxI, b: BoxI) -> f64 {
    let i = inter(a, b);
    if i == 0 {
        return 0.0;
    }
    let smaller = area(a).min(area(b));
    if smaller == 0 { 0.0 } else { i as f64 / smaller as f64 }
}

pub fn box_hull<'a>(boxes: impl IntoIterator<Item = &'a BoxI>) -> BoxI {
    boxes.into_iter().fold([i64::MAX, i64::MAX, i64::MIN, i64::MIN], |h, b| {
        [h[0].min(b[0]), h[1].min(b[1]), h[2].max(b[2]), h[3].max(b[3])]
    })
}

pub fn box_intersection(a: BoxI, b: BoxI) -> Option<BoxI> {
    let r = [a[0].max(b[0]), a[1].max(b[1]), a[2].min(b[2]), a[3].min(b[3])];
    (r[2] > r[0] && r[3] > r[1]).then_some(r)
}

/// Monotone chain, come `geometry._hull`: punti (x, y), collineari tolti.
fn hull(mut pts: Vec<(i64, i64)>) -> Vec<(i64, i64)> {
    pts.sort_unstable();
    pts.dedup();
    if pts.len() < 3 {
        return pts;
    }
    let half = |seq: &mut dyn Iterator<Item = (i64, i64)>| {
        let mut out: Vec<(i64, i64)> = Vec::new();
        for p in seq {
            while out.len() >= 2 {
                let ((x0, y0), (x1, y1)) = (out[out.len() - 2], out[out.len() - 1]);
                if (x1 - x0) * (p.1 - y0) - (y1 - y0) * (p.0 - x0) > 0 {
                    break;
                }
                out.pop();
            }
            out.push(p);
        }
        out.pop();
        out
    };
    let mut h = half(&mut pts.iter().copied());
    h.extend(half(&mut pts.iter().rev().copied()));
    h
}

/// Riempie un poligono convesso come `ImageDraw.polygon` di Pillow: per ogni riga intera
/// le intersezioni coi lati in f32, poi da `round(x_min)` a `round(x_max)` compresi.
fn fill_convex(poly: &[(i64, i64)], h: usize, w: usize) -> Vec<bool> {
    let mut out = vec![false; h * w];
    let n = poly.len();
    let ymin = poly.iter().map(|p| p.1).min().unwrap_or(0).max(0);
    let ymax = poly.iter().map(|p| p.1).max().unwrap_or(-1).min(h as i64 - 1);
    for y in ymin..=ymax {
        let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
        for i in 0..n {
            let (a, b) = (poly[i], poly[(i + 1) % n]);
            let (ey0, ey1) = (a.1.min(b.1), a.1.max(b.1));
            if y < ey0 || y > ey1 {
                continue;
            }
            if a.1 == b.1 {
                lo = lo.min(a.0.min(b.0) as f32);
                hi = hi.max(a.0.max(b.0) as f32);
                continue;
            }
            let dx = (b.0 - a.0) as f32 / (b.1 - a.1) as f32;
            let x = (y - a.1) as f32 * dx + a.0 as f32;
            lo = lo.min(x);
            hi = hi.max(x);
        }
        if lo > hi {
            continue;
        }
        // ROUND_UP / ROUND_DOWN di draw.c
        let x0 = ((lo + 0.5).floor() as i64).max(0);
        let x1 = ((hi - 0.5).ceil() as i64).min(w as i64 - 1);
        for x in x0..=x1 {
            out[y as usize * w + x as usize] = true;
        }
    }
    out
}

/// Scafo convesso di una maschera `h`×`w` per righe (vedi `geometry.convex_hull_mask`).
pub fn convex_hull_mask(mask: &[bool], h: usize, w: usize) -> Vec<bool> {
    let mut pts = Vec::new();
    for y in 0..h {
        let row = &mask[y * w..(y + 1) * w];
        if let (Some(a), Some(b)) = (row.iter().position(|&v| v), row.iter().rposition(|&v| v)) {
            pts.push((a as i64, y as i64));
            pts.push((b as i64, y as i64));
        }
    }
    if pts.is_empty() {
        return mask.to_vec();
    }
    let poly = hull(pts);
    if poly.len() < 3 {
        return mask.to_vec();
    }
    fill_convex(&poly, h, w)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_partizionano_l_immagine() {
        let t = tiles((4096, 3072));
        assert_eq!(t.len(), 20);
        assert_eq!(t[0].crop_box, [0, 0, 1024, 1024]);
        assert_eq!(t[19].crop_box, [3072, 2048, 4096, 3072]);
        let area: i64 = t.iter().map(|t| area(t.core_box)).sum();
        assert_eq!(area, 4096 * 3072);
    }

    #[test]
    fn piccola_un_tile_solo() {
        let t = tiles((800, 600));
        assert_eq!(t.len(), 1);
        assert_eq!(t[0].crop_box, [0, 0, 800, 600]);
    }
}
