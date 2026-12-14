//! Ingresso e uscita di SAM 3, come `Sam3Processor` di transformers e `upscale_mask`.
//!
//! Il resize è quello di torch su uint8 (`interpolate(..., antialias=True)`, kernel di
//! Pillow-SIMD): pesi del filtro triangolare in f64, poi interi a 16 bit con una
//! precisione scelta sul peso massimo, prima l'asse x poi l'asse y, intermedio in uint8.

use crate::types::Error;
use image::RgbImage;
use std::path::Path;
use tokenizers::Tokenizer;

pub const SIDE: usize = 1008;
pub const TOKENS: usize = 32;

/// Il frame di `geometry.load_image`: niente rotazione EXIF. I JPEG con libjpeg-turbo,
/// come Pillow: zune-jpeg di `image` ne differisce sul 5% dei pixel, fino a 4 livelli.
pub fn load_rgb(path: &Path) -> Result<RgbImage, Error> {
    let ext = path.extension().and_then(|e| e.to_str()).map(str::to_lowercase);
    if matches!(ext.as_deref(), Some("jpg" | "jpeg")) {
        return Ok(turbojpeg::decompress_image(&std::fs::read(path)?)?);
    }
    Ok(image::open(path)?.to_rgb8())
}

/// La porzione `[x0, y0, x1, y1)` dell'immagine, come `Image.crop`.
pub fn crop(img: &RgbImage, [x0, y0, x1, y1]: [i64; 4]) -> RgbImage {
    image::imageops::crop_imm(img, x0 as u32, y0 as u32, (x1 - x0) as u32, (y1 - y0) as u32).to_image()
}

struct Taps {
    start: Vec<usize>,
    weights: Vec<Vec<i32>>,
    precision: u32,
}

fn taps(input: usize, output: usize) -> Taps {
    let scale = input as f64 / output as f64;
    let (support, invscale) = if scale >= 1.0 { (scale, 1.0 / scale) } else { (1.0, 1.0) };
    let tri = |x: f64| if x.abs() < 1.0 { 1.0 - x.abs() } else { 0.0 };
    let mut start = Vec::with_capacity(output);
    let mut float: Vec<Vec<f64>> = Vec::with_capacity(output);
    let mut w_max = 0.0f64;
    for i in 0..output {
        let center = scale * (i as f64 + 0.5);
        let xmin = ((center - support + 0.5) as i64).max(0);
        let xsize = ((center + support + 0.5) as i64).min(input as i64) - xmin;
        let mut ws: Vec<f64> = (0..xsize).map(|j| tri((j as f64 + xmin as f64 - center + 0.5) * invscale)).collect();
        let total: f64 = ws.iter().sum();
        if total != 0.0 {
            for w in &mut ws {
                *w /= total;
                w_max = w_max.max(*w);
            }
        }
        start.push(xmin as usize);
        float.push(ws);
    }
    let mut precision = 0;
    while precision < 22 {
        if (0.5 + w_max * f64::from(1u32 << (precision + 1))) as i32 >= 1 << 15 {
            break;
        }
        precision += 1;
    }
    let one = f64::from(1u32 << precision);
    let weights = float
        .iter()
        .map(|ws| ws.iter().map(|w| { let v = w * one; if v < 0.0 { (-0.5 + v) as i32 } else { (0.5 + v) as i32 } }).collect())
        .collect();
    Taps { start, weights, precision }
}

fn convolve(t: &Taps, read: impl Fn(usize) -> i32) -> Vec<u8> {
    let init = 1i32 << (t.precision - 1);
    t.start
        .iter()
        .zip(&t.weights)
        .map(|(&s, ws)| {
            let acc = ws.iter().enumerate().fold(init, |a, (j, &w)| a + read(s + j) * w);
            (acc >> t.precision).clamp(0, 255) as u8
        })
        .collect()
}

/// Resize RGB interleaved `w×h` → `ow×oh`, bilineare con antialias.
fn resize_aa(src: &[u8], w: usize, h: usize, ow: usize, oh: usize) -> Vec<u8> {
    let mut horiz = src.to_vec();
    if ow != w {
        let tx = taps(w, ow);
        horiz = vec![0; h * ow * 3];
        for y in 0..h {
            for c in 0..3 {
                let row = convolve(&tx, |x| i32::from(src[(y * w + x) * 3 + c]));
                for (x, v) in row.into_iter().enumerate() {
                    horiz[(y * ow + x) * 3 + c] = v;
                }
            }
        }
    }
    if oh == h {
        return horiz;
    }
    let ty = taps(h, oh);
    let mut out = vec![0; oh * ow * 3];
    for x in 0..ow {
        for c in 0..3 {
            let col = convolve(&ty, |y| i32::from(horiz[(y * ow + x) * 3 + c]));
            for (y, v) in col.into_iter().enumerate() {
                out[(y * ow + x) * 3 + c] = v;
            }
        }
    }
    out
}

/// `pixel_values` [1,3,1008,1008]: resize, poi `(x − 127.5) / 127.5` in f32 (rescale e
/// normalize fusi come in transformers: media e deviazione 0.5·255).
pub fn pixel_values(img: &RgbImage) -> Vec<f32> {
    let (w, h) = (img.width() as usize, img.height() as usize);
    let rgb = resize_aa(img.as_raw(), w, h, SIDE, SIDE);
    let mut out = vec![0f32; 3 * SIDE * SIDE];
    for (i, px) in rgb.chunks_exact(3).enumerate() {
        for c in 0..3 {
            out[c * SIDE * SIDE + i] = (f32::from(px[c]) - 127.5) / 127.5;
        }
    }
    out
}

/// Il tokenizer CLIP del bundle, `padding="max_length", max_length=32`.
pub struct Tokens(Tokenizer);

impl Tokens {
    pub fn load(path: &Path) -> Result<Self, Error> {
        Ok(Self(Tokenizer::from_file(path).map_err(|e| e.to_string())?))
    }

    /// (`input_ids`, `attention_mask`) a 32 posizioni, il pad è `<|endoftext|>`.
    pub fn encode(&self, text: &str) -> Result<(Vec<i64>, Vec<i64>), Error> {
        let enc = self.0.encode(text, true).map_err(|e| e.to_string())?;
        let ids = enc.get_ids();
        if ids.len() > TOKENS {
            return Err(format!("'{text}': {} tokens, the model accepts {TOKENS}", ids.len()).into());
        }
        let pad = *ids.last().expect("almeno bos ed eos");
        let mut out: Vec<i64> = ids.iter().map(|&i| i64::from(i)).collect();
        let mut mask = vec![1; out.len()];
        out.resize(TOKENS, i64::from(pad));
        mask.resize(TOKENS, 0);
        Ok((out, mask))
    }
}

/// `xexpf` di Sleef (u10), la exp vettoriale di torch su CPU: differisce dalla libm di
/// un ulp su ~20% dei logit, abbastanza da spostare pixel sulla soglia 0.5.
fn sleef_expf(d: f32) -> f32 {
    const R_LN2: f32 = std::f32::consts::LOG2_E;
    const L2U: f32 = 0.693_145_75;
    const L2L: f32 = 1.428_606_8e-6;
    let q = (d * R_LN2).round_ties_even() as i32;
    let s = (q as f32).mul_add(-L2U, d);
    let s = (q as f32).mul_add(-L2L, s);
    let mut u = 0.000_198_527_62_f32;
    for c in [0.001_393_043_6, 0.008_333_361, 0.041_666_485, 0.166_666_67, 0.5] {
        u = u.mul_add(s, c);
    }
    let u = 1.0 + (s * s).mul_add(u, s);
    let pow2 = |k: i32| f32::from_bits(((k + 127) as u32) << 23);
    let u = u * pow2(q >> 1) * pow2(q - (q >> 1));
    if d < -104.0 {
        0.0
    } else if d > 104.0 {
        f32::INFINITY
    } else {
        u
    }
}

/// La parte di `upscale_mask` che può essere accesa: `mask` `w×h` per righe con
/// l'angolo in `(x, y)` della maschera intera; fuori è tutto spento.
pub struct Window {
    pub mask: Vec<bool>,
    pub w: usize,
    pub h: usize,
    pub x: usize,
    pub y: usize,
}

/// Soglia delle celle che contano. Ogni pixel è una media pesata di quattro celle con
/// pesi ≥ 0 che sommano a 1 (più qualche ulp): se tutte e quattro valgono ≤ 0.49, il
/// pixel resta sotto 0.5 anche con gli arrotondamenti.
const LIVE: f32 = 0.49;

/// `upscale_mask` calcolata solo nel rettangolo dei pixel che leggono almeno una cella
/// sopra `LIVE`: stesso risultato, bit per bit.
pub fn upscale_window(logits: &[f32], n: usize, w: usize, h: usize) -> Window {
    let p: Vec<f32> = logits.iter().map(|&x| 1.0 / (1.0 + sleef_expf(-x))).collect();
    let live = |i: usize| p[i] > LIVE;
    let rows: Vec<usize> = (0..n).filter(|&r| (0..n).any(|c| live(r * n + c))).collect();
    let cols: Vec<usize> = (0..n).filter(|&c| (0..n).any(|r| live(r * n + c))).collect();
    let (Some((&r0, &r1)), Some((&c0, &c1))) = (rows.first().zip(rows.last()), cols.first().zip(cols.last()))
    else {
        return Window { mask: vec![], w: 0, h: 0, x: 0, y: 0 };
    };
    let axis = |out: usize| -> Vec<(usize, usize, f32, f32)> {
        let scale = n as f32 / out as f32;
        (0..out)
            .map(|d| {
                let src = (scale * (d as f32 + 0.5) - 0.5).max(0.0);
                let i0 = src as usize;
                let l1 = (src - i0 as f32).min(1.0);
                let i1 = i0 + usize::from(i0 < n - 1);
                (i0, i1, 1.0 - l1, l1)
            })
            .collect()
    };
    // i0 e i1 crescono con la coordinata: i pixel che toccano [lo, hi] sono contigui
    let span = |a: &[(usize, usize, f32, f32)], lo: usize, hi: usize| {
        let s = a.iter().position(|&(i0, i1, ..)| i1 >= lo && i0 <= hi).unwrap_or(a.len());
        let e = a.iter().rposition(|&(i0, i1, ..)| i1 >= lo && i0 <= hi).map_or(s, |e| e + 1);
        s..e
    };
    let (xs, ys) = (axis(w), axis(h));
    let (xr, yr) = (span(&xs, c0, c1), span(&ys, r0, r1));
    let mut mask = Vec::with_capacity(xr.len() * yr.len());
    for &(y0, y1, wy0, wy1) in &ys[yr.clone()] {
        let (r0, r1) = (&p[y0 * n..(y0 + 1) * n], &p[y1 * n..(y1 + 1) * n]);
        for &(x0, x1, wx0, wx1) in &xs[xr.clone()] {
            // `t0 * w0 + t1 * w1` di `InterpolateNonSeparable`, che GCC contrae in
            // `fma(t0, w0, t1 * w1)`: verificato valore per valore contro torch 2.13 AVX512
            let t0 = r0[x0].mul_add(wx0, r0[x1] * wx1);
            let t1 = r1[x0].mul_add(wx0, r1[x1] * wx1);
            mask.push(t0.mul_add(wy0, t1 * wy1) > 0.5);
        }
    }
    Window { mask, w: xr.len(), h: yr.len(), x: xr.start, y: yr.start }
}

/// Maschera bool row-major `w×h` dai logit `n×n`: sigmoid vettoriale di torch
/// (`1 / (1 + exp(-x))` con exp di Sleef), bilineare `align_corners=False` in f32,
/// poi `> 0.5`.
pub fn upscale_mask(logits: &[f32], n: usize, w: usize, h: usize) -> Vec<bool> {
    let win = upscale_window(logits, n, w, h);
    let mut out = vec![false; w * h];
    for (r, row) in win.mask.chunks_exact(win.w.max(1)).enumerate() {
        let at = (win.y + r) * w + win.x;
        out[at..at + win.w].copy_from_slice(row);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn immagine_costante_resta_costante() {
        for (w, h) in [(1024, 1024), (4096, 3072), (700, 500)] {
            let src = vec![77u8; w * h * 3];
            assert!(resize_aa(&src, w, h, SIDE, SIDE).iter().all(|&v| v == 77), "{w}×{h}");
        }
    }

    #[test]
    fn pesi_interi_sommano_a_uno() {
        let t = taps(4096, 1008);
        for ws in &t.weights {
            let s: i32 = ws.iter().sum();
            assert!((s - (1 << t.precision)).abs() <= ws.len() as i32);
        }
    }

    /// `upscale_mask` di prima, su tutta la tela.
    fn upscale_full(logits: &[f32], n: usize, w: usize, h: usize) -> Vec<bool> {
        let p: Vec<f32> = logits.iter().map(|&x| 1.0 / (1.0 + sleef_expf(-x))).collect();
        let axis = |out: usize| -> Vec<(usize, usize, f32, f32)> {
            let scale = n as f32 / out as f32;
            (0..out)
                .map(|d| {
                    let src = (scale * (d as f32 + 0.5) - 0.5).max(0.0);
                    let i0 = src as usize;
                    let l1 = (src - i0 as f32).min(1.0);
                    (i0, i0 + usize::from(i0 < n - 1), 1.0 - l1, l1)
                })
                .collect()
        };
        let (xs, ys) = (axis(w), axis(h));
        let mut out = vec![false; w * h];
        for (y, &(y0, y1, wy0, wy1)) in ys.iter().enumerate() {
            for (x, &(x0, x1, wx0, wx1)) in xs.iter().enumerate() {
                let t0 = p[y0 * n + x0].mul_add(wx0, p[y0 * n + x1] * wx1);
                let t1 = p[y1 * n + x0].mul_add(wx0, p[y1 * n + x1] * wx1);
                out[y * w + x] = t0.mul_add(wy0, t1 * wy1) > 0.5;
            }
        }
        out
    }

    #[test]
    fn finestra_uguale_alla_tela_intera() {
        let n = 288;
        let mut seed = 7u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (seed >> 40) as f32 / (1u64 << 24) as f32
        };
        for case in 0..40 {
            // blob in un rettangolo a caso, bordi attorno a 0 (p ≈ 0.5), sfondo negativo
            let (cx, cy) = ((rnd() * n as f32) as usize, (rnd() * n as f32) as usize);
            let (rx, ry) = (1 + (rnd() * 60.0) as usize, 1 + (rnd() * 60.0) as usize);
            let logits: Vec<f32> = (0..n * n)
                .map(|i| {
                    let (r, c): (usize, usize) = (i / n, i % n);
                    let inside = r.abs_diff(cy) <= ry && c.abs_diff(cx) <= rx;
                    match case % 4 {
                        0 => if inside { 4.0 * rnd() - 1.0 } else { -6.0 * rnd() - 0.05 },
                        1 => if inside { 0.02 * rnd() - 0.01 } else { -0.05 },
                        2 => -6.0 * rnd(),
                        _ => 8.0 * rnd() - 4.0,
                    }
                })
                .collect();
            for (w, h) in [(4096, 3072), (1365, 1024), (700, 501), (288, 288), (200, 150)] {
                assert!(upscale_mask(&logits, n, w, h) == upscale_full(&logits, n, w, h), "caso {case}, {w}×{h}");
            }
        }
    }

    #[test]
    fn maschera_dei_logit_costanti() {
        let on = vec![3.0f32; 288 * 288];
        assert!(upscale_mask(&on, 288, 1024, 768).iter().all(|&b| b));
        let off = vec![-3.0f32; 288 * 288];
        assert!(!upscale_mask(&off, 288, 1024, 768).iter().any(|&b| b));
    }
}
