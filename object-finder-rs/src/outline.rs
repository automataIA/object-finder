//! Dalla maschera al contorno che si vede sulla pagina: un path SVG in pixel della foto,
//! lisciato e con pochi punti. La maschera vera non cambia.

use crate::rle::Rle;
use std::fmt::Write as _;

/// Celle sul lato lungo della foto, per campionare le maschere.
const CELLS: usize = 1024;
/// Passate di lisciatura: tolgono i gradini della maschera, non gli angoli degli oggetti.
const SMOOTH: usize = 20;
/// Quanto può spostarsi il contorno quando si tolgono i punti, in celle.
const SLACK: f64 = 0.3;
/// Isole e buchi più piccoli sono rumore: celle, e quota del pezzo più grande.
const SPECK: (f64, f64) = (12.0, 0.004);

type Loop = Vec<(f64, f64)>;

/// Il path e il suo box `[x0, y0, x1, y1]`. I buchi girano al contrario del bordo esterno.
pub fn outline(rle: &Rle, buf: &mut Vec<bool>) -> (String, [f64; 4]) {
    let (w, h) = (rle.w as usize, rle.h as usize);
    let cell = w.max(h).div_ceil(CELLS).max(1);
    let mut loops = trace(rle, cell, buf);
    let size = |l: &Loop| area(l).abs();
    let biggest = loops.iter().map(size).fold(0.0, f64::max);
    let floor = SPECK.0.max(biggest * SPECK.1);
    loops.retain(|l| size(l) >= floor || size(l) == biggest);

    let (mut d, mut b) = (String::new(), [w as f64, h as f64, 0.0, 0.0]);
    for l in &loops {
        let mut sep = 'M';
        for (x, y) in simplify(&smooth(l)) {
            let x = (x * cell as f64 * 10.0).round().clamp(0.0, w as f64 * 10.0) / 10.0;
            let y = (y * cell as f64 * 10.0).round().clamp(0.0, h as f64 * 10.0) / 10.0;
            b = [b[0].min(x), b[1].min(y), b[2].max(x), b[3].max(y)];
            let _ = write!(d, "{sep}{x} {y}");
            sep = ' ';
        }
        d.push('z');
    }
    (d, b)
}

/// I bordi della maschera campionata al centro di celle `cell`×`cell`, come metà dei lati
/// di cella, in unità di cella.
fn trace(rle: &Rle, cell: usize, buf: &mut Vec<bool>) -> Vec<Loop> {
    let (w, h) = (rle.w as usize, rle.h as usize);
    buf.clear();
    buf.resize(w * h, false);
    rle.decode_into(buf);
    let (cw, ch) = (w.div_ceil(cell), h.div_ceil(cell));
    let on = |x: usize, y: usize| {
        x < cw && y < ch && buf[(y * cell + cell / 2).min(h - 1) * w + (x * cell + cell / 2).min(w - 1)]
    };
    // per ogni vertice, i lati che ne partono con la maschera a destra: bit 0..4 = → ↓ ← ↑
    let side = cw + 1;
    let mut out = vec![0u8; side * (ch + 1)];
    for y in 0..ch {
        for x in (0..cw).filter(|&x| on(x, y)) {
            let v = y * side + x;
            let neighbours = [(y > 0 && on(x, y - 1), v), (on(x + 1, y), v + 1), (on(x, y + 1), v + side + 1), (x > 0 && on(x - 1, y), v + side)];
            for (dir, (full, from)) in neighbours.into_iter().enumerate() {
                out[from] |= u8::from(!full) << dir;
            }
        }
    }
    let mut loops = Vec::new();
    for start in 0..out.len() {
        while out[start] != 0 {
            let (mut v, mut dir, mut l) = (start, out[start].trailing_zeros() as usize, Loop::new());
            while out[v] >> dir & 1 == 1 {
                out[v] &= !(1 << dir);
                let (dx, dy) = [(0.5, 0.0), (0.0, 0.5), (-0.5, 0.0), (0.0, -0.5)][dir];
                l.push(((v % side) as f64 + dx, (v / side) as f64 + dy));
                v = [v + 1, v + side, v.wrapping_sub(1), v.wrapping_sub(side)][dir];
                // a destra prima di tutto: due celle che si toccano per uno spigolo restano staccate
                dir = [1, 0, 3].map(|t| (dir + t) % 4).into_iter().find(|&t| out[v] >> t & 1 == 1).unwrap_or(dir);
            }
            loops.push(l);
        }
    }
    loops
}

fn area(l: &Loop) -> f64 {
    (0..l.len()).map(|i| (l[i], l[(i + 1) % l.len()])).map(|(a, b)| a.0 * b.1 - b.0 * a.1).sum::<f64>() / 2.0
}

/// Taubin: a ogni passata i punti vanno verso la media dei vicini e poi un po' di più
/// indietro, così spariscono i gradini ma un oggetto sottile non si assottiglia.
fn smooth(l: &Loop) -> Loop {
    let (mut l, n) = (l.clone(), l.len());
    for k in [0.5, -0.53].into_iter().cycle().take(2 * SMOOTH) {
        l = (0..n)
            .map(|i| {
                let (a, p, b) = (l[(i + n - 1) % n], l[i], l[(i + 1) % n]);
                (p.0 + k * ((a.0 + b.0) / 2.0 - p.0), p.1 + k * ((a.1 + b.1) / 2.0 - p.1))
            })
            .collect();
    }
    l
}

/// Douglas-Peucker su un contorno chiuso, diviso nel punto più lontano dal primo.
fn simplify(l: &Loop) -> Loop {
    let far = (0..l.len()).max_by(|&a, &b| dist(l[a], l[0]).total_cmp(&dist(l[b], l[0]))).unwrap_or(0);
    let closed: Loop = l.iter().chain(l.first()).copied().collect();
    let mut out = Vec::new();
    thin(&closed[..=far], &mut out);
    thin(&closed[far..], &mut out);
    out
}

fn dist(a: (f64, f64), b: (f64, f64)) -> f64 {
    (a.0 - b.0).hypot(a.1 - b.1)
}

/// I punti da tenere della linea, senza l'ultimo.
fn thin(l: &[(f64, f64)], out: &mut Loop) {
    let Some((&b, &a)) = l.last().zip(l.first()) else { return };
    if l.len() < 2 {
        return;
    }
    let long = dist(a, b);
    let off = |p: (f64, f64)| {
        if long == 0.0 { dist(p, a) } else { ((b.0 - a.0) * (p.1 - a.1) - (b.1 - a.1) * (p.0 - a.0)).abs() / long }
    };
    match (1..l.len() - 1).max_by(|&i, &j| off(l[i]).total_cmp(&off(l[j]))) {
        Some(i) if off(l[i]) > SLACK => {
            thin(&l[..=i], out);
            thin(&l[i..], out);
        }
        _ => out.push(a),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rle(w: usize, h: usize, on: impl Fn(usize, usize) -> bool) -> Rle {
        let m: Vec<bool> = (0..w * h).map(|i| on(i % w, i / w)).collect();
        Rle::encode(&m, h as u32, w as u32)
    }

    fn loops(m: &Rle) -> Vec<Loop> {
        trace(m, 1, &mut Vec::new())
    }

    #[test]
    fn bordi_buchi_e_spigoli() {
        let l = loops(&rle(4, 3, |x, y| (x, y) == (1, 1)));
        assert_eq!(l, [vec![(1.5, 1.0), (2.0, 1.5), (1.5, 2.0), (1.0, 1.5)]]);
        // il buco gira al contrario
        let l = loops(&rle(3, 3, |x, y| (x, y) != (1, 1)));
        assert!(l.len() == 2 && area(&l[0]) * area(&l[1]) < 0.0);
        // due celle in diagonale restano staccate
        assert_eq!(loops(&rle(2, 2, |x, y| x == y)).len(), 2);
    }

    #[test]
    fn un_rettangolo_resta_un_rettangolo() {
        let (d, b) = outline(&rle(100, 80, |x, y| (20..60).contains(&x) && (10..50).contains(&y)), &mut Vec::new());
        assert!(d.split(' ').count() <= 24, "{d}");
        for (got, want) in b.into_iter().zip([20.0, 10.0, 60.0, 50.0]) {
            assert!((got - want).abs() < 0.6, "{b:?}");
        }
    }

    #[test]
    fn una_linea_sottile_non_sparisce() {
        // diagonale larga 3 celle
        let m = rle(200, 200, |x, y| (20..180).contains(&x) && x.abs_diff(y) <= 1);
        let l = smooth(&loops(&m)[0]);
        assert!((area(&l) / m.area() as f64 - 1.0).abs() < 0.1, "{} {}", area(&l), m.area());
    }

    #[test]
    fn via_il_rumore_ma_non_l_oggetto() {
        let m = rle(100, 100, |x, y| (10..60).contains(&x) && (10..60).contains(&y) || (x, y) == (80, 80));
        assert_eq!(outline(&m, &mut Vec::new()).0.matches('z').count(), 1);
        // da solo, anche un puntino è l'oggetto
        assert_eq!(outline(&rle(100, 100, |x, y| (x, y) == (80, 80)), &mut Vec::new()).0.matches('z').count(), 1);
        assert_eq!(outline(&rle(9, 9, |_, _| false), &mut Vec::new()).0, "");
    }
}
