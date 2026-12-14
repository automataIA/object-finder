//! RLE COCO, gli stessi conti di `maskApi.c` di pycocotools: per colonne, primo run di
//! zeri, `counts` compresso nella stringa LEB128 a 5 bit con differenze a passo 2.
//!
//! Le maschere qui sono sempre a dimensione immagine: `h`, `w` uguali per tutte quelle
//! che si confrontano.

use serde::{Deserialize, Deserializer, Serialize, Serializer};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rle {
    pub h: u32,
    pub w: u32,
    pub counts: Vec<u32>,
}

impl Rle {
    /// `rleFrString`.
    pub fn from_coco(h: u32, w: u32, s: &str) -> Self {
        let b = s.as_bytes();
        let mut counts: Vec<u32> = Vec::with_capacity(b.len());
        let mut p = 0;
        while p < b.len() {
            let (mut x, mut k, mut more) = (0i64, 0, true);
            while more {
                let c = i64::from(b[p]) - 48;
                x |= (c & 0x1f) << (5 * k);
                more = c & 0x20 != 0;
                p += 1;
                k += 1;
                if !more && c & 0x10 != 0 {
                    x |= -1i64 << (5 * k);
                }
            }
            let m = counts.len();
            if m > 2 {
                x += i64::from(counts[m - 2]);
            }
            counts.push(x as u32);
        }
        Self { h, w, counts }
    }

    /// `rleToString`.
    pub fn to_coco(&self) -> String {
        let mut s = String::with_capacity(self.counts.len() * 2);
        for (i, &c) in self.counts.iter().enumerate() {
            let mut x = i64::from(c);
            if i > 2 {
                x -= i64::from(self.counts[i - 2]);
            }
            let mut more = true;
            while more {
                let mut c = (x & 0x1f) as u8;
                x >>= 5;
                more = if c & 0x10 != 0 { x != -1 } else { x != 0 };
                if more {
                    c |= 0x20;
                }
                s.push(char::from(c + 48));
            }
        }
        s
    }

    /// `rleEncode` di una maschera `h`×`w` in ordine per righe.
    pub fn encode(mask: &[bool], h: u32, w: u32) -> Self {
        let (h, w) = (h as usize, w as usize);
        debug_assert_eq!(mask.len(), h * w);
        let mut counts = Vec::new();
        let (mut prev, mut run) = (false, 0u32);
        for x in 0..w {
            for y in 0..h {
                let v = mask[y * w + x];
                if v != prev {
                    counts.push(run);
                    run = 0;
                    prev = v;
                }
                run += 1;
            }
        }
        counts.push(run);
        Self { h: h as u32, w: w as u32, counts }
    }

    /// `encode` della maschera `mw`×`mh` incollata in `(ox, oy)` su una tela `w`×`h`
    /// vuota, senza la tela (`geometry.encode_mask_at`). La maschera sta dentro la tela.
    pub fn encode_at(mask: &[bool], mw: usize, mh: usize, (ox, oy): (usize, usize), w: usize, h: usize) -> Self {
        debug_assert!(mask.len() == mw * mh && ox + mw <= w && oy + mh <= h);
        let mut counts = vec![0u32];
        let mut push = |ones: bool, n: usize| {
            if n == 0 {
                return;
            }
            if (counts.len() % 2 == 0) == ones {
                *counts.last_mut().expect("mai vuoto") += n as u32;
            } else {
                counts.push(n as u32);
            }
        };
        push(false, ox * h);
        for x in 0..mw {
            push(false, oy);
            for y in 0..mh {
                push(mask[y * mw + x], 1);
            }
            push(false, h - oy - mh);
        }
        push(false, (w - ox - mw) * h);
        Self { h: h as u32, w: w as u32, counts }
    }

    /// OR della maschera in `out` (`h`×`w` per righe).
    pub fn decode_into(&self, out: &mut [bool]) {
        let (h, w) = (self.h as usize, self.w as usize);
        let mut idx = 0usize;
        for (i, &c) in self.counts.iter().enumerate() {
            let c = c as usize;
            if i % 2 == 1 {
                for j in idx..idx + c {
                    out[(j % h) * w + j / h] = true;
                }
            }
            idx += c;
        }
    }

    pub fn area(&self) -> u64 {
        self.counts.iter().skip(1).step_by(2).map(|&c| u64::from(c)).sum()
    }

    /// `rleMerge` di due maschere.
    pub fn merge(&self, other: &Rle, intersect: bool) -> Rle {
        let (a, b) = (&self.counts, &other.counts);
        let mut cnts = Vec::with_capacity(a.len() + b.len());
        let (mut ca, mut cb) = (a[0], b[0]);
        let (mut v, mut va, mut vb) = (false, false, false);
        let (mut ia, mut ib, mut cc, mut ct) = (1usize, 1usize, 0u32, 1u32);
        while ct > 0 {
            let c = ca.min(cb);
            cc += c;
            ct = 0;
            ca -= c;
            if ca == 0 && ia < a.len() {
                ca = a[ia];
                ia += 1;
                va = !va;
            }
            ct += ca;
            cb -= c;
            if cb == 0 && ib < b.len() {
                cb = b[ib];
                ib += 1;
                vb = !vb;
            }
            ct += cb;
            let vp = v;
            v = if intersect { va && vb } else { va || vb };
            if v != vp || ct == 0 {
                cnts.push(cc);
                cc = 0;
            }
        }
        Rle { h: self.h, w: self.w, counts: cnts }
    }

    /// (intersezione, unione) in pixel, senza costruire la maschera: il ciclo di `rleIou`.
    pub fn inter_union(&self, other: &Rle) -> (u64, u64) {
        let (a, b) = (&self.counts, &other.counts);
        let (mut ca, mut cb) = (a[0], b[0]);
        let (mut va, mut vb) = (false, false);
        let (mut ia, mut ib, mut ct) = (1usize, 1usize, 1u32);
        let (mut i, mut u) = (0u64, 0u64);
        while ct > 0 {
            let c = ca.min(cb);
            if va || vb {
                u += u64::from(c);
                if va && vb {
                    i += u64::from(c);
                }
            }
            ct = 0;
            ca -= c;
            if ca == 0 && ia < a.len() {
                ca = a[ia];
                ia += 1;
                va = !va;
            }
            ct += ca;
            cb -= c;
            if cb == 0 && ib < b.len() {
                cb = b[ib];
                ib += 1;
                vb = !vb;
            }
            ct += cb;
        }
        (i, u)
    }

    pub fn iou(&self, other: &Rle) -> f64 {
        let (i, u) = self.inter_union(other);
        if i == 0 { 0.0 } else { i as f64 / u as f64 }
    }

    /// Intersezione / area della maschera più piccola.
    pub fn ios(&self, other: &Rle) -> f64 {
        let inter = self.inter_union(other).0 as f64;
        let smaller = self.area().min(other.area()) as f64;
        if smaller == 0.0 { 0.0 } else { inter / smaller }
    }

    /// Quanta parte di `self` cade dentro `other`.
    pub fn coverage(&self, other: &Rle) -> f64 {
        let area = self.area();
        if area == 0 {
            return 0.0;
        }
        self.inter_union(other).0 as f64 / area as f64
    }

    /// Rettangolo pieno, già ritagliato all'immagine; vuoto se degenere.
    pub fn from_box(b: [i64; 4], h: u32, w: u32) -> Rle {
        let [x0, y0, x1, y1] = b;
        if x1 <= x0 || y1 <= y0 {
            return Rle { h, w, counts: vec![h * w] };
        }
        let (x0, y0, x1, y1) = (x0 as u32, y0 as u32, x1 as u32, y1 as u32);
        // run alternati a partire dagli zeri; un run vuoto in mezzo fonde i vicini
        let mut counts = vec![x0 * h + y0];
        let mut push = |ones: bool, n: u32| {
            if counts.len() % 2 == usize::from(ones) {
                counts.push(n);
            } else {
                *counts.last_mut().expect("mai vuoto") += n;
            }
        };
        for x in x0..x1 {
            push(true, y1 - y0);
            let gap = if x + 1 < x1 { h - (y1 - y0) } else { h - y1 + (w - x1) * h };
            if gap > 0 {
                push(false, gap);
            }
        }
        Rle { h, w, counts }
    }
}

#[derive(Serialize, Deserialize)]
struct CocoJson {
    size: [u32; 2],
    counts: String,
}

impl Serialize for Rle {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        CocoJson { size: [self.h, self.w], counts: self.to_coco() }.serialize(s)
    }
}

impl<'de> Deserialize<'de> for Rle {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let j = CocoJson::deserialize(d)?;
        Ok(Rle::from_coco(j.size[0], j.size[1], &j.counts))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_at_uguale_alla_tela_incollata() {
        let (w, h) = (13usize, 11usize);
        for (mw, mh, ox, oy) in [(5, 4, 3, 2), (5, 4, 0, 0), (5, 4, 8, 7), (13, 11, 0, 0), (1, 11, 12, 0)] {
            let mask: Vec<bool> = (0..mw * mh).map(|i| (i * 7 + i / 3) % 5 < 2 || i == mw * mh - 1).collect();
            let mut canvas = vec![false; w * h];
            for y in 0..mh {
                for x in 0..mw {
                    canvas[(oy + y) * w + ox + x] = mask[y * mw + x];
                }
            }
            let want = Rle::encode(&canvas, h as u32, w as u32);
            assert_eq!(Rle::encode_at(&mask, mw, mh, (ox, oy), w, h).counts, want.counts, "{mw}×{mh}@{ox},{oy}");
        }
    }

    fn rect(h: u32, w: u32, b: [usize; 4]) -> Vec<bool> {
        let mut m = vec![false; (h * w) as usize];
        for y in b[1]..b[3] {
            for x in b[0]..b[2] {
                m[y * w as usize + x] = true;
            }
        }
        m
    }

    #[test]
    fn stringa_andata_e_ritorno() {
        let m = rect(7, 5, [1, 2, 4, 6]);
        let r = Rle::encode(&m, 7, 5);
        assert_eq!(Rle::from_coco(7, 5, &r.to_coco()), r);
        let mut back = vec![false; 35];
        r.decode_into(&mut back);
        assert_eq!(back, m);
    }

    #[test]
    fn box_uguale_al_rettangolo_codificato() {
        for b in [[0, 0, 5, 7], [1, 2, 4, 6], [0, 3, 5, 7], [4, 0, 5, 1], [2, 2, 2, 5], [1, 0, 4, 7]] {
            let m = rect(7, 5, b.map(|v| v as usize));
            assert_eq!(Rle::from_box(b, 7, 5), Rle::encode(&m, 7, 5), "{b:?}");
        }
    }

    #[test]
    fn merge_e_aree() {
        let a = Rle::encode(&rect(6, 6, [0, 0, 4, 4]), 6, 6);
        let b = Rle::encode(&rect(6, 6, [2, 2, 6, 6]), 6, 6);
        assert_eq!(a.merge(&b, true), Rle::encode(&rect(6, 6, [2, 2, 4, 4]), 6, 6));
        assert_eq!(a.merge(&b, false).area(), 28);
        assert_eq!(a.inter_union(&b), (4, 28));
        assert!((a.ios(&b) - 0.25).abs() < 1e-12);
    }
}
