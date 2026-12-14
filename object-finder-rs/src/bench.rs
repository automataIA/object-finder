//! `bench`: l'inventario di `find` contro le label fatte a mano (`data/labels`), come il
//! vecchio `eval/metrics.py`. Matching greedy 1-a-1 sul miglior IoU dei box (≥ 0.5); le
//! istanze GT con flag `ignore` escono da tutto. Le foto si sommano (micro-media): un
//! oggetto pesa uguale in ogni foto.

use crate::geometry::box_iou;
use crate::types::{BoxI, Error};
use serde::Deserialize;
use std::path::Path;

const IOU_MATCH: f64 = 0.5;
/// Fasce d'area del box GT, in pixel².
const BANDS: [(&str, i64, i64); 4] =
    [("tiny", 0, 32 * 32), ("small", 32 * 32, 96 * 96), ("medium", 96 * 96, 256 * 256), ("large", 256 * 256, i64::MAX)];

#[derive(Deserialize)]
struct Gt {
    label: String,
    #[serde(rename = "box")]
    bbox: BoxI,
    #[serde(default)]
    flags: Vec<String>,
}

#[derive(Deserialize)]
struct Pred {
    #[serde(rename = "box")]
    bbox: BoxI,
    display_label: Option<String>,
    #[serde(default)]
    candidate_labels: Vec<String>,
    #[serde(default)]
    parent_id: Option<usize>,
}

#[derive(Deserialize)]
struct File<T> {
    image: String,
    instances: Vec<T>,
}

#[derive(Default, Clone, Copy)]
struct Counts {
    n_pred: usize,
    n_gt: usize,
    tp: usize,
    label_ok: usize,
    /// per fascia: (GT trovati, GT totali)
    band: [(usize, usize); 4],
}

impl Counts {
    fn add(&mut self, o: &Counts) {
        self.n_pred += o.n_pred;
        self.n_gt += o.n_gt;
        self.tp += o.tp;
        self.label_ok += o.label_ok;
        for (a, b) in self.band.iter_mut().zip(o.band) {
            a.0 += b.0;
            a.1 += b.1;
        }
    }

    fn ratio(a: usize, b: usize) -> f64 {
        if b == 0 { 0.0 } else { a as f64 / b as f64 }
    }

    fn precision(&self) -> f64 {
        Self::ratio(self.tp, self.n_pred)
    }

    fn recall(&self) -> f64 {
        Self::ratio(self.tp, self.n_gt)
    }

    fn f1(&self) -> f64 {
        Self::ratio(2 * self.tp, self.n_pred + self.n_gt)
    }

    fn line(&self) -> String {
        let bands: Vec<String> = BANDS
            .iter()
            .zip(self.band)
            .filter(|(_, (_, tot))| *tot > 0)
            .map(|((name, ..), (hit, tot))| format!("{name} {hit}/{tot}"))
            .collect();
        format!(
            "P {:.3}  R {:.3}  F1 {:.3}  label acc {:.3}  (pred {}, GT {}, TP {})  recall: {}",
            self.precision(),
            self.recall(),
            self.f1(),
            Self::ratio(self.label_ok, self.tp),
            self.n_pred,
            self.n_gt,
            self.tp,
            bands.join(", ")
        )
    }
}

/// Coppie (predizione, GT): greedy sul miglior IoU, ognuna usata al più una volta.
fn matches(preds: &[BoxI], gts: &[BoxI]) -> Vec<(usize, usize)> {
    let mut pairs: Vec<(f64, usize, usize)> = Vec::new();
    for (pi, p) in preds.iter().enumerate() {
        for (gi, g) in gts.iter().enumerate() {
            let iou = box_iou(*p, *g);
            if iou >= IOU_MATCH {
                pairs.push((iou, pi, gi));
            }
        }
    }
    // a parità di IoU, come `sorted(reverse=True)` in Python: indici più alti prima
    pairs.sort_by(|a, b| b.partial_cmp(a).expect("IoU non è NaN"));
    let (mut used_p, mut used_g) = (vec![false; preds.len()], vec![false; gts.len()]);
    let mut out = Vec::new();
    for (_, pi, gi) in pairs {
        if !used_p[pi] && !used_g[gi] {
            used_p[pi] = true;
            used_g[gi] = true;
            out.push((pi, gi));
        }
    }
    out
}

fn evaluate(preds: &[Pred], gts: &[Gt]) -> Counts {
    let gts: Vec<&Gt> = gts.iter().filter(|g| !g.flags.iter().any(|f| f == "ignore")).collect();
    let pb: Vec<BoxI> = preds.iter().map(|p| p.bbox).collect();
    let gb: Vec<BoxI> = gts.iter().map(|g| g.bbox).collect();
    let m = matches(&pb, &gb);
    let mut c = Counts { n_pred: preds.len(), n_gt: gts.len(), tp: m.len(), ..Counts::default() };
    c.label_ok = m
        .iter()
        .filter(|&&(pi, gi)| {
            let (p, g) = (&preds[pi], &gts[gi]);
            p.display_label.as_deref() == Some(g.label.as_str()) || p.candidate_labels.contains(&g.label)
        })
        .count();
    let mut hit = vec![false; gts.len()];
    for &(_, gi) in &m {
        hit[gi] = true;
    }
    for (gi, g) in gts.iter().enumerate() {
        let b = g.bbox;
        let area = (b[2] - b[0]) * (b[3] - b[1]);
        let k = BANDS.iter().position(|&(_, lo, hi)| lo <= area && area < hi).expect("le fasce coprono tutto");
        c.band[k].1 += 1;
        c.band[k].0 += usize::from(hit[gi]);
    }
    c
}

fn read<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<File<T>, Error> {
    let s = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_str(&s).map_err(|e| format!("{}: {e}", path.display()).into())
}

/// Una riga per inventario, poi il totale. La GT di `foto.jpg` è `labels/foto.json`.
/// `top_level`: solo le predizioni senza genitore, per le GT piatte come D2S.
pub fn run(inventories: &[impl AsRef<Path>], labels: &Path, top_level: bool) -> Result<(), Error> {
    let mut total = Counts::default();
    for path in inventories {
        let mut pred: File<Pred> = read(path.as_ref())?;
        if top_level {
            pred.instances.retain(|p| p.parent_id.is_none());
        }
        let stem = Path::new(&pred.image).file_stem().and_then(|s| s.to_str()).ok_or("image name is not UTF-8")?;
        let gt: File<Gt> = read(&labels.join(format!("{stem}.json")))?;
        let c = evaluate(&pred.instances, &gt.instances);
        println!("{}: {}", path.as_ref().display(), c.line());
        total.add(&c);
    }
    if inventories.len() > 1 {
        println!("total ({} photos): {}", inventories.len(), total.line());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gt(label: &str, bbox: BoxI) -> Gt {
        Gt { label: label.into(), bbox, flags: vec![] }
    }

    fn pred(label: &str, bbox: BoxI) -> Pred {
        Pred { bbox, display_label: Some(label.into()), candidate_labels: vec![], parent_id: None }
    }

    #[test]
    fn duplicate_is_a_false_positive_not_a_hit() {
        // 2 GT, 2 predizioni sullo stesso oggetto: conteggio giusto, metrica no
        let gts = [gt("washer", [0, 0, 10, 10]), gt("washer", [100, 100, 110, 110])];
        let preds = [pred("washer", [0, 0, 10, 10]), pred("washer", [0, 0, 10, 11])];
        let c = evaluate(&preds, &gts);
        assert_eq!((c.tp, c.n_pred, c.n_gt), (1, 2, 2));
        assert!((c.f1() - 0.5).abs() < 1e-9);
    }

    #[test]
    fn greedy_takes_best_iou_first() {
        let gts = [gt("a", [0, 0, 10, 10]), gt("b", [5, 0, 15, 10])];
        // la prima predizione sta meglio su b che su a: deve andare a b, la seconda ad a
        let preds = [pred("b", [4, 0, 14, 10]), pred("a", [0, 0, 9, 10])];
        let c = evaluate(&preds, &gts);
        assert_eq!((c.tp, c.label_ok), (2, 2));
    }

    #[test]
    fn ignore_and_candidates() {
        let gts = [
            gt("cable", [0, 0, 100, 100]),
            Gt { label: "x".into(), bbox: [200, 200, 300, 300], flags: vec!["ignore".into()] },
        ];
        let preds = [Pred { bbox: [0, 0, 100, 100], display_label: Some("cord".into()), candidate_labels: vec!["cable".into()], parent_id: None }];
        let c = evaluate(&preds, &gts);
        assert_eq!((c.n_gt, c.tp, c.label_ok), (1, 1, 1));
        assert_eq!(c.band[2], (1, 1)); // 100² è "medium"
    }

    #[test]
    fn below_threshold_is_a_miss() {
        let c = evaluate(&[pred("a", [0, 0, 10, 10])], &[gt("a", [5, 5, 15, 15])]);
        assert_eq!(c.tp, 0);
        assert_eq!(c.f1(), 0.0);
    }
}
