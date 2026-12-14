//! Il pennarello: i tratti dell'utente e i punti che ne ricava SAM 3.

use crate::api::{Instance, Point};

#[derive(Clone, Debug, PartialEq)]
pub struct Stroke {
    /// aggiunge all'oggetto, o toglie
    pub on: bool,
    pub points: Vec<(f64, f64)>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Pen {
    /// l'oggetto di cui si rifà il contorno; `None`: ne nasce uno nuovo
    pub replace: Option<usize>,
    /// il tasto sinistro toglie invece di aggiungere
    pub erase: bool,
    pub strokes: Vec<Stroke>,
    pub preview: Option<Instance>,
}

/// Quanti punti in tutto per verso. Su `foto.jpg`, con punti dentro le 63 maschere della
/// pipeline, IoU mediana 0.84 con 1 punto, 0.91 con 4, 0.90 con 8, 0.73 con 16.
const POINTS: usize = 4;

pub fn prompt(strokes: &[Stroke]) -> Vec<Point> {
    let mut out = Vec::new();
    for on in [true, false] {
        let side: Vec<&Stroke> = strokes.iter().filter(|s| s.on == on).collect();
        let each = (POINTS / side.len().max(1)).max(1);
        for s in side {
            out.extend(spread(&s.points, each).into_iter().map(|(x, y)| Point { x, y, on }));
        }
    }
    out
}

/// `n` punti a distanza uguale lungo il tratto, lontani dalle estremità; uno solo se il
/// tratto è un clic.
fn spread(line: &[(f64, f64)], n: usize) -> Vec<(f64, f64)> {
    let long = |a: (f64, f64), b: (f64, f64)| (b.0 - a.0).hypot(b.1 - a.1);
    let total: f64 = line.windows(2).map(|w| long(w[0], w[1])).sum();
    if total == 0.0 {
        return line.first().copied().into_iter().collect();
    }
    let at = |target: f64| {
        let mut walked = 0.0;
        for w in line.windows(2) {
            let l = long(w[0], w[1]);
            if l > 0.0 && walked + l >= target {
                let k = (target - walked) / l;
                return (w[0].0 + (w[1].0 - w[0].0) * k, w[0].1 + (w[1].1 - w[0].1) * k);
            }
            walked += l;
        }
        line[line.len() - 1]
    };
    (0..n).map(|i| at(total * (i as f64 + 0.5) / n as f64)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stroke(on: bool, points: &[(f64, f64)]) -> Stroke {
        Stroke { on, points: points.into() }
    }

    #[test]
    fn quattro_punti_lungo_il_tratto() {
        let p = prompt(&[stroke(true, &[(0.0, 0.0), (80.0, 0.0)])]);
        assert_eq!(p.iter().map(|p| p.x).collect::<Vec<_>>(), [10.0, 30.0, 50.0, 70.0]);
        // ad angolo: le distanze sono lungo il tratto
        let p = prompt(&[stroke(true, &[(0.0, 0.0), (40.0, 0.0), (40.0, 40.0)])]);
        assert_eq!((p[2].x, p[2].y), (40.0, 10.0));
    }

    #[test]
    fn i_punti_si_dividono_fra_i_tratti() {
        let long = [(0.0, 0.0), (80.0, 0.0)];
        let p = prompt(&[stroke(true, &long), stroke(false, &[(5.0, 5.0)]), stroke(true, &long)]);
        assert_eq!(p.iter().filter(|p| p.on).count(), 4);
        assert_eq!(p.last(), Some(&Point { x: 5.0, y: 5.0, on: false }));
        assert_eq!(prompt(&vec![stroke(true, &long); 6]).len(), 6);
    }
}
