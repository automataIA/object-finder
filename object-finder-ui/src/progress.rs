//! Cosa sta facendo il programma, detto a chi aspetta, e stima del tempo che manca.

use crate::api::Status;

#[derive(Debug, PartialEq)]
pub struct Phase {
    pub title: String,
    /// cosa succede e perché ci vuole tempo
    pub about: String,
    /// a che punto è
    pub step: String,
}

pub fn phase(s: &Status) -> Phase {
    let say = |title: &str, about: &str, step: String| Phase { title: title.into(), about: about.into(), step };
    let step = |n: u8| match s.total {
        0 => format!("Step {n} of 3"),
        total => format!("Step {n} of 3: view {} of {total}", s.done),
    };
    let gb = |b: u64| b as f64 / 1e9;
    match s.phase.as_str() {
        "starting" => say("Checking your computer", "The graphics card has to be able to run the two models that find the objects.", String::new()),
        "download" => say(
            "Downloading the models",
            "This happens only the first time. They are saved on this computer, and after that no connection is needed.",
            format!("{:.1} of {:.1} GB", gb(s.done), gb(s.total)),
        ),
        "discovery" if s.total == 0 => say("Starting the first model", "It is being loaded into the graphics card.", step(1)),
        "discovery" => say(
            "Looking for what is in the photo",
            "The first model looks at the whole photo, then at one enlarged piece at a time, and notes which kinds of object it sees.",
            step(1),
        ),
        "segmentation" if s.total == 0 => say("Starting the second model", "It takes the place of the first one in the graphics card.", step(2)),
        "segmentation" => say(
            "Outlining each object",
            "The second model goes over the same pieces. For each kind it looks for every copy and traces its edge.",
            step(2),
        ),
        "reconcile" => say(
            "Removing the duplicates",
            "The pieces overlap, so some objects were found twice. The copies are joined, and what sits in a box is listed under it.",
            "Step 3 of 3".into(),
        ),
        "opening" => say("Opening the photo", "", String::new()),
        "error" => say("Something went wrong", s.error.as_deref().unwrap_or("Unknown error"), String::new()),
        _ => say("Ready", "", String::new()),
    }
}

/// "45 s", "1 min 05 s".
pub fn duration(seconds: f64) -> String {
    let s = seconds.round().max(1.0) as u64;
    if s < 60 { format!("{s} s") } else { format!("{} min {:02} s", s / 60, s % 60) }
}

/// Stima della fase corrente: secondi per passo misurati dal primo passo fatto, così il
/// caricamento del modello non entra nella media.
#[derive(Default)]
pub struct Estimate {
    phase: String,
    /// quando e a che passo è iniziata la misura; `None` finché la fase non fa un passo
    from: Option<(f64, u64)>,
    done: u64,
}

impl Estimate {
    /// Secondi che mancano alla fine della fase, al tempo `now` in secondi.
    pub fn left(&mut self, s: &Status, now: f64) -> Option<f64> {
        if s.phase != self.phase || s.done < self.done {
            *self = Self { phase: s.phase.clone(), ..Self::default() };
        }
        self.done = s.done;
        if self.from.is_none() && s.done > 0 {
            self.from = Some((now, s.done));
        }
        let (t, done) = self.from?;
        (s.done > done && s.done < s.total).then(|| (now - t) / (s.done - done) as f64 * (s.total - s.done) as f64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(phase: &str, done: u64, total: u64) -> Status {
        Status { phase: phase.into(), done, total, ..Status::default() }
    }

    #[test]
    fn testo_delle_fasi() {
        assert_eq!(phase(&at("discovery", 0, 0)).title, "Starting the first model");
        assert_eq!(phase(&at("segmentation", 9, 21)).step, "Step 2 of 3: view 9 of 21");
        assert_eq!(phase(&at("download", 1_250_000_000, 5_200_000_000)).step, "1.2 of 5.2 GB");
        let s = Status { error: Some("photo too dark".into()), ..at("error", 0, 0) };
        assert_eq!(phase(&s).about, "photo too dark");
    }

    #[test]
    fn durate() {
        assert_eq!(duration(0.2), "1 s");
        assert_eq!(duration(59.6), "1 min 00 s");
        assert_eq!(duration(84.0), "1 min 24 s");
    }

    #[test]
    fn stima_dal_primo_passo() {
        let mut e = Estimate::default();
        assert_eq!(e.left(&at("segmentation", 0, 21), 0.0), None);
        assert_eq!(e.left(&at("segmentation", 1, 21), 30.0), None); // 30 s di caricamento: fuori
        assert_eq!(e.left(&at("segmentation", 6, 21), 40.0), Some(30.0));
        assert_eq!(e.left(&at("segmentation", 21, 21), 70.0), None);
        // una fase nuova riparte da zero
        assert_eq!(e.left(&at("discovery", 3, 10), 80.0), None);
        assert_eq!(e.left(&at("discovery", 4, 10), 82.0), Some(12.0));
    }
}
