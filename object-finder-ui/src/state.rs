//! Lo stato della pagina e le azioni dell'utente. I componenti lo leggono dal contesto.

use crate::api::{self, Edit, Instance, Status};
use crate::inventory::{self, Item};
use crate::pen::{Pen, Stroke, prompt};
use crate::stage::View;
use leptos::prelude::*;
use leptos::task::spawn_local;

/// La foto aperta. `run` è il suo id nello storico.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shown {
    pub run: u64,
    pub width: f64,
    pub height: f64,
}

#[derive(Clone, Copy)]
pub struct Ui {
    pub status: RwSignal<Status>,
    pub shown: RwSignal<Option<Shown>>,
    /// si vede lo storico, anche se una foto è aperta
    pub home: RwSignal<bool>,
    /// l'anteprima della foto in lavorazione, URL del file scelto
    pub sent: RwSignal<Option<String>>,
    pub items: RwSignal<Vec<Item>>,
    past: RwSignal<Vec<Vec<Item>>>,
    future: RwSignal<Vec<Vec<Item>>>,
    pub selected: RwSignal<Vec<usize>>,
    /// gli oggetti sotto il mouse, sulla foto o nell'elenco
    pub hover: RwSignal<Vec<usize>>,
    /// della foto si vedono solo gli oggetti scelti
    pub isolate: RwSignal<bool>,
    pub pen: RwSignal<Option<Pen>>,
    /// il riquadro della foto che si vede
    pub view: RwSignal<View>,
    /// l'elenco è chiuso
    pub folded: RwSignal<bool>,
    /// una modifica aspetta SAM 3
    pub busy: RwSignal<bool>,
    pub notice: RwSignal<Option<String>>,
    /// cresce quando il nome dell'oggetto scelto va scritto subito
    pub ask_name: RwSignal<u32>,
}

impl Ui {
    pub fn new() -> Self {
        Self {
            status: RwSignal::new(Status { phase: "starting".into(), ..Status::default() }),
            shown: RwSignal::new(None),
            home: RwSignal::new(false),
            sent: RwSignal::new(None),
            items: RwSignal::new(vec![]),
            past: RwSignal::new(vec![]),
            future: RwSignal::new(vec![]),
            selected: RwSignal::new(vec![]),
            hover: RwSignal::new(vec![]),
            isolate: RwSignal::new(false),
            pen: RwSignal::new(None),
            view: RwSignal::new([0.0, 0.0, 1.0, 1.0]),
            folded: RwSignal::new(false),
            busy: RwSignal::new(false),
            notice: RwSignal::new(None),
            ask_name: RwSignal::new(0),
        }
    }

    /// Apre una foto dello storico.
    pub fn open(self, id: u64) {
        if self.shown.with_untracked(|s| s.is_some_and(|s| s.run == id)) {
            self.home.set(false);
            return;
        }
        if self.busy.get_untracked() {
            return;
        }
        self.busy.set(true);
        self.notice.set(None);
        spawn_local(async move {
            let got = match api::open(id).await {
                Ok(()) => self.load(id).await,
                Err(e) => {
                    self.shown.set(None); // il programma ha già chiuso quella di prima
                    Err(e)
                }
            };
            self.busy.set(false);
            if let Err(e) = got {
                self.notice.set(Some(e));
            }
        });
    }

    /// Mostra la foto `run`, che nel programma è già aperta.
    pub async fn load(self, run: u64) -> Result<(), String> {
        let (width, height, items) = api::photo(run).await?;
        self.items.set(items);
        self.past.set(vec![]);
        self.future.set(vec![]);
        self.selected.set(vec![]);
        self.pen.set(None);
        self.isolate.set(false);
        self.notice.set(None);
        self.home.set(false);
        self.shown.set(Some(Shown { run, width, height }));
        Ok(())
    }

    // --- modifiche, tutte annullabili ---

    fn change(self, f: impl FnOnce(&mut Vec<Item>)) {
        let before = self.items.get_untracked();
        self.items.update(f);
        if self.items.with_untracked(|i| *i == before) {
            return;
        }
        self.past.update(|p| p.push(before));
        self.future.set(vec![]);
        self.settle();
    }

    /// Dopo ogni modifica: via dalla scelta gli oggetti spariti, e copia nel programma.
    fn settle(self) {
        self.hover.set(vec![]);
        let there = |id: &usize| self.items.with_untracked(|i| i.iter().any(|i| i.id == *id));
        if !self.selected.with_untracked(|s| s.iter().all(there)) {
            self.selected.update(|s| s.retain(there));
        }
        let Some(run) = self.shown.get_untracked().map(|s| s.run) else { return };
        let items = self.items.get_untracked();
        spawn_local(async move {
            if let Err(e) = api::save(run, &items).await {
                self.notice.set(Some(format!("Changes not saved: {e}")));
            }
        });
    }

    pub fn can_undo(self) -> bool {
        self.past.with(|p| !p.is_empty())
    }

    pub fn can_redo(self) -> bool {
        self.future.with(|p| !p.is_empty())
    }

    pub fn undo(self) {
        self.travel(self.past, self.future);
    }

    pub fn redo(self) {
        self.travel(self.future, self.past);
    }

    /// Ctrl+Z e il tasto indietro: col pennarello in mano toglie l'ultimo tratto.
    pub fn back(self) {
        if self.pen.with_untracked(Option::is_some) {
            let mut s = self.strokes();
            s.pop();
            self.set_strokes(s);
        } else {
            self.undo();
        }
    }

    fn travel(self, from: RwSignal<Vec<Vec<Item>>>, to: RwSignal<Vec<Vec<Item>>>) {
        let Some(items) = from.try_update(Vec::pop).flatten() else { return };
        let now = self.items.get_untracked();
        to.update(|t| t.push(now));
        self.items.set(items);
        self.settle();
    }

    pub fn rename(self, name: &str) {
        let (ids, name) = (self.selected.get_untracked(), name.trim().to_string());
        self.change(|items| items.iter_mut().filter(|i| ids.contains(&i.id)).for_each(|i| i.name.clone_from(&name)));
    }

    pub fn set_group(self, group: &str) {
        let (ids, group) = (self.selected.get_untracked(), Some(group.trim().to_string()).filter(|g| !g.is_empty()));
        self.change(|items| items.iter_mut().filter(|i| ids.contains(&i.id)).for_each(|i| i.group.clone_from(&group)));
    }

    pub fn remove(self) {
        let ids = self.selected.get_untracked();
        self.change(|items| inventory::remove(items, &ids));
    }

    pub fn merge(self) {
        let old = self.selected.get_untracked();
        self.ask(Edit::Merge { merge: old.clone() }, move |new| self.put(&old, new));
    }

    /// `new` al posto di `old`, oppure in più; poi è lui l'oggetto scelto, col nome da scrivere.
    fn put(self, old: &[usize], new: Instance) {
        let id = new.id;
        self.change(|items| if old.is_empty() { items.push(new.into()) } else { inventory::replace(items, old, new.into()) });
        self.selected.set(vec![id]);
        self.ask_name.update(|n| *n += 1);
    }

    fn ask(self, edit: Edit, then: impl FnOnce(Instance) + 'static) {
        if self.busy.get_untracked() {
            return;
        }
        self.busy.set(true);
        self.notice.set(None);
        let run = self.shown.get_untracked();
        spawn_local(async move {
            let got = api::edit(&edit).await;
            self.busy.set(false);
            match got {
                Ok(new) if self.shown.get_untracked() == run => then(new),
                Ok(_) => {}
                Err(e) => self.notice.set(Some(e)),
            }
        });
    }

    // --- scelta ---

    /// Un clic su un oggetto o su una riga: `more` aggiunge o toglie invece di sostituire.
    pub fn select(self, ids: &[usize], more: bool) {
        self.notice.set(None);
        self.selected.update(|s| {
            if !more {
                *s = ids.to_vec();
            } else if ids.iter().all(|i| s.contains(i)) {
                s.retain(|i| !ids.contains(i));
            } else {
                s.extend(ids.iter().filter(|i| !s.contains(i)).copied().collect::<Vec<_>>());
            }
        });
    }

    /// Un clic dove non ci sono oggetti: lascia la scelta, o aggiunge l'oggetto lì sotto.
    pub fn click_empty(self, at: (f64, f64)) {
        if !self.selected.with_untracked(Vec::is_empty) {
            self.selected.set(vec![]);
            return;
        }
        let points = prompt(&[Stroke { on: true, points: vec![at] }]);
        self.ask(Edit::Segment { points, keep: true }, move |new| self.put(&[], new));
    }

    /// Esc: un passo indietro alla volta.
    pub fn escape(self) {
        if self.pen.with_untracked(Option::is_some) {
            self.pen.set(None);
        } else if self.isolate.get_untracked() {
            self.isolate.set(false);
        } else {
            self.selected.set(vec![]);
        }
    }

    // --- pennarello ---

    pub fn start_pen(self, replace: Option<usize>) {
        self.notice.set(None);
        self.isolate.set(false);
        self.selected.set(vec![]);
        self.pen.set(Some(Pen { replace, ..Pen::default() }));
    }

    pub fn toggle_pen(self) {
        if self.pen.with_untracked(Option::is_some) { self.pen.set(None) } else { self.start_pen(None) }
    }

    pub fn strokes(self) -> Vec<Stroke> {
        self.pen.with_untracked(|p| p.as_ref().map(|p| p.strokes.clone()).unwrap_or_default())
    }

    pub fn set_strokes(self, strokes: Vec<Stroke>) {
        self.pen.update(|p| {
            if let Some(p) = p {
                p.strokes = strokes;
            }
        });
        self.preview();
    }

    /// Chiede la maschera dei tratti fatti finora; se intanto cambiano, la richiede.
    fn preview(self) {
        let strokes = self.strokes();
        if !strokes.iter().any(|s| s.on) {
            self.pen.update(|p| {
                if let Some(p) = p {
                    p.preview = None;
                }
            });
            return;
        }
        if self.busy.get_untracked() {
            return; // la richiesta in corso si accorge dei tratti nuovi quando finisce
        }
        self.busy.set(true);
        self.notice.set(None);
        spawn_local(async move {
            let got = api::edit(&Edit::Segment { points: prompt(&strokes), keep: false }).await;
            self.busy.set(false);
            if self.strokes() != strokes {
                self.preview();
                return;
            }
            match got {
                Ok(new) => self.pen.update(|p| {
                    if let Some(p) = p {
                        p.preview = Some(new);
                    }
                }),
                Err(e) => self.notice.set(Some(e)),
            }
        });
    }

    pub fn finish_pen(self) {
        let Some(pen) = self.pen.get_untracked().filter(|p| p.preview.is_some()) else { return };
        self.ask(Edit::Segment { points: prompt(&pen.strokes), keep: true }, move |new| {
            self.pen.set(None);
            self.put(pen.replace.as_slice(), new);
        });
    }
}

impl Default for Ui {
    fn default() -> Self {
        Self::new()
    }
}
