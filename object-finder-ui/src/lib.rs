//! La pagina di Object Finder. `api` parla con il programma su 127.0.0.1; `inventory`,
//! `pen` e `progress` sono la logica senza DOM, con i test che girano fuori dal browser;
//! `state` tiene i segnali e le azioni; il resto sono i componenti.

pub mod api;
mod card;
mod home;
mod icons;
pub mod inventory;
mod panel;
pub mod pen;
pub mod progress;
mod sound;
mod stage;
mod start;
mod state;

use home::Home;
use icons::ToolButton;
use leptos::ev;
use leptos::prelude::*;
use panel::Panel;
use stage::{Stage, Zoom};
use start::Working;
use state::Ui;
use std::time::Duration;
use wasm_bindgen::JsCast;

const WORKING: [&str; 5] = ["starting", "download", "discovery", "segmentation", "reconcile"];

#[component]
pub fn App() -> impl IntoView {
    let ui = Ui::new();
    provide_context(ui);
    let started = RwSignal::new(None::<f64>); // inizio della foto in corso, s
    let sound = sound::Sound::default();

    // la richiesta periodica è anche il segnale che la pagina è aperta
    leptos::task::spawn_local(async move {
        let mut lost = false;
        loop {
            match api::status().await {
                Ok(s) => {
                    if std::mem::take(&mut lost) {
                        ui.notice.set(None);
                    }
                    let finished = s.run > 0 && s.phase == "done" && !ui.busy.get_untracked() && ui.shown.get_untracked().is_none_or(|p| p.run != s.run);
                    if finished && let Err(e) = ui.load(s.run).await {
                        ui.notice.set(Some(e));
                    }
                    if (finished || s.phase == "error") && started.get_untracked().is_some() {
                        started.set(None);
                        sound.chime(finished);
                    }
                    if ui.status.with_untracked(|old| *old != s) || WORKING.contains(&s.phase.as_str()) {
                        ui.status.set(s);
                    }
                }
                Err(e) => {
                    lost = true;
                    ui.notice.set(Some(e));
                }
            }
            gloo_timers::future::sleep(Duration::from_secs(1)).await;
        }
    });
    let _ = window_event_listener(ev::keydown, move |ev| keys(ui, &ev));
    let _ = window_event_listener(ev::mousedown, move |ev| side_buttons(ui, &ev));
    let _ = window_event_listener(ev::mouseup, move |ev| side_buttons(ui, &ev));
    let _ = window_event_listener(ev::auxclick, move |ev| side_buttons(ui, &ev));
    // una foto lasciata cadere fuori dal riquadro non deve sostituire la pagina
    let _ = window_event_listener(ev::dragover, |ev| ev.prevent_default());
    let _ = window_event_listener(ev::drop, |ev| ev.prevent_default());
    let send = Callback::new(move |f| {
        sound.arm();
        start::send(ui, started, f);
    });

    let working = Memo::new(move |_| ui.status.with(|s| WORKING.contains(&s.phase.as_str())));
    let result = Memo::new(move |_| ui.shown.with(Option::is_some) && !ui.home.get());
    view! {
        {move || match (working.get(), result.get()) {
            (true, _) => view! { <Working started /> }.into_any(),
            (_, true) => view! { <Table /> }.into_any(),
            _ => view! { <Home send /> }.into_any(),
        }}
    }
}

/// Il risultato: elenco, foto e strumenti.
#[component]
fn Table() -> impl IntoView {
    let ui = expect_context::<Ui>();
    let pen = move || ui.pen.with(Option::is_some);
    let hint = move || {
        if let Some(n) = ui.notice.get() {
            return n;
        }
        if ui.busy.get() {
            return "Finding the object…".into();
        }
        if pen() {
            return "Draw or click on the object, as many times as you need. The right button takes away. Then press Done.".into();
        }
        match ui.selected.with(Vec::len) {
            0 => "Click an object to name it, or an empty spot to add one. Ctrl-click to choose several. Scroll to zoom.",
            _ => "Ctrl-click adds or takes away objects. Esc leaves.",
        }
        .into()
    };
    view! {
        <main class="table" class:folded=move || ui.folded.get()>
            <Panel />
            <nav class="tools" aria-label="Tools">
                <div class="bar">
                    <ToolButton d=icons::MARKER label="Marker" about="Outline an object" keys="M" pressed=Signal::derive(pen) on_press=move || ui.toggle_pen() />
                </div>
                <Zoom />
                <div class="bar">
                    <ToolButton d=icons::UNDO label="Undo" about="Last change" keys="Ctrl+Z, or Back" disabled=Signal::derive(move || !ui.can_undo()) on_press=move || ui.undo() />
                    <ToolButton d=icons::REDO label="Redo" about="Put it back" keys="Ctrl+Shift+Z, or Forward" disabled=Signal::derive(move || !ui.can_redo()) on_press=move || ui.redo() />
                </div>
            </nav>
            <Stage />
            <div class="foot">
                <Show when=pen><PenBar /></Show>
                <p role="status" class="hint" class:error=move || ui.notice.with(Option::is_some)>{hint}</p>
            </div>
        </main>
    }
}

#[component]
fn PenBar() -> impl IntoView {
    let ui = expect_context::<Ui>();
    let erase = move || ui.pen.with(|p| p.as_ref().is_some_and(|p| p.erase));
    let set = move |erase| ui.pen.update(|p| if let Some(p) = p { p.erase = erase });
    view! {
        <div class="penbar">
            <div class="switch">
                <button type="button" aria-pressed=move || (!erase()).to_string() on:click=move |_| set(false)>"+ Add"</button>
                <button type="button" aria-pressed=move || erase().to_string() on:click=move |_| set(true)>"− Take away"</button>
            </div>
            <button type="button" disabled=move || ui.pen.with(|p| p.as_ref().is_none_or(|p| p.strokes.is_empty())) on:click=move |_| ui.back()>"Undo line"</button>
            <button type="button" on:click=move |_| ui.pen.set(None)>"Cancel"</button>
            <button type="button" class="primary" disabled=move || ui.busy.get() || ui.pen.with(|p| p.as_ref().is_none_or(|p| p.preview.is_none())) on:click=move |_| ui.finish_pen()>"Done"</button>
        </div>
    }
}

/// I tasti laterali del mouse, 3 indietro e 4 avanti. Il browser cambia pagina su uno
/// qualunque dei tre eventi, secondo quale browser è: si fermano tutti, si agisce su uno.
fn side_buttons(ui: Ui, ev: &ev::MouseEvent) {
    if !matches!(ev.button(), 3 | 4) || ui.shown.with_untracked(Option::is_none) || ui.home.get_untracked() {
        return;
    }
    if ev.type_() == "mouseup" { travel(ui, ev, ev.button() == 3) } else { ev.prevent_default() }
}

/// Indietro e avanti annullano e rifanno, invece di cambiare pagina.
fn travel(ui: Ui, ev: &web_sys::Event, back: bool) {
    ev.prevent_default();
    // un nome scritto a metà è già una modifica: il blur la registra
    if let Some(el) = document().active_element().and_then(|e| e.dyn_into::<web_sys::HtmlElement>().ok()) {
        let _ = el.blur();
    }
    if back {
        ui.back();
    } else if ui.pen.with_untracked(Option::is_none) {
        ui.redo();
    }
}

fn keys(ui: Ui, ev: &ev::KeyboardEvent) {
    if ui.shown.with_untracked(Option::is_none) || ui.home.get_untracked() {
        return;
    }
    match ev.key().as_str() {
        "ArrowLeft" if ev.alt_key() => return travel(ui, ev, true),
        "ArrowRight" if ev.alt_key() => return travel(ui, ev, false),
        "BrowserBack" => return travel(ui, ev, true),
        "BrowserForward" => return travel(ui, ev, false),
        _ => {}
    }
    let typing = ev.target().is_some_and(|t| t.has_type::<web_sys::HtmlInputElement>());
    if ev.key() == "Escape" {
        if typing {
            let _ = event_target::<web_sys::HtmlElement>(ev).blur();
        }
        ui.escape();
        return;
    }
    if typing {
        return;
    }
    let pen = ui.pen.with_untracked(Option::is_some);
    match (ev.ctrl_key() || ev.meta_key(), ev.key().to_lowercase().as_str()) {
        (true, "z") if pen => ui.back(),
        (true, "z") if ev.shift_key() => ui.redo(),
        (true, "z") => ui.undo(),
        (true, "y") => ui.redo(),
        (false, "enter") if pen => ui.finish_pen(),
        (false, "m") => ui.toggle_pen(),
        (false, "i") if !ui.selected.with_untracked(Vec::is_empty) => ui.isolate.update(|i| *i = !*i),
        (false, "delete" | "backspace") if !ui.selected.with_untracked(Vec::is_empty) => ui.remove(),
        _ => return,
    }
    ev.prevent_default();
}
