//! Le icone simboliche: sagome piene di un colore solo, quello del testo, su una griglia
//! 16×16. Dove due sagome si sovrappongono c'è un buco (`evenodd`).

use leptos::prelude::*;

pub const HOME: &str = "M8 1L1 7.5V9h1.5v6h4v-4h3v4h4V9H15V7.5z";
/// la pagina con la colonna di sinistra
pub const SIDEBAR: &str = "M3 2h10a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2zM7 4v8h6V4z";
pub const MARKER: &str = "M11.5 1.1l3.4 3.4L13 6.4 9.6 3zM8.6 4L12 7.4 5.4 14 1 15l1-4.4z";
pub const UNDO: &str = "M6 1v3h4a5 5 0 0 1 0 10H5v-2h5a3 3 0 0 0 0-6H6v3L1 5z";
pub const REDO: &str = "M10 1v3H6a5 5 0 0 0 0 10h5v-2H6a3 3 0 0 1 0-6h4v3l5-4z";
/// quattro angoli attorno a un punto
pub const ISOLATE: &str = "M1 1h5v2H3v3H1zM10 1h5v5h-2V3h-3zM13 10h2v5h-5v-2h3zM1 10h2v3h3v2H1zM8 5a3 3 0 1 1 0 6 3 3 0 0 1 0-6z";
/// un contorno spezzato e la punta che lo rifà
pub const OUTLINE: &str = "M1 1h4v2H3v2H1zM7 1h3v2H7zM12 1h3v4h-2V3h-1zM1 7h2v3H1zM1 12h2v1h2v2H1zM13.2 6.8l2 2-5.6 5.6L7 15l.6-2.6z";
/// due quadrati fusi in una sagoma sola
pub const JOIN: &str = "M2 1h7a1 1 0 0 1 1 1v4h4a1 1 0 0 1 1 1v7a1 1 0 0 1-1 1H7a1 1 0 0 1-1-1v-4H2a1 1 0 0 1-1-1V2a1 1 0 0 1 1-1z";
pub const TRASH: &str = "M6 1h4v1h4v2H2V2h4zM3 5h10l-.7 9a1 1 0 0 1-1 1H4.7a1 1 0 0 1-1-1zM6 7v6h1.2V7zM8.8 7v6H10V7z";
pub const UPLOAD: &str = "M8 1l4.5 4.5h-3V11h-3V5.5h-3zM1 10h2v3h10v-3h2v5H1z";

#[component]
pub fn Icon(d: &'static str) -> impl IntoView {
    view! { <svg class="icon" viewBox="0 0 16 16" aria-hidden="true"><path d=d /></svg> }
}

/// Solo l'icona; il nome compare col mouse sopra o col fuoco.
#[component]
pub fn IconButton(
    d: &'static str,
    tip: &'static str,
    #[prop(optional)] class: &'static str,
    #[prop(optional, into)] pressed: Option<Signal<bool>>,
    #[prop(optional, into)] disabled: Signal<bool>,
    on_press: impl Fn() + 'static,
) -> impl IntoView {
    view! {
        <button
            type="button"
            class=format!("tip {class}")
            data-tip=tip
            aria-label=tip
            aria-pressed=pressed.map(|p| move || p.get().to_string())
            disabled=disabled
            on:click=move |_| on_press()
        >
            <Icon d />
        </button>
    }
}

/// Icona e nome, con sotto a cosa serve.
#[component]
pub fn ToolButton(
    d: &'static str,
    label: &'static str,
    about: &'static str,
    keys: &'static str,
    #[prop(optional, into)] pressed: Option<Signal<bool>>,
    #[prop(optional, into)] disabled: Signal<bool>,
    on_press: impl Fn() + 'static,
) -> impl IntoView {
    view! {
        <button
            type="button"
            class="tool"
            title=if keys.is_empty() { about.to_string() } else { format!("{about} ({keys})") }
            aria-pressed=pressed.map(|p| move || p.get().to_string())
            disabled=disabled
            on:click=move |_| on_press()
        >
            <Icon d />
            <span>{label}</span>
            <small>{about}</small>
        </button>
    }
}
