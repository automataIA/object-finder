//! L'elenco degli oggetti per macro gruppo e nome, da copiare o scaricare.

use crate::icons::{self, IconButton, ToolButton};
use crate::inventory::{self, Kind};
use crate::stage::group_colour;
use crate::state::Ui;
use leptos::ev::MouseEvent;
use leptos::prelude::*;
use wasm_bindgen::JsCast;

fn more(ev: &MouseEvent) -> bool {
    ev.ctrl_key() || ev.shift_key() || ev.meta_key() || ev.get_modifier_state("AltGraph")
}

#[component]
pub fn Panel() -> impl IntoView {
    let ui = expect_context::<Ui>();
    let text = Callback::new(move |()| ui.items.with_untracked(|i| inventory::export_text(i)));
    let markdown = Callback::new(move |()| ui.items.with_untracked(|i| inventory::export_markdown("Objects on the table", i)));
    let line = move |k: Kind| {
        let (ids, all, over, under) = (k.ids.clone(), k.ids.clone(), k.ids.clone(), k.ids.clone());
        let n = k.ids.len();
        view! {
            <li>
                <button
                    type="button"
                    class="kind"
                    class:selected=move || ui.selected.with(|s| all.iter().all(|i| s.contains(i)))
                    class:hover=move || ui.hover.with(|h| h.iter().any(|h| over.contains(h)))
                    on:pointerenter=move |_| ui.hover.set(under.clone())
                    on:pointerleave=move |_| ui.hover.set(vec![])
                    on:click=move |ev| ui.select(&ids, more(&ev))
                >
                    <span class="name">{k.name}</span>
                    <span class="count">{n}</span>
                </button>
            </li>
        }
    };
    let sections = move || {
        let (all, names) = ui.items.with(|i| (inventory::kinds(i), inventory::groups(i)));
        all.into_iter()
            .map(|(g, kinds)| {
                let ids: Vec<usize> = kinds.iter().flat_map(|k| k.ids.clone()).collect();
                let colour = group_colour(g.as_ref(), &names);
                let title = (!names.is_empty()).then(|| {
                    let n = ids.len();
                    view! {
                        <button type="button" class="group" style:--line=colour on:click=move |ev| ui.select(&ids, more(&ev))>
                            <span class="name">{g.unwrap_or_else(|| "Not grouped".into())}</span>
                            <span class="count">{n}</span>
                        </button>
                    }
                });
                view! { <section>{title}<ul>{kinds.into_iter().map(line).collect_view()}</ul></section> }
            })
            .collect_view()
    };
    view! {
        <aside class="panel">
            <div class="side">
                <ToolButton d=icons::HOME label="Home" about="All your photos" keys="" on_press=move || ui.home.set(true) />
                {move || {
                    let tip = if ui.folded.get() { "Show the list" } else { "Hide the list" };
                    view! { <IconButton d=icons::SIDEBAR class="fold" tip on_press=move || ui.folded.update(|f| *f = !*f) /> }
                }}
            </div>
            <p class="total"><strong>{move || ui.items.with(Vec::len)}</strong> " objects on the table"</p>
            <div class="kinds">{sections}</div>
            <footer>
                <Export text markdown />
            </footer>
        </aside>
    }
}

/// Copia e scarica un elenco, in testo semplice o in Markdown.
#[component]
pub fn Export(text: Callback<(), String>, markdown: Callback<(), String>) -> impl IntoView {
    let md = RwSignal::new(false);
    let list = move || if md.get_untracked() { markdown.run(()) } else { text.run(()) };
    let copied = RwSignal::new("Copy list");
    let copy = move |_| {
        leptos::task::spawn_local(async move {
            let done = wasm_bindgen_futures::JsFuture::from(window().navigator().clipboard().write_text(&list())).await;
            copied.set(if done.is_ok() { "Copied ✓" } else { "Copy failed" });
            gloo_timers::future::sleep(std::time::Duration::from_millis(1500)).await;
            copied.set("Copy list");
        });
    };
    let download = move |_| {
        let (kind, name) = if md.get_untracked() { ("markdown", "objects.md") } else { ("plain", "objects.txt") };
        // testo semplice: un URL data basta
        let a: web_sys::HtmlAnchorElement = document().create_element("a").expect("a").unchecked_into();
        a.set_href(&format!("data:text/{kind};charset=utf-8,{}", String::from(web_sys::js_sys::encode_uri_component(&list()))));
        a.set_download(name);
        a.click();
    };
    view! {
        <div class="switch" role="group" aria-label="List format">
            <button type="button" aria-pressed=move || (!md.get()).to_string() on:click=move |_| md.set(false)>"Text"</button>
            <button type="button" aria-pressed=move || md.get().to_string() title="With headings for groups and subgroups" on:click=move |_| md.set(true)>"Markdown"</button>
        </div>
        <button type="button" class="primary" on:click=copy>{copied}</button>
        <button type="button" on:click=download>{move || if md.get() { "Download .md" } else { "Download .txt" }}</button>
    }
}
