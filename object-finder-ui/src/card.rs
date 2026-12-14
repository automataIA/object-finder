//! La scheda degli oggetti scelti: nome, macro gruppo, isola, contorno, unione.

use crate::icons::{self, IconButton};
use crate::inventory;
use crate::state::Ui;
use leptos::html::Input;
use leptos::prelude::*;

/// Il valore comune agli oggetti scelti, se è lo stesso per tutti.
fn shared(ui: Ui, of: impl Fn(&inventory::Item) -> String) -> Option<String> {
    let ids = ui.selected.get();
    ui.items.with(|items| {
        let mut all = items.iter().filter(|i| ids.contains(&i.id)).map(of);
        let first = all.next()?;
        all.all(|v| v == first).then_some(first)
    })
}

#[component]
pub fn Card() -> impl IntoView {
    let ui = expect_context::<Ui>();
    let name = NodeRef::<Input>::new();
    let count = move || ui.selected.with(Vec::len);
    let names = move || {
        let mut n: Vec<String> = ui.items.with(|i| i.iter().map(|i| i.title().to_string()).collect());
        n.sort();
        n.dedup();
        n
    };
    // un oggetto appena ritagliato o unito: il nome si scrive subito
    let asked = StoredValue::new(ui.ask_name.get_untracked().saturating_sub(1));
    Effect::new(move || {
        let (n, Some(el)) = (ui.ask_name.get(), name.get()) else { return };
        if n > asked.get_value() && n > 0 {
            request_animation_frame(move || {
                let _ = el.focus();
                el.select();
            });
        }
        asked.set_value(n);
    });
    let enter = |ev: leptos::ev::KeyboardEvent| {
        if ev.key() == "Enter" {
            let _ = event_target::<web_sys::HtmlElement>(&ev).blur(); // il blur scrive il valore
        }
    };
    view! {
        <section class="card" aria-label="Selected objects">
            <Show when=move || { count() > 1 }>
                <h2>{count} " objects selected"</h2>
            </Show>
            <label>
                "Name"
                <input
                    node_ref=name
                    list="names"
                    autocomplete="off"
                    prop:value=move || shared(ui, |i| i.name.clone()).unwrap_or_default()
                    placeholder=move || { if count() > 1 { "Different names" } else { "Unnamed" } }
                    on:change=move |ev| ui.rename(&event_target_value(&ev))
                    on:keydown=enter
                />
            </label>
            <label>
                "Group"
                <input
                    list="groups"
                    autocomplete="off"
                    prop:value=move || shared(ui, |i| i.group.clone().unwrap_or_default()).unwrap_or_default()
                    placeholder=move || if shared(ui, |i| i.group.clone().unwrap_or_default()).is_none() { "Different groups" } else { "Like Office, or Office / Cables" }
                    on:change=move |ev| ui.set_group(&event_target_value(&ev))
                    on:keydown=enter
                />
            </label>
            <datalist id="names">{move || names().into_iter().map(|n| view! { <option value=n /> }).collect_view()}</datalist>
            <datalist id="groups">
                {move || ui.items.with(|i| inventory::groups(i)).into_iter().map(|n| view! { <option value=n /> }).collect_view()}
            </datalist>
            <div class="acts">
                <IconButton d=icons::ISOLATE tip="Show only this (I)" pressed=ui.isolate on_press=move || ui.isolate.update(|i| *i = !*i) />
                <Show
                    when=move || { count() > 1 }
                    fallback=move || view! {
                        <IconButton d=icons::OUTLINE tip="Redraw the outline" on_press=move || ui.start_pen(ui.selected.with_untracked(|s| s.first().copied())) />
                    }
                >
                    <IconButton d=icons::JOIN tip="Join into one object" disabled=ui.busy on_press=move || ui.merge() />
                </Show>
                <IconButton d=icons::TRASH class="danger" tip="Remove (Del)" on_press=move || ui.remove() />
            </div>
        </section>
    }
}
