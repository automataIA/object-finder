//! La pagina iniziale: una foto nuova, e lo storico diviso nei gruppi dell'utente.

use crate::api::{self, Entry};
use crate::icons::{self, Icon, IconButton};
use crate::inventory;
use crate::panel::Export;
use crate::progress;
use crate::state::Ui;
use leptos::ev::DragEvent;
use leptos::html::Dialog;
use leptos::prelude::*;
use leptos::task::spawn_local;
use std::collections::BTreeMap;
use web_sys::File;

/// Gruppo → foto, in ordine alfabetico; per ultime quelle senza gruppo.
fn sections(photos: Vec<Entry>) -> Vec<(Option<String>, Vec<Entry>)> {
    let mut by: BTreeMap<(bool, String, Option<String>), Vec<Entry>> = BTreeMap::new();
    for p in photos {
        let key = (p.group.is_none(), p.group.clone().unwrap_or_default().to_lowercase(), p.group.clone());
        by.entry(key).or_default().push(p);
    }
    by.into_iter().map(|((_, _, g), p)| (g, p)).collect()
}

fn plural(n: usize, what: &str) -> String {
    format!("{n} {what}{}", if n == 1 { "" } else { "s" })
}

#[component]
pub fn Home(send: Callback<(File, bool)>) -> impl IntoView {
    let ui = expect_context::<Ui>();
    let photos = RwSignal::new(Vec::<Entry>::new());
    let chosen = RwSignal::new(Vec::<u64>::new());
    let listed = RwSignal::new((String::new(), Vec::new())); // titolo, oggetti
    let dialog = NodeRef::<Dialog>::new();
    let fail = move |e| ui.notice.set(Some(e));

    let refresh = move || {
        spawn_local(async move {
            match api::photos().await {
                Ok(p) => {
                    chosen.update(|c| c.retain(|id| p.iter().any(|p| p.id == *id)));
                    photos.set(p);
                }
                Err(e) => fail(e),
            }
        });
    };
    refresh();

    let describe = move |change: Box<dyn Fn(&mut Entry)>| {
        let mut entries = photos.get_untracked();
        entries.retain(|p| chosen.with_untracked(|c| c.contains(&p.id)));
        spawn_local(async move {
            for mut e in entries {
                change(&mut e);
                if let Err(e) = api::describe(&e).await {
                    fail(e);
                }
            }
            refresh();
        });
    };
    let remove = move || {
        let ids = chosen.get_untracked();
        let ask = format!("Delete {} and the corrections from the history? Your original files stay where they are.", plural(ids.len(), "photo"));
        if !window().confirm_with_message(&ask).unwrap_or(false) {
            return;
        }
        spawn_local(async move {
            for id in ids {
                match api::delete(id).await {
                    Ok(()) if ui.shown.with_untracked(|s| s.is_some_and(|s| s.run == id)) => ui.shown.set(None),
                    Ok(()) => {}
                    Err(e) => fail(e),
                }
            }
            refresh();
        });
    };
    let show_list = move |title: String, ids: Vec<u64>| {
        spawn_local(async move {
            let mut all = Vec::new();
            for id in ids {
                match api::photo(id).await {
                    Ok((.., items)) => all.push(items),
                    Err(e) => return fail(e), // un elenco a metà sarebbe sbagliato senza dirlo
                }
            }
            listed.set((title, inventory::combine(all)));
            if let Some(d) = dialog.get_untracked() {
                let _ = d.show_modal();
            }
        });
    };

    let tile = move |p: Entry| {
        let id = p.id;
        view! {
            <li class="photo-tile" class:selected=move || chosen.with(|c| c.contains(&id))>
                <button type="button" class="open" on:click=move |_| ui.open(id)>
                    <img src=format!("/api/thumb?id={id}") alt="" loading="lazy" />
                    <span>{p.title}</span>
                    <small>{plural(p.count, "object")}</small>
                </button>
                <input
                    type="checkbox"
                    aria-label="Choose this photo"
                    prop:checked=move || chosen.with(|c| c.contains(&id))
                    on:change=move |ev| chosen.update(|c| if event_target_checked(&ev) { c.push(id) } else { c.retain(|i| *i != id) })
                />
            </li>
        }
    };
    let shelf = move |(group, entries): (Option<String>, Vec<Entry>)| {
        let ids: Vec<u64> = entries.iter().map(|p| p.id).collect();
        let title = group.clone().unwrap_or_else(|| "Not grouped".into());
        let total = entries.iter().map(|p| p.count).sum();
        let head = title.clone();
        view! {
            <section class="shelf">
                <header>
                    <h2>{head}</h2>
                    <small>{plural(ids.len(), "photo")} ", " {plural(total, "object")}</small>
                    <button type="button" on:click=move |_| show_list(title.clone(), ids.clone())>"One list for all"</button>
                </header>
                <ul>{entries.into_iter().map(tile).collect_view()}</ul>
            </section>
        }
    };
    let only = move || {
        let c = chosen.get();
        photos.with(|p| p.iter().find(|p| c.len() == 1 && p.id == c[0]).cloned())
    };
    let group = move || {
        let c = chosen.get();
        photos.with(|p| {
            let mut g = p.iter().filter(|p| c.contains(&p.id)).map(|p| p.group.clone().unwrap_or_default());
            let first = g.next()?;
            g.all(|v| v == first).then_some(first)
        })
    };
    let groups = move || {
        let mut g: Vec<String> = photos.with(|p| p.iter().filter_map(|p| p.group.clone()).collect());
        g.sort();
        g.dedup();
        g
    };
    view! {
        <main class="home">
            <NewPhoto send />
            {move || sections(photos.get()).into_iter().map(shelf).collect_view()}
            <Show when=move || !chosen.with(Vec::is_empty)>
                <div class="pickbar" role="region" aria-label="Chosen photos">
                    <strong>{move || plural(chosen.with(Vec::len), "photo")}</strong>
                    <Show when=move || only().is_some()>
                        <label>
                            "Name"
                            <input
                                prop:value=move || only().map(|p| p.title).unwrap_or_default()
                                on:change=move |ev| {
                                    let title = event_target_value(&ev).trim().to_string();
                                    if !title.is_empty() {
                                        describe(Box::new(move |e| e.title.clone_from(&title)));
                                    }
                                }
                            />
                        </label>
                    </Show>
                    <label>
                        "Group"
                        <input
                            list="photo-groups"
                            autocomplete="off"
                            placeholder=move || { if group().is_none() { "Different groups" } else { "Like Living room" } }
                            prop:value=move || group().unwrap_or_default()
                            on:change=move |ev| {
                                let g = Some(event_target_value(&ev).trim().to_string()).filter(|g| !g.is_empty());
                                describe(Box::new(move |e| e.group.clone_from(&g)));
                            }
                        />
                    </label>
                    <datalist id="photo-groups">{move || groups().into_iter().map(|g| view! { <option value=g /> }).collect_view()}</datalist>
                    <button type="button" on:click=move |_| show_list(plural(chosen.with_untracked(Vec::len), "photo"), chosen.get_untracked())>"One list for all"</button>
                    <IconButton d=icons::TRASH class="danger" tip="Delete from the history" on_press=remove />
                    <button type="button" on:click=move |_| chosen.set(vec![])>"Cancel"</button>
                </div>
            </Show>
            <dialog node_ref=dialog>
                <h2>{move || listed.get().0}</h2>
                <p>"An object that appears in two photos is counted twice."</p>
                <pre tabindex="0">{move || listed.with(|(_, l)| inventory::export_text(l))}</pre>
                <form method="dialog">
                    <Export
                        text=Callback::new(move |()| listed.with_untracked(|(t, l)| format!("{t}\n\n{}", inventory::export_text(l))))
                        markdown=Callback::new(move |()| listed.with_untracked(|(t, l)| inventory::export_markdown(t, l)))
                    />
                    <button>"Close"</button>
                </form>
            </dialog>
        </main>
    }
}

/// La scelta della foto e lo stato del computer.
#[component]
fn NewPhoto(send: Callback<(File, bool)>) -> impl IntoView {
    let ui = expect_context::<Ui>();
    let quality = RwSignal::new(false);
    let over = RwSignal::new(false);
    let off = move || ui.status.with(|s| s.fatal);
    let pick = move |f: Option<File>| {
        if let Some(f) = f.filter(|_| !off()) {
            send.run((f, quality.get_untracked()));
        }
    };
    let message = move || {
        ui.notice.get().or_else(|| ui.busy.get().then(|| "Opening the photo…".into())).or_else(|| {
            ui.status.with(|s| (s.phase == "error").then(|| progress::phase(s)).map(|p| format!("{}: {}", p.title, p.about)))
        })
    };
    view! {
        <section class="new">
            <label
                class="drop"
                class:over=over
                class:off=off
                on:dragover=move |ev: DragEvent| { ev.prevent_default(); over.set(true) }
                on:dragleave=move |_| over.set(false)
                on:drop=move |ev: DragEvent| {
                    ev.prevent_default();
                    over.set(false);
                    pick(ev.data_transfer().and_then(|d| d.files()).and_then(|f| f.get(0)));
                }
            >
                <input type="file" accept="image/jpeg,image/png" disabled=off on:change=move |ev| {
                    let input = event_target::<web_sys::HtmlInputElement>(&ev);
                    pick(input.files().and_then(|f| f.get(0)));
                    input.set_value("");
                } />
                <strong>"Drop a photo of the table"</strong>
                <span class="primary"><Icon d=icons::UPLOAD /> "Choose photo"</span>
                <small>"JPEG or PNG. It never leaves this computer."</small>
            </label>
            <div class="setup">
                <label class="quality">
                    <input type="checkbox" bind:checked=quality disabled=off />
                    <span>
                        <strong>"Higher accuracy"</strong>
                        " finds more small objects, about twice as slow. Needs about 11 GB of free video memory; 7.9 GB download the first time."
                    </span>
                </label>
                <ul class="checks">
                    {move || ui.status.with(|s| s.checks.clone()).into_iter()
                        .map(|c| view! { <li class=c.level><strong>{c.what}</strong> " " {c.detail}</li> }).collect_view()}
                </ul>
                <p role="status" class:error=move || ui.notice.with(Option::is_some) || ui.status.with(|s| s.phase == "error")>{message}</p>
            </div>
        </section>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn foto_divise_per_gruppo() {
        let e = |id, g: Option<&str>| Entry { id, title: String::new(), group: g.map(Into::into), count: 0 };
        let s = sections(vec![e(4, None), e(3, Some("kitchen")), e(2, Some("Attic")), e(1, Some("kitchen"))]);
        let got: Vec<_> = s.iter().map(|(g, p)| (g.as_deref(), p.iter().map(|p| p.id).collect::<Vec<_>>())).collect();
        assert_eq!(got, [(Some("Attic"), vec![2]), (Some("kitchen"), vec![3, 1]), (None, vec![4])]);
    }
}
