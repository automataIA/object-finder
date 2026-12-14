//! L'invio di una foto e l'attesa del risultato.

use crate::api;
use crate::progress::{self, Estimate, duration};
use crate::state::Ui;
use leptos::prelude::*;
use web_sys::{File, Url};

/// L'attesa: la foto scelta, la fase e il tempo che manca.
#[component]
pub fn Working(started: RwSignal<Option<f64>>) -> impl IntoView {
    let ui = expect_context::<Ui>();
    let estimate = StoredValue::new(Estimate::default());
    let times = Memo::new(move |_| {
        let (s, now) = (ui.status.get(), seconds());
        let left = estimate.try_update_value(|e| e.left(&s, now)).flatten().map(|l| format!("about {} left", duration(l)));
        let spent = started.get().filter(|_| s.phase != "download").map(|t| format!("{} elapsed", duration(now - t)));
        left.into_iter().chain(spent).collect::<Vec<_>>().join(" · ")
    });
    let phase = move || ui.status.with(progress::phase);
    view! {
        <main class="working">
            {move || ui.sent.get().map(|src| view! { <img src=src alt="" /> })}
            <section>
                <h2>{move || phase().title}</h2>
                <p>{move || phase().about}</p>
                <progress
                    max=move || ui.status.with(|s| s.total.max(1))
                    prop:value=move || ui.status.with(|s| s.done as f64)
                    class:unknown=move || ui.status.with(|s| s.total == 0)
                />
                <small role="status">{move || phase().step}</small>
                <small>{times}</small>
            </section>
        </main>
    }
}

/// Manda la foto al programma e ne tiene l'anteprima.
pub fn send(ui: Ui, started: RwSignal<Option<f64>>, (file, quality): (File, bool)) {
    leptos::task::spawn_local(async move {
        let preview = Url::create_object_url_with_blob(&file).ok();
        if let Err(e) = api::run(file, quality).await {
            ui.notice.set(Some(e));
            return;
        }
        if let Some(old) = ui.sent.get_untracked() {
            let _ = Url::revoke_object_url(&old);
        }
        ui.notice.set(None);
        ui.sent.set(preview);
        ui.shown.set(None);
        ui.status.update(|s| (s.phase, s.done, s.total) = ("discovery".into(), 0, 0));
        started.set(Some(seconds()));
    });
}

fn seconds() -> f64 {
    web_sys::js_sys::Date::now() / 1000.0
}
