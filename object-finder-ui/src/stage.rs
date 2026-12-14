//! La foto con i contorni: zoom, spostamento, scelta degli oggetti, pennarello.

use crate::card::Card;
use crate::inventory;
use crate::pen::Stroke;
use crate::state::Ui;
use leptos::ev::{PointerEvent, WheelEvent};
use leptos::prelude::*;
use leptos::svg::Svg;
use std::fmt::Write as _;
use std::sync::Arc;
use wasm_bindgen::prelude::*;

/// Sotto tanti pixel di movimento è un clic, non un trascinamento.
const STILL: f64 = 4.0;
const MAX_ZOOM: f64 = 16.0;

/// Il riquadro della foto che si vede: x, y, larghezza, altezza (il `viewBox`).
pub type View = [f64; 4];

/// Ingrandisce di `k` tenendo fermo il punto `at`, senza uscire dalla foto.
fn zoom(v: View, k: f64, (px, py): (f64, f64), (w, h): (f64, f64)) -> View {
    let nw = (v[2] / k).clamp(w / MAX_ZOOM, w);
    let f = nw / v[2];
    keep_in([px - (px - v[0]) * f, py - (py - v[1]) * f, nw, nw * h / w], (w, h))
}

fn keep_in(v: View, (w, h): (f64, f64)) -> View {
    [v[0].clamp(0.0, w - v[2]), v[1].clamp(0.0, h - v[3]), v[2], v[3]]
}

/// Il riquadro più stretto, nelle proporzioni della foto, con `b` e un po' di margine.
fn around(b: [f64; 4], (w, h): (f64, f64)) -> View {
    let (bw, bh) = (b[2] - b[0], b[3] - b[1]);
    let nw = (bw.max(bh * w / h) * 1.5).clamp(w / MAX_ZOOM, w);
    let nh = nw * h / w;
    keep_in([(b[0] + b[2] - nw) / 2.0, (b[1] + b[3] - nh) / 2.0, nw, nh], (w, h))
}

fn bounds(boxes: impl Iterator<Item = [f64; 4]>) -> Option<[f64; 4]> {
    boxes.reduce(|a, b| [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])])
}

/// Colore di un macro gruppo, dalla sua posizione in ordine alfabetico.
pub fn group_colour(group: Option<&String>, groups: &[String]) -> Option<&'static str> {
    const COLOURS: [&str; 6] = ["#6fc3ff", "#ff9d6b", "#8fe08a", "#e79bff", "#5fe3d0", "#ff8fa8"];
    groups.iter().position(|g| Some(g) == group).map(|k| COLOURS[k % COLOURS.len()])
}

/// Un colore acceso e diverso per ogni oggetto: l'angolo aureo allontana le tinte vicine.
fn false_colour(id: usize) -> String {
    format!("hsl({:.0} 95% 58%)", id as f64 * 137.508 % 360.0)
}

/// Il trascinamento in corso.
#[derive(Clone, Copy)]
enum Drag {
    /// sposta la foto; se non si muove è un clic su `hit`
    Pan { start: (f64, f64), last: (f64, f64), moved: bool, hit: Option<usize>, click: bool },
    Draw,
}

fn more(ev: &PointerEvent) -> bool {
    // AltGr non compare in alt_key
    ev.ctrl_key() || ev.shift_key() || ev.meta_key() || ev.get_modifier_state("AltGraph")
}

#[component]
pub fn Stage() -> impl IntoView {
    let ui = expect_context::<Ui>();
    let svg = NodeRef::<Svg>::new();
    let size = move || ui.shown.get().map_or((1.0, 1.0), |s| (s.width, s.height));
    let whole = move || {
        let (w, h) = size();
        [0.0, 0.0, w, h]
    };
    let view = ui.view;
    let room = RwSignal::new((1.0, 1.0)); // pixel a disposizione sullo schermo
    let drag = StoredValue::new(None::<Drag>);
    let line = RwSignal::new(None::<Stroke>); // il tratto che si sta facendo

    Effect::new(move || view.set(whole()));
    // isolare avvicina la foto agli oggetti scelti, e poi la rimette intera
    Effect::new(move |was: Option<bool>| {
        let ids = ui.selected.get();
        let on = ui.isolate.get() && !ids.is_empty();
        let b = ui.items.with_untracked(|i| bounds(i.iter().filter(|i| ids.contains(&i.id)).map(|i| i.bbox)));
        if let Some(b) = b.filter(|_| on) {
            view.set(around(b, size()));
        } else if was == Some(true) {
            view.set(whole());
        }
        on
    });
    Effect::new(move || {
        let Some(el) = svg.get() else { return };
        let target = el.clone();
        let cb = Closure::<dyn FnMut()>::new(move || {
            let r = target.get_bounding_client_rect();
            room.set((r.width().max(1.0), r.height().max(1.0)));
        });
        let seen = web_sys::ResizeObserver::new(cb.as_ref().unchecked_ref()).expect("ResizeObserver");
        seen.observe(&el);
        let held = StoredValue::new_local((seen, cb));
        on_cleanup(move || {
            held.with_value(|(seen, _)| seen.disconnect());
        });
    });

    // pixel dello schermo per pixel della foto, e dove comincia il riquadro
    let scale = move || {
        let ((rw, rh), v) = (room.get(), view.get());
        let k = (rw / v[2]).min(rh / v[3]);
        (k, (rw - v[2] * k) / 2.0, (rh - v[3] * k) / 2.0)
    };
    let in_photo = move |x: i32, y: i32| {
        let r = svg.get_untracked().map(|s| s.get_bounding_client_rect());
        let (left, top) = r.map_or((0.0, 0.0), |r| (r.left(), r.top()));
        let ((k, ox, oy), v) = (untrack(scale), view.get_untracked());
        ((f64::from(x) - left - ox) / k + v[0], (f64::from(y) - top - oy) / k + v[1])
    };
    let inside = move |(x, y): (f64, f64)| {
        let (w, h) = untrack(size);
        (x.clamp(0.0, w - 1.0), y.clamp(0.0, h - 1.0))
    };

    let down = move |ev: PointerEvent| {
        let (button, pen) = (ev.button(), ui.pen.get_untracked());
        let at = (f64::from(ev.client_x()), f64::from(ev.client_y()));
        if button == 1 || (button == 0 && (pen.is_none() || ev.shift_key())) {
            let hit = ev.target().and_then(|t| t.dyn_into::<web_sys::Element>().ok());
            let hit = hit.and_then(|e| e.get_attribute("data-id")?.parse().ok());
            drag.set_value(Some(Drag::Pan { start: at, last: at, moved: false, hit, click: button == 0 && pen.is_none() }));
        } else if let Some(pen) = pen.filter(|_| button == 0 || button == 2) {
            let on = button == 0 && !pen.erase;
            line.set(Some(Stroke { on, points: vec![inside(in_photo(ev.client_x(), ev.client_y()))] }));
            drag.set_value(Some(Drag::Draw));
        } else {
            return;
        }
        if let Some(s) = svg.get_untracked() {
            let _ = s.set_pointer_capture(ev.pointer_id());
        }
    };
    let moved = move |ev: PointerEvent| match drag.get_value() {
        Some(Drag::Pan { start, last, moved, hit, click }) => {
            let at = (f64::from(ev.client_x()), f64::from(ev.client_y()));
            let moved = moved || (at.0 - start.0).hypot(at.1 - start.1) > STILL;
            if moved {
                let k = untrack(scale).0;
                view.update(|v| *v = keep_in([v[0] - (at.0 - last.0) / k, v[1] - (at.1 - last.1) / k, v[2], v[3]], untrack(size)));
            }
            drag.set_value(Some(Drag::Pan { start, last: if moved { at } else { last }, moved, hit, click }));
        }
        Some(Drag::Draw) => {
            let p = inside(in_photo(ev.client_x(), ev.client_y()));
            line.update(|l| {
                if let Some(l) = l {
                    l.points.push(p);
                }
            });
        }
        None => {
            let hit = ev.target().and_then(|t| t.dyn_into::<web_sys::Element>().ok());
            let hit: Option<usize> = hit.and_then(|e| e.get_attribute("data-id")?.parse().ok());
            let hit: Vec<usize> = hit.filter(|_| ui.pen.with_untracked(Option::is_none)).into_iter().collect();
            if ui.hover.with_untracked(|h| *h != hit) {
                ui.hover.set(hit);
            }
        }
    };
    let up = move |ev: PointerEvent| {
        let was = drag.get_value();
        drag.set_value(None);
        match was {
            Some(Drag::Pan { moved: false, click: true, hit: Some(id), .. }) => ui.select(&[id], more(&ev)),
            Some(Drag::Pan { moved: false, click: true, hit: None, .. }) if !more(&ev) => {
                let (at, (w, h)) = (in_photo(ev.client_x(), ev.client_y()), untrack(size));
                if (0.0..w).contains(&at.0) && (0.0..h).contains(&at.1) {
                    ui.click_empty(at);
                }
            }
            Some(Drag::Draw) => {
                if let Some(l) = line.get_untracked() {
                    line.set(None);
                    let mut all = ui.strokes();
                    all.push(l);
                    ui.set_strokes(all);
                }
            }
            _ => {}
        }
    };
    let wheel = move |ev: WheelEvent| {
        ev.prevent_default();
        let at = in_photo(ev.client_x(), ev.client_y());
        let k = (-ev.delta_y() * if ev.delta_mode() == 1 { 0.05 } else { 0.0015 }).exp();
        view.update(|v| *v = zoom(*v, k, at, untrack(size)));
    };

    let href = move || ui.shown.get().map(|s| format!("/api/image?id={}", s.run));
    // i grandi sotto, così i piccoli restano cliccabili
    let shapes = Memo::new(move |_| {
        let mut s: Vec<(usize, u64, Arc<str>)> = ui.items.with(|i| i.iter().map(|i| (i.id, i.area, i.path.clone())).collect());
        s.sort_by_key(|&(id, area, _)| (std::cmp::Reverse(area), id));
        s
    });
    let colours = Memo::new(move |_| {
        ui.items.with(|items| {
            let g = inventory::groups(items);
            items.iter().filter_map(|i| Some((i.id, group_colour(i.group.as_ref(), &g)?))).collect::<std::collections::HashMap<_, _>>()
        })
    });
    let chosen = move || {
        let ids = ui.selected.get();
        ui.items.with(|i| i.iter().filter(|i| ids.contains(&i.id)).map(|i| i.path.to_string()).collect::<String>())
    };
    let alone = move || !ui.selected.with(Vec::is_empty) && ui.isolate.get();
    let drawn = move || {
        let mut all = ui.pen.with(|p| p.as_ref().map(|p| p.strokes.clone()).unwrap_or_default());
        all.extend(line.get());
        all.into_iter()
            .map(|s| {
                let mut d = String::new();
                for (k, (x, y)) in s.points.iter().enumerate() {
                    let _ = write!(d, "{}{x:.0} {y:.0}", if k == 0 { 'M' } else { 'L' });
                }
                // un punto solo: un tratto lungo zero con le punte tonde si vede
                d.push_str(if s.points.len() == 1 { "h0" } else { "" });
                view! { <path class=if s.on { "ink" } else { "ink minus" } d=d /> }
            })
            .collect_view()
    };
    let place = move || {
        let ids = ui.selected.get();
        let Some(b) = ui.items.with(|i| bounds(i.iter().filter(|i| ids.contains(&i.id)).map(|i| i.bbox))) else { return String::new() };
        let ((k, ox, oy), v, (rw, rh)) = (scale(), view.get(), room.get());
        let (wide, tall, gap) = (288.0, 300.0, 16.0);
        let (left, right) = ((b[0] - v[0]) * k + ox, (b[2] - v[0]) * k + ox);
        // a destra dell'oggetto, se non ci sta a sinistra, se no dove capita
        let x = if right + gap + wide <= rw { right + gap } else { left - gap - wide };
        let y = (b[1] - v[1]) * k + oy;
        format!("left:{:.0}px;top:{:.0}px", x.clamp(gap, (rw - wide - gap).max(gap)), y.clamp(88.0, (rh - tall - gap).max(88.0)))
    };

    view! {
        <div class="stage">
            <svg
                node_ref=svg
                class:drawing=move || ui.pen.with(Option::is_some)
                class:isolate=alone
                class:busy=move || ui.busy.get()
                viewBox=move || view.get().map(|v| v.to_string()).join(" ")
                on:pointerdown=down
                on:pointermove=moved
                on:pointerup=up
                on:pointerleave=move |_| ui.hover.set(vec![])
                on:contextmenu=move |ev| ev.prevent_default()
                on:wheel=wheel
            >
                <image class="photo" href=href width=move || size().0 height=move || size().1 />
                <Show when=alone>
                    <clipPath id="chosen"><path d=chosen /></clipPath>
                    <image href=href width=move || size().0 height=move || size().1 clip-path="url(#chosen)" />
                </Show>
                <g class="shapes">
                    <For each=move || shapes.get() key=|s| s.0 let((id, _, path))>
                        <g
                            class="shape"
                            class:selected=move || ui.selected.with(|s| s.contains(&id))
                            class:hover=move || ui.hover.with(|h| h.contains(&id))
                            style:--false=false_colour(id)
                            style:--line=move || colours.with(|c| c.get(&id).copied())
                        >
                            <path class="halo" d=path.to_string() />
                            <path class="line" data-id=id d=path.to_string() />
                        </g>
                    </For>
                </g>
                {move || ui.pen.with(|p| Some(view! { <path class="preview" d=p.as_ref()?.preview.as_ref()?.path.to_string() /> }))}
                {drawn}
            </svg>
            <Show when=move || !ui.selected.with(Vec::is_empty)>
                <div class="float" style=place><Card /></div>
            </Show>
        </div>
    }
}

/// I tasti dello zoom, nella barra in alto.
#[component]
pub fn Zoom() -> impl IntoView {
    let ui = expect_context::<Ui>();
    let size = move || ui.shown.get_untracked().map_or((1.0, 1.0), |s| (s.width, s.height));
    let step = move |k: f64| ui.view.update(|v| *v = zoom(*v, k, (v[0] + v[2] / 2.0, v[1] + v[3] / 2.0), size()));
    let fit = move |_| {
        let (w, h) = size();
        ui.view.set([0.0, 0.0, w, h]);
    };
    view! {
        <div class="bar zoom">
            <button type="button" title="Zoom out" aria-label="Zoom out" on:click=move |_| step(1.0 / 1.5)>"−"</button>
            <button type="button" title="Show the whole photo" on:click=fit>"Fit"</button>
            <button type="button" title="Zoom in" aria-label="Zoom in" on:click=move |_| step(1.5)>"+"</button>
        </div>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PHOTO: (f64, f64) = (4000.0, 3000.0);

    #[test]
    fn lo_zoom_tiene_fermo_il_punto() {
        let v = zoom([0.0, 0.0, 4000.0, 3000.0], 2.0, (1000.0, 1500.0), PHOTO);
        assert_eq!(v, [500.0, 750.0, 2000.0, 1500.0]);
        // mai più piccola della foto intera, mai oltre il massimo
        assert_eq!(zoom(v, 0.01, (3000.0, 0.0), PHOTO), [0.0, 0.0, 4000.0, 3000.0]);
        assert_eq!(zoom(v, 1e9, (0.0, 0.0), PHOTO)[2], 250.0);
    }

    #[test]
    fn il_riquadro_contiene_l_oggetto() {
        for b in [[0.0, 0.0, 100.0, 100.0], [3500.0, 100.0, 4000.0, 2900.0], [1000.0, 1000.0, 1010.0, 1400.0]] {
            let v = around(b, PHOTO);
            assert!(v[0] >= 0.0 && v[1] >= 0.0 && v[0] + v[2] <= 4000.0 && v[1] + v[3] <= 3000.0, "{v:?}");
            assert!(v[0] <= b[0] && v[1] <= b[1] && v[0] + v[2] >= b[2] && v[1] + v[3] >= b[3], "{v:?} {b:?}");
        }
    }
}
