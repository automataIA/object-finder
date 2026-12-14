//! Il suono di fine lavoro, e il titolo della scheda se la pagina non è in vista.

use leptos::ev;
use leptos::prelude::*;
use wasm_bindgen::JsValue;
use web_sys::AudioContext;

#[derive(Clone, Copy)]
pub struct Sound(StoredValue<Option<AudioContext>, LocalStorage>);

impl Default for Sound {
    fn default() -> Self {
        let _ = window_event_listener(ev::visibilitychange, |_| {
            if !document().hidden() {
                document().set_title("Object Finder");
            }
        });
        Self(StoredValue::new_local(None))
    }
}

impl Sound {
    /// Il browser fa suonare solo dopo un gesto dell'utente: si chiama quando sceglie la foto.
    pub fn arm(self) {
        self.0.update_value(|a| {
            if a.is_none() {
                *a = AudioContext::new().ok();
            }
        });
    }

    /// Due note salendo a fine lavoro, una bassa se fallisce.
    pub fn chime(self, ok: bool) {
        if document().hidden() {
            document().set_title(if ok { "✓ Done · Object Finder" } else { "✕ Error · Object Finder" });
        }
        self.0.with_value(|a| {
            if let Some(a) = a {
                let notes: &[f32] = if ok { &[660.0, 880.0] } else { &[220.0] };
                for (k, &hz) in notes.iter().enumerate() {
                    let _ = note(a, hz, a.current_time() + k as f64 * 0.18); // senza suono si va avanti
                }
            }
        });
    }
}

fn note(a: &AudioContext, hz: f32, t0: f64) -> Result<(), JsValue> {
    let (o, g) = (a.create_oscillator()?, a.create_gain()?);
    o.frequency().set_value(hz);
    g.gain().set_value_at_time(0.0001, t0)?;
    g.gain().exponential_ramp_to_value_at_time(0.25, t0 + 0.02)?;
    g.gain().exponential_ramp_to_value_at_time(0.0001, t0 + 0.5)?;
    o.connect_with_audio_node(&g)?;
    g.connect_with_audio_node(&a.destination())?;
    o.start_with_when(t0)?;
    o.stop_with_when(t0 + 0.55)
}
