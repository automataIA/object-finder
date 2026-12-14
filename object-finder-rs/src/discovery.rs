//! Stage 1 — cosa c'è nella scena (`discovery.py`).
//!
//! Il VLM (default LFM2.5-VL-3B) enumera i tipi di oggetto, non le istanze; la forma della risposta la vincola
//! `json_schema` (llama.cpp lo compila in GBNF), il contenuto si pulisce qui. Il server è
//! uno qualunque che parli l'API OpenAI: llama-server avviato da qui, o uno già attivo.

use crate::types::Error;
use crate::vocabulary::{Concept, Vocabulary};
use base64::Engine;
use image::RgbImage;
use serde_json::{Value, json};
use std::net::{IpAddr, TcpListener};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

const MAX_WORDS: usize = 3;

const PROMPT: &str = "List every distinct kind of physical object visible in this image.

Rules:
- One entry per KIND of object, not per instance. Do not count anything.
- Use the bare head noun, lowercase: \"box\", not \"cardboard shoe box\". Add a modifier \
only when the bare noun would be plainly wrong.
- Only name things you can actually see. Do not infer objects from context or from \
what usually accompanies them.
- Include small objects, partially hidden objects, objects lying on top of each other, \
and objects inside transparent or open containers.
- Every entry must be something that could be picked up and carried away on its own. If what you are looking at is attached to something larger, name the larger thing instead.
- Never read or transcribe text. A printed page is \"document\", whatever is written on it.
- Name objects, not materials, colours, surfaces, architecture, or flat printed markings such as what is drawn or written on a label or a package.";

/// Dove sta il VLM: `url` è la base OpenAI, `/v1` compreso. `model` serve ai server che
/// ne tengono più d'uno; `api_key` va solo nell'header.
pub struct Endpoint {
    pub url: String,
    pub model: Option<String>,
    pub api_key: Option<String>,
}

impl Endpoint {
    /// Le foto restano su questa macchina o in LAN? Un nome diverso da `localhost` conta
    /// come remoto: risolverlo qui non direbbe dove finisce davvero la foto.
    pub fn is_local(&self) -> bool {
        let host = self.url.split_once("://").map_or(self.url.as_str(), |(_, r)| r);
        let host = host.split(['/', '?', '#']).next().unwrap_or_default();
        let host = host.rsplit_once('@').map_or(host, |(_, h)| h);
        let host = match host.strip_prefix('[') {
            Some(v6) => v6.split(']').next().unwrap_or_default(),
            None => host.split(':').next().unwrap_or_default(),
        };
        if host.eq_ignore_ascii_case("localhost") {
            return true;
        }
        match host.parse::<IpAddr>() {
            Ok(IpAddr::V4(ip)) => ip.is_loopback() || ip.is_private() || ip.is_link_local(),
            Ok(IpAddr::V6(ip)) => ip.is_loopback() || ip.is_unique_local() || ip.is_unicast_link_local(),
            Err(_) => false,
        }
    }
}

/// Una GPU come la elenca `llama-server --list-devices`.
#[derive(Debug, Clone, PartialEq)]
pub struct Gpu {
    /// `CUDA`, `Vulkan`, …
    pub backend: String,
    pub name: String,
    pub total_mib: u64,
    pub free_mib: u64,
}

/// Il `llama-server` scelto e le GPU che vede.
pub struct Llama {
    pub path: PathBuf,
    pub gpus: Vec<Gpu>,
    /// c'era una build CUDA ma non ha trovato GPU (niente NVIDIA, o driver troppo vecchio)
    pub cuda_unusable: bool,
}

/// `  CUDA0: NVIDIA GeForce RTX 4070 (11875 MiB, 11710 MiB free)`
fn parse_device(line: &str) -> Option<Gpu> {
    let (id, rest) = line.trim().split_once(": ")?;
    let (name, mem) = rest.rsplit_once(" (")?;
    let (total, free) = mem.strip_suffix(" MiB free)")?.split_once(" MiB, ")?;
    Some(Gpu {
        backend: id.trim_end_matches(|c: char| c.is_ascii_digit()).to_string(),
        name: name.to_string(),
        total_mib: total.parse().ok()?,
        free_mib: free.parse().ok()?,
    })
}

fn list_devices(server: &Path) -> Vec<Gpu> {
    let Ok(out) = Command::new(server).arg("--list-devices").stdin(Stdio::null()).output() else {
        return Vec::new();
    };
    String::from_utf8_lossy(&out.stdout).lines().filter_map(parse_device).collect()
}

/// I `llama-server` possibili, in ordine di preferenza: quelli del pacchetto (CUDA, poi
/// Vulkan), quello accanto all'eseguibile, poi il `PATH`. Vince il primo che vede una GPU.
fn find_engine() -> Result<Llama, String> {
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let dir = exe.parent().unwrap_or(Path::new("."));
    let lib = dir.join("../lib/llama");
    let path = std::env::var_os("PATH").unwrap_or_default();
    let cuda = lib.join("cuda/llama-server");
    let candidates = [cuda.clone(), lib.join("vulkan/llama-server"), dir.join("llama-server")]
        .into_iter()
        .chain(std::env::split_paths(&path).map(|d| d.join("llama-server")));
    let mut cuda_unusable = false;
    for c in candidates.filter(|p| p.is_file()) {
        let gpus = list_devices(&c);
        if !gpus.is_empty() {
            return Ok(Llama { path: c, gpus, cuda_unusable });
        }
        cuda_unusable |= c == cuda;
    }
    Err("llama-server not found, or it sees no graphics card: put it next to \
         object-finder-rs or on the PATH (https://github.com/ggml-org/llama.cpp/releases)"
        .into())
}

/// Il motore della discovery, cercato una volta sola.
pub fn engine() -> Result<&'static Llama, Error> {
    static ENGINE: std::sync::OnceLock<Result<Llama, String>> = std::sync::OnceLock::new();
    ENGINE.get_or_init(find_engine).as_ref().map_err(|e| e.clone().into())
}

/// llama-server avviato su una porta libera e fermato al drop: lo stage 2 vuole la VRAM.
pub struct LlamaServer {
    child: Child,
    pub endpoint: Endpoint,
}

impl LlamaServer {
    pub fn start(model: &Path, mmproj: &Path) -> Result<Self, Error> {
        // la porta la sceglie il kernel: sulla 8080 rispondeva un'altra applicazione
        let port = TcpListener::bind("127.0.0.1:0")?.local_addr()?.port();
        let mut cmd = Command::new(&engine()?.path);
        cmd.arg("-m").arg(model).arg("--mmproj").arg(mmproj);
        // prompt cache in RAM a 1 GiB: gli 8 di default non servono, 0 fa cadere il server
        cmd.args(["-ngl", "99", "-c", "8192", "--port", &port.to_string(), "--host", "127.0.0.1", "--cache-ram", "1024"]);
        eprintln!("starting llama-server: {cmd:?}");
        // muore col thread che lo lancia: la UI tiene il server vivo fra i clic e, se esce
        // per inattività o per un segnale, il Drop non gira
        // SAFETY: prctl è async-signal-safe e non tocca memoria del padre
        unsafe {
            std::os::unix::process::CommandExt::pre_exec(&mut cmd, || {
                match libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) {
                    0 => Ok(()),
                    _ => Err(std::io::Error::last_os_error()),
                }
            });
        }
        let child = cmd.stdout(Stdio::null()).stderr(Stdio::null()).spawn()?;
        let url = format!("http://127.0.0.1:{port}");
        let mut server = Self { child, endpoint: Endpoint { url: format!("{url}/v1"), model: None, api_key: None } };
        let agent: ureq::Agent = ureq::Agent::config_builder().timeout_global(Some(Duration::from_secs(2))).build().into();
        let deadline = Instant::now() + Duration::from_secs(180);
        loop {
            if let Some(status) = server.child.try_wait()? {
                return Err(format!("llama-server died while starting ({status})").into());
            }
            // pronto = 200 **e** il corpo di llama-server, non un 200 qualunque
            let ready = agent
                .get(format!("{url}/health"))
                .call()
                .ok()
                .and_then(|mut r| r.body_mut().read_json::<Value>().ok())
                .is_some_and(|v| v["status"] == "ok");
            if ready {
                break;
            }
            if Instant::now() > deadline {
                return Err("llama-server not ready within 180s".into());
            }
            std::thread::sleep(Duration::from_secs(1));
        }
        eprintln!("llama-server ready on {url}");
        Ok(server)
    }
}

impl Drop for LlamaServer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        eprintln!("llama-server stopped");
    }
}

/// JPEG q95 4:2:0 con libjpeg-turbo, gli stessi byte di `img.save(..., quality=95)` di Pillow.
pub fn data_url(img: &RgbImage) -> Result<String, Error> {
    let jpeg = turbojpeg::compress_image(img, 95, turbojpeg::Subsamp::Sub2x2)?;
    Ok(format!("data:image/jpeg;base64,{}", base64::engine::general_purpose::STANDARD.encode(&*jpeg)))
}

/// La grammatica garantisce la forma, non il contenuto.
fn clean(raw: &[String]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for s in raw {
        let s = s.to_lowercase();
        let p = s.trim().trim_matches(['.', ',', ';', ':']).split_whitespace().collect::<Vec<_>>().join(" ");
        // `^[a-z]+(?: [a-z]+)*$`: dopo lo split/join gli spazi sono già singoli e interni
        let word = !p.is_empty() && p.bytes().all(|b| b.is_ascii_lowercase() || b == b' ');
        if word && p.split(' ').count() <= MAX_WORDS && !out.contains(&p) {
            out.push(p);
        }
    }
    out
}

/// Frasi di una risposta con le stesse prime due parole oltre le quali è un loop.
const LOOP: usize = 5;

/// Il loop della decodifica greedy: `usb cable tie`, `usb cable clip`, `usb cable holder`…
/// (17 in una risposta di Qwen3-VL-8B su una scrivania, 45 `plastic container …` su D2S),
/// dove i gruppi veri non superano 3 (`coffee bean`, `coffee bean bag`, `coffee bean
/// package`). Da `LOOP` frasi in su con le stesse prime due parole resta la più corta.
fn drop_loops(phrases: Vec<String>) -> Vec<String> {
    let head = |p: &str| p.splitn(3, ' ').take(2).collect::<Vec<_>>().join(" ");
    let mut groups: std::collections::HashMap<String, Vec<&String>> = std::collections::HashMap::new();
    for p in phrases.iter().filter(|p| p.contains(' ')) {
        groups.entry(head(p)).or_default().push(p);
    }
    let keep: std::collections::HashMap<String, &String> = groups
        .into_iter()
        .filter(|(_, v)| v.len() >= LOOP)
        .map(|(k, v)| {
            eprintln!("loop in the VLM answer: {} phrases starting with '{k}', kept one", v.len());
            let shortest = *v.iter().min_by_key(|p| p.len()).expect("gruppo non vuoto");
            (k, shortest)
        })
        .collect();
    phrases.iter().filter(|p| keep.get(&head(p)).is_none_or(|k| *k == *p)).cloned().collect()
}

/// Le stringhe tra virgolette di una risposta troncata, `re.findall(r'"([^"]*)"')`.
fn quoted(s: &str) -> Vec<String> {
    let parts: Vec<&str> = s.split('"').collect();
    parts.iter().skip(1).step_by(2).take(parts.len().saturating_sub(1) / 2).map(|p| p.to_string()).collect()
}

/// Una domanda su un'immagine, risposta vincolata da `schema`: la `choice` del server.
fn chat(agent: &ureq::Agent, ep: &Endpoint, img: &RgbImage, prompt: &str, schema: Option<Value>, max_tokens: u32) -> Result<Value, Error> {
    let mut body = json!({
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": data_url(img)?}},
            {"type": "text", "text": prompt},
        ]}],
        // greedy: presence_penalty toglieva oggetti veri, il sampling ne inventava
        "temperature": 0.0,
        "max_tokens": max_tokens,
    });
    if let Some(schema) = schema {
        body["response_format"] = json!({"type": "json_schema", "json_schema": {"name": "answer", "strict": true, "schema": schema}});
    }
    if let Some(m) = &ep.model {
        body["model"] = json!(m);
    }
    let mut req = agent.post(format!("{}/chat/completions", ep.url));
    if let Some(k) = &ep.api_key {
        req = req.header("Authorization", format!("Bearer {k}"));
    }
    let mut r: Value = req.send_json(&body)?.body_mut().read_json()?;
    Ok(r["choices"][0].take())
}

fn ask(agent: &ureq::Agent, ep: &Endpoint, img: &RgbImage) -> Result<Vec<String>, Error> {
    let schema = json!({
        "type": "object",
        "properties": {"objects": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 60}},
        "required": ["objects"],
        "additionalProperties": false,
    });
    let choice = &chat(agent, ep, img, PROMPT, Some(schema), 1024)?;
    let content = choice["message"]["content"].as_str().ok_or("VLM response without content")?;
    let objects: Vec<String> = match serde_json::from_str::<Value>(content) {
        Ok(v) => serde_json::from_value(v.get("objects").cloned().unwrap_or(json!([])))?,
        Err(_) => {
            // troncata a max_tokens da un loop: si tengono le voci chiuse ([0] è la chiave)
            let got: Vec<String> = quoted(content).into_iter().skip(1).collect();
            eprintln!("VLM response is not JSON (finish_reason {}): {} entries recovered", choice["finish_reason"], got.len());
            got
        }
    };
    Ok(drop_loops(clean(&objects)))
}

/// Il nome dell'oggetto al centro di `img` (il ritaglio attorno a un clic), già pulito
/// come le phrase della discovery; `None` se il VLM non dà un nome valido.
pub fn name(ep: &Endpoint, img: &RgbImage) -> Result<Option<String>, Error> {
    const ASK: &str = "What is the object in the middle of this picture? Answer with its name only: \
the bare head noun, lowercase, like \"box\" or \"screwdriver\". Add a modifier only when the bare \
noun would be plainly wrong. Never read or transcribe text.";
    let agent: ureq::Agent = ureq::Agent::config_builder().timeout_global(Some(Duration::from_secs(120))).build().into();
    // testo libero: con lo schema JSON il modello a volte riempie i token di spazi
    let choice = chat(&agent, ep, img, ASK, None, 16)?;
    let content = choice["message"]["content"].as_str().ok_or("VLM response without content")?;
    let line = content.lines().next().unwrap_or_default();
    let raw = Some(line.trim_matches(|c: char| !c.is_alphanumeric()).to_lowercase()).filter(|s| !s.is_empty());
    Ok(raw.and_then(|n| clean(&[n]).pop()))
}

/// Unione delle phrase di full + tile, risolte contro il vocabolario. Una passata alla
/// volta: in parallelo il decode in batch cambia i numeri e il greedy diverge.
pub fn discover(
    img: &RgbImage,
    crops: &[RgbImage],
    vocab: &mut Vocabulary,
    ep: &Endpoint,
    on_pass: &mut dyn FnMut(usize, usize),
) -> Result<Vec<Concept>, Error> {
    let agent: ureq::Agent = ureq::Agent::config_builder().timeout_global(Some(Duration::from_secs(600))).build().into();
    let mut phrases: Vec<String> = Vec::new();
    for (i, im) in std::iter::once(img).chain(crops).enumerate() {
        let got: Vec<String> = ask(&agent, ep, im)?.into_iter().filter(|p| !vocab.ignores(p)).collect();
        let new: Vec<String> = got.iter().filter(|p| !phrases.contains(p)).cloned().collect();
        eprintln!("pass {i}/{}: {} phrases, {} new", crops.len(), got.len(), new.len());
        phrases.extend(new);
        on_pass(i + 1, crops.len() + 1);
    }
    let mut concepts: Vec<Concept> = Vec::new();
    for p in &phrases {
        let c = vocab.resolve(p);
        if !concepts.contains(&c) {
            concepts.push(c);
        }
    }
    eprintln!(
        "{} phrases → {} concepts ({} new)",
        phrases.len(),
        concepts.len(),
        concepts.iter().filter(|c| c.discovered).count()
    );
    Ok(concepts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn righe_di_list_devices() {
        let g = parse_device("  Vulkan0: AMD Ryzen 5 7600 (RADV RAPHAEL_MENDOCINO) (16110 MiB, 12302 MiB free)");
        assert_eq!(
            g,
            Some(Gpu {
                backend: "Vulkan".into(),
                name: "AMD Ryzen 5 7600 (RADV RAPHAEL_MENDOCINO)".into(),
                total_mib: 16110,
                free_mib: 12302
            })
        );
        assert_eq!(parse_device("  CUDA0: NVIDIA GeForce RTX 4070 (11875 MiB, 11710 MiB free)").unwrap().backend, "CUDA");
        assert_eq!(parse_device("Available devices:"), None);
        assert_eq!(parse_device("  (none)"), None);
    }

    #[test]
    fn pulizia_come_python() {
        let raw = ["Box.", "  tape   measure ", "box", "USB-C cable", "a b c d", "", "screw;", "ñandú"];
        let raw: Vec<String> = raw.iter().map(|s| s.to_string()).collect();
        assert_eq!(clean(&raw), ["box", "tape measure", "screw"]);
    }

    #[test]
    fn loop_ridotto_alla_frase_piu_corta() {
        let v = |s: &[&str]| s.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        let got = drop_loops(v(&[
            "box", "usb cable tie", "usb cable", "usb cable clip", "usb cable holder", "usb cable wrap", "pen",
        ]));
        assert_eq!(got, v(&["box", "usb cable", "pen"]));
        // senza la frase base resta la più corta del gruppo
        let got = drop_loops(v(&["usb cable holder", "usb cable tie", "usb cable clip", "usb cable wrap", "usb cable bundle"]));
        assert_eq!(got, v(&["usb cable tie"]));
    }

    #[test]
    fn gruppo_vero_sotto_soglia_intatto() {
        let v = |s: &[&str]| s.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        let p = v(&["coffee bean", "coffee bean bag", "coffee bean package", "plastic cup", "plastic lid", "plastic"]);
        assert_eq!(drop_loops(p.clone()), p);
    }

    #[test]
    fn voci_chiuse_di_una_risposta_troncata() {
        assert_eq!(quoted(r#"{"objects": ["box", "pen", "tap"#), ["objects", "box", "pen"]);
    }

    #[test]
    fn locale_o_remoto() {
        let ep = |u: &str| Endpoint { url: u.into(), model: None, api_key: None };
        for u in ["http://localhost:11434/v1", "http://127.0.0.1:8080/v1", "http://192.168.1.4/v1", "http://[::1]:80/v1"] {
            assert!(ep(u).is_local(), "{u}");
        }
        for u in ["https://api.example.com/v1", "http://8.8.8.8/v1", "http://myhost:80/v1"] {
            assert!(!ep(u).is_local(), "{u}");
        }
    }
}
