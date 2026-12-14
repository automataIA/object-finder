//! I pesi, scaricati da Hugging Face al primo uso nella cache HF (quella di `hf download`)
//! e alle revisioni fissate: solo i file che la pipeline legge, ciascuno verificato.

use crate::types::Error;
use sha2::{Digest, Sha256};
use std::io::{ErrorKind, Read, Write};
use std::path::PathBuf;

/// Un file di un repo HF a una revisione fissata; `sha256` è l'oid LFS, `None` per i file
/// piccoli tenuti in git (si controlla solo la dimensione).
pub struct File {
    pub repo: &'static str,
    pub rev: &'static str,
    pub path: &'static str,
    pub size: u64,
    pub sha256: Option<&'static str>,
}

const SAM_REPO: &str = "Autognosi/sam3-onnx-vulkan";
const SAM_REV: &str = "0e5e14e5c203d5eba4e300e5d445655612647575";
const LFM_REPO: &str = "LiquidAI/LFM2.5-VL-3B-GGUF";
const LFM_REV: &str = "6f730e9a2c454e8af9adc29db58e638e01e5957f";
const QWEN_REPO: &str = "unsloth/Qwen3-VL-8B-Instruct-GGUF";
const QWEN_REV: &str = "b93a7ee713758252c555be4210c00540df954dc2";

const fn sam(path: &'static str, size: u64, sha256: Option<&'static str>) -> File {
    File { repo: SAM_REPO, rev: SAM_REV, path, size, sha256 }
}

const fn lfm(path: &'static str, size: u64, sha256: &'static str) -> File {
    File { repo: LFM_REPO, rev: LFM_REV, path, size, sha256: Some(sha256) }
}

const fn qwen(path: &'static str, size: u64, sha256: &'static str) -> File {
    File { repo: QWEN_REPO, rev: QWEN_REV, path, size, sha256: Some(sha256) }
}

/// SAM 3 int8, percorso testo: quello della pipeline.
pub const SAM: [File; 7] = [
    sam("vision_encoder/model.onnx", 5123765, Some("5a0db8c68e3d6b8eaccda14cba5ee446ca7f91d6b69df3c87994674ff55af684")),
    sam("vision_encoder/model.onnx.data", 460361728, Some("88957e8af6d754282fa703b222771a7a95ee908b0d2327c591813cb2e51f2069")),
    sam("text_encoder/model.onnx", 2774522, Some("c87a618cbd100d5d300e712ac9348f4803eb264a5742d554a46991af15b8b4e1")),
    sam("text_encoder/model.onnx.data", 506046464, Some("dcbb5a50fe4a0c9f80b680474361c2a20209fb34cabbcc026dd74f99ed55e97b")),
    sam("detector/model.onnx", 2087748, Some("1b71eb8624134beb1267ffdfacf9b342f8760cfcb82fb0017a71ee16e86dbdd6")),
    sam("detector/model.onnx.data", 30347648, Some("cc9a952b6e39a4676b073e324e6d75ca380a2db6949525293559594f4cbac594")),
    sam("tokenizer/tokenizer.json", 3642073, None),
];

/// SAM 3 int8, percorso a punti: un oggetto dal clic sulla pagina.
pub const SAM_POINTS: [File; 4] = [
    sam("tracker_vision_encoder/model.onnx", 5028195, Some("61b49cb0d4f6e717cab46ade4927d8b0c5c06fe07945d3d97f0647f9bf9b914c")),
    sam("tracker_vision_encoder/model.onnx.data", 481285120, Some("57956fc9436339a2ed01099b9675471e71a981cf093f7df1b282c25818cb272d")),
    sam("prompt_decoder/model.onnx", 677693, Some("e10322171a39d5c8e62a13d97bd27937b353b50912909727b993ae70a4af4b91")),
    sam("prompt_decoder/model.onnx.data", 9775104, Some("70eb7ff40b3e8ca3110f1628b92e01a88ca4d2cf61ff6767a839f6b80e2308e2")),
];

/// LFM2.5-VL-3B Q8_0 e il suo proiettore visivo, la discovery di default.
pub const LFM: [File; 2] = [
    lfm("LFM2.5-VL-3B-Q8_0.gguf", 2874779680, "69b49ceddf61c65cce4a8938a0791c364a8d38cd2d87db2ca7ea359232a8b17e"),
    lfm("mmproj-LFM2.5-VL-3B-F16.gguf", 853993952, "74c4b2c095913be3cccce10aefe3b5d6f73aa7b4a15d49a8b68d97c229f8b922"),
];

/// Qwen3-VL-8B-Instruct Q6_K e il suo proiettore, la discovery di qualità (`--quality`): sulle
/// scrivanie F1 0.775 contro 0.623 di LFM, discovery 2–3 volte più lenta, 9.5 GB di VRAM
/// di picco.
pub const QWEN: [File; 2] = [
    qwen("Qwen3-VL-8B-Instruct-Q6_K.gguf", 6725901152, "2f963d09b4c7485df9bfd4ac4d7ce192cc9cc004a45555b605eeb0a7a83f0057"),
    qwen("mmproj-F16.gguf", 1159030336, "d406d03ebabefdef86a2c86bf0c1b65f9e046f7a81c218f25de4931b46a07fc4"),
];

/// La cache di Hugging Face: `$HF_HUB_CACHE`, poi `$HF_HOME/hub`, poi `~/.cache/huggingface/hub`.
fn hub() -> Result<PathBuf, Error> {
    Ok(match (std::env::var_os("HF_HUB_CACHE"), std::env::var_os("HF_HOME")) {
        (Some(c), _) => PathBuf::from(c),
        (None, Some(h)) => PathBuf::from(h).join("hub"),
        (None, None) => PathBuf::from(std::env::var_os("HOME").ok_or("HOME is not set")?).join(".cache/huggingface/hub"),
    })
}

/// Lo snapshot di `repo@rev` nella cache, dove `hf download` mette i file.
fn snapshot(repo: &str, rev: &str) -> Result<PathBuf, Error> {
    Ok(hub()?.join(format!("models--{}", repo.replace('/', "--"))).join("snapshots").join(rev))
}

pub fn path(f: &File) -> Result<PathBuf, Error> {
    Ok(snapshot(f.repo, f.rev)?.join(f.path))
}

pub fn sam_root() -> Result<PathBuf, Error> {
    snapshot(SAM_REPO, SAM_REV)
}

fn present(f: &File) -> Result<bool, Error> {
    Ok(std::fs::metadata(path(f)?).is_ok_and(|m| m.len() == f.size))
}

fn missing<'a>(files: &[&'a File]) -> Result<Vec<&'a File>, Error> {
    let mut out = Vec::new();
    for &f in files {
        if !present(f)? {
            out.push(f);
        }
    }
    Ok(out)
}

/// Byte ancora da scaricare.
pub fn missing_bytes(files: &[&File]) -> Result<u64, Error> {
    Ok(missing(files)?.iter().map(|f| f.size).sum())
}

/// La cache dei modelli e i byte liberi sul suo disco (della prima cartella che esiste
/// risalendo, se la cache non c'è ancora).
pub fn free_space() -> Result<(PathBuf, u64), Error> {
    let hub = hub()?;
    let dir = hub.ancestors().find(|d| d.is_dir()).ok_or("no existing folder")?;
    let c = std::ffi::CString::new(dir.as_os_str().as_encoded_bytes())?;
    // SAFETY: `c` è una stringa C valida, `st` è una struttura da riempire
    let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
    if unsafe { libc::statvfs(c.as_ptr(), &raw mut st) } != 0 {
        return Err(std::io::Error::last_os_error().into());
    }
    Ok((hub, st.f_bavail * st.f_frsize))
}

/// Scarica i file che mancano; `progress(fatti, totale)` in byte, sul solo mancante.
pub fn ensure(files: &[&File], progress: &mut dyn FnMut(u64, u64)) -> Result<(), Error> {
    let missing = missing(files)?;
    let total: u64 = missing.iter().map(|f| f.size).sum();
    if total == 0 {
        return Ok(());
    }
    eprintln!("downloading {:.1} GB of models into {}", total as f64 / 1e9, hub()?.display());
    let mut base = 0;
    for f in missing {
        download(f, &mut |n| progress(base + n, total)).map_err(|e| match e.downcast_ref::<std::io::Error>() {
            Some(io) if io.kind() == ErrorKind::StorageFull => format!(
                "disk full while downloading {}: {:.1} GB of free space needed in {}",
                f.path,
                total as f64 / 1e9,
                hub().map(|h| h.display().to_string()).unwrap_or_default()
            )
            .into(),
            _ => e,
        })?;
        base += f.size;
    }
    Ok(())
}

/// Un file in `<dest>.part`, ripreso da dove si era fermato, poi verificato e rinominato.
fn download(f: &File, progress: &mut dyn FnMut(u64)) -> Result<(), Error> {
    let dest = path(f)?;
    let part = dest.with_extension(format!("{}.part", dest.extension().and_then(|e| e.to_str()).unwrap_or("")));
    std::fs::create_dir_all(dest.parent().ok_or("path without a folder")?)?;
    let mut hasher = Sha256::new();
    let mut have = std::fs::metadata(&part).map_or(0, |m| m.len());
    if have > f.size {
        have = 0;
    }
    if have > 0 {
        // il pezzo già scaricato entra nell'hash prima di continuare
        let mut old = std::fs::File::open(&part)?.take(have);
        let mut buf = vec![0u8; 1 << 20];
        loop {
            let n = old.read(&mut buf)?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
        }
    }
    let url = format!("https://huggingface.co/{}/resolve/{}/{}", f.repo, f.rev, f.path);
    eprintln!("downloading {url}");
    let mut resp = if have < f.size {
        let mut req = ureq::get(&url);
        if have > 0 {
            req = req.header("Range", format!("bytes={have}-"));
        }
        Some(req.call().map_err(|e| format!("download of {} failed: {e}", f.path))?)
    } else {
        None
    };
    let mut out = std::fs::OpenOptions::new().create(true).append(true).open(&part)?;
    if let Some(r) = &resp
        && have > 0
        && r.status() != 206
    {
        // il server ha ignorato il Range: si riparte da zero
        out.set_len(0)?;
        hasher = Sha256::new();
        have = 0;
    }
    if let Some(r) = resp.as_mut() {
        let mut reader = r.body_mut().as_reader();
        let mut buf = vec![0u8; 1 << 20];
        progress(have);
        loop {
            let n = reader.read(&mut buf)?;
            if n == 0 {
                break;
            }
            out.write_all(&buf[..n])?;
            hasher.update(&buf[..n]);
            have += n as u64;
            progress(have);
        }
    }
    out.sync_all()?;
    let bad = |why: String| -> Error {
        let _ = std::fs::remove_file(&part);
        format!("{}: {why}, try again", f.path).into()
    };
    if have != f.size {
        return Err(bad(format!("{have} bytes instead of {}", f.size)));
    }
    if let Some(want) = f.sha256 {
        let got: String = hasher.finalize().iter().map(|b| format!("{b:02x}")).collect();
        if got != want {
            return Err(bad(format!("sha256 {got} instead of {want}")));
        }
    }
    std::fs::rename(&part, &dest)?;
    Ok(())
}

