//! Lo storico delle foto analizzate, su disco: `$XDG_DATA_HOME/object-finder/photos/<id>/`,
//! o `~/.local/share/…`. L'id è il momento dell'analisi in millisecondi. In ogni cartella:
//!
//! - `original.jpg` o `.png`: il file scelto dall'utente, com'era;
//! - `view.jpg`, `thumb.jpg`: la foto per la pagina e la miniatura;
//! - `result.json`: gli oggetti trovati; `edits.json`: gli stessi dopo le correzioni;
//! - `masks.json`: id → maschera, comprese quelle nate dalle correzioni;
//! - `meta.json`: titolo, gruppo, numero di oggetti.

use crate::rle::Rle;
use crate::types::Error;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::os::unix::fs::DirBuilderExt;
use std::path::{Path, PathBuf};

pub type Masks = HashMap<usize, Rle>;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Meta {
    pub title: String,
    pub group: Option<String>,
    pub count: usize,
}

pub struct Library(PathBuf);

impl Library {
    pub fn open() -> Result<Self, Error> {
        let data = match std::env::var_os("XDG_DATA_HOME").filter(|d| !d.is_empty()) {
            Some(d) => PathBuf::from(d),
            None => PathBuf::from(std::env::var_os("HOME").ok_or("HOME is not set")?).join(".local/share"),
        };
        Self::at(data.join("object-finder/photos"))
    }

    /// Le foto di casa non sono affare degli altri utenti del computer: 0700.
    fn at(root: PathBuf) -> Result<Self, Error> {
        std::fs::DirBuilder::new().recursive(true).mode(0o700).create(&root)?;
        Ok(Self(root))
    }

    pub fn path(&self, id: u64, file: &str) -> PathBuf {
        self.0.join(id.to_string()).join(file)
    }

    /// Una foto nuova: la cartella appare solo quando è completa.
    pub fn add(&self, id: u64, meta: &Meta, masks: &Masks, files: &[(&str, &[u8])]) -> Result<(), Error> {
        let tmp = self.0.join("new");
        if tmp.exists() {
            std::fs::remove_dir_all(&tmp)?; // resto di un programma chiuso a metà
        }
        std::fs::create_dir(&tmp)?;
        for (name, data) in files {
            std::fs::write(tmp.join(name), data)?;
        }
        std::fs::write(tmp.join("masks.json"), serde_json::to_vec(masks)?)?;
        std::fs::write(tmp.join("meta.json"), serde_json::to_vec(meta)?)?;
        std::fs::rename(tmp, self.0.join(id.to_string()))?;
        Ok(())
    }

    pub fn meta(&self, id: u64) -> Result<Meta, Error> {
        Ok(serde_json::from_slice(&std::fs::read(self.path(id, "meta.json"))?)?)
    }

    pub fn set_meta(&self, id: u64, meta: &Meta) -> Result<(), Error> {
        write(&self.path(id, "meta.json"), &serde_json::to_vec(meta)?)
    }

    pub fn masks(&self, id: u64) -> Result<Masks, Error> {
        Ok(serde_json::from_slice(&std::fs::read(self.path(id, "masks.json"))?)?)
    }

    pub fn set_masks(&self, id: u64, masks: &Masks) -> Result<(), Error> {
        write(&self.path(id, "masks.json"), &serde_json::to_vec(masks)?)
    }

    /// Le correzioni: l'elenco degli oggetti nel formato della pagina.
    pub fn set_edits(&self, id: u64, edits: &[u8]) -> Result<(), Error> {
        let count = serde_json::from_slice::<Vec<Value>>(edits)?.len();
        write(&self.path(id, "edits.json"), edits)?;
        self.set_meta(id, &Meta { count, ..self.meta(id)? })
    }

    pub fn remove(&self, id: u64) -> Result<(), Error> {
        Ok(std::fs::remove_dir_all(self.0.join(id.to_string()))?)
    }

    /// Tutte le foto, dalla più recente.
    pub fn list(&self) -> Result<Vec<Value>, Error> {
        let mut ids: Vec<u64> = std::fs::read_dir(&self.0)?.filter_map(|e| e.ok()?.file_name().to_str()?.parse().ok()).collect();
        ids.sort_unstable_by(|a, b| b.cmp(a));
        let mut out = Vec::with_capacity(ids.len());
        for id in ids {
            match self.meta(id) {
                Ok(m) => out.push(json!({"id": id, "title": m.title, "group": m.group, "count": m.count})),
                Err(e) => eprintln!("photo {id} in the history is unreadable: {e}"),
            }
        }
        Ok(out)
    }
}

/// Mai un file a metà, anche se il programma si chiude qui.
fn write(path: &Path, data: &[u8]) -> Result<(), Error> {
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, data)?;
    Ok(std::fs::rename(tmp, path)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn una_foto_va_e_torna() {
        let root = std::env::temp_dir().join(format!("object-finder-test-{}", std::process::id()));
        let lib = Library::at(root.clone()).unwrap();
        let meta = Meta { title: "desk".into(), group: None, count: 2 };
        let masks = Masks::from([(3, Rle::encode(&[true, false, true, true], 2, 2))]);
        lib.add(10, &meta, &masks, &[("result.json", b"[]")]).unwrap();
        lib.add(20, &meta, &masks, &[]).unwrap();
        assert_eq!(lib.masks(10).unwrap(), masks);

        lib.set_meta(10, &Meta { group: Some("Living room".into()), ..meta }).unwrap();
        lib.set_edits(10, br#"[{"id":1}]"#).unwrap();
        assert!(lib.set_edits(10, b"{}").is_err());
        let list = lib.list().unwrap();
        assert_eq!(list[0]["id"], 20);
        assert_eq!(list[1], json!({"id": 10, "title": "desk", "group": "Living room", "count": 1}));

        lib.remove(10).unwrap();
        assert!(lib.meta(10).is_err() && lib.list().unwrap().len() == 1);
        std::fs::remove_dir_all(root).unwrap();
    }
}
