//! `vocabulary.yaml`: concetti, ROI, esclusioni, materie (`Vocabulary` in types.py).

use crate::types::Error;
use serde::Deserialize;
use std::collections::HashSet;
use std::path::Path;

#[derive(Clone, Debug, PartialEq)]
pub struct Concept {
    pub display_label: String,
    pub segmentation_prompts: Vec<String>,
    pub aliases: Vec<String>,
    pub discovered: bool,
}

impl Concept {
    fn has_key(&self, p: &str) -> bool {
        std::iter::once(&self.display_label)
            .chain(&self.segmentation_prompts)
            .chain(&self.aliases)
            .any(|s| s.to_lowercase() == p)
    }
}

#[derive(Deserialize)]
struct RawObject {
    display_label: String,
    segmentation_prompts: Vec<String>,
    #[serde(default)]
    aliases: Option<Vec<String>>,
}

#[derive(Deserialize)]
struct RawRoi {
    segmentation_prompts: Vec<String>,
    #[serde(default)]
    aliases: Option<Vec<String>>,
}

#[derive(Deserialize)]
struct Raw {
    objects: Vec<RawObject>,
    roi: RawRoi,
    #[serde(default)]
    exclude: Option<Vec<String>>,
    #[serde(default)]
    materials: Option<Vec<String>>,
    #[serde(default)]
    connectors: Option<Vec<String>>,
}

pub struct Vocabulary {
    pub concepts: Vec<Concept>,
    pub roi_prompts: Vec<String>,
    pub roi_aliases: Vec<String>,
    pub excluded: Vec<String>,
    pub materials: Vec<String>,
    pub connectors: Vec<String>,
}

impl Vocabulary {
    /// Il file indicato, o quello del repo incorporato nel binario.
    pub fn load(path: Option<&Path>) -> Result<Self, Error> {
        let text = match path {
            Some(p) => std::fs::read_to_string(p)?,
            None => include_str!("../../vocabulary.yaml").to_string(),
        };
        let raw: Raw = serde_yaml::from_str(&text)?;
        // due concetti con lo stesso insieme completo di prompt sono lo stesso concetto
        let mut seen: Vec<(HashSet<String>, &str)> = Vec::new();
        for o in &raw.objects {
            let key: HashSet<String> = o.segmentation_prompts.iter().map(|s| s.to_lowercase()).collect();
            if let Some((_, other)) = seen.iter().find(|(k, _)| *k == key) {
                eprintln!(
                    "'{}' and '{other}' have the same prompts: they are the same concept for the segmenter",
                    o.display_label
                );
            } else {
                seen.push((key, &o.display_label));
            }
        }
        Ok(Self {
            concepts: raw
                .objects
                .iter()
                .map(|o| Concept {
                    display_label: o.display_label.clone(),
                    segmentation_prompts: o.segmentation_prompts.clone(),
                    aliases: o.aliases.clone().unwrap_or_default(),
                    discovered: false,
                })
                .collect(),
            roi_prompts: raw.roi.segmentation_prompts,
            roi_aliases: raw.roi.aliases.unwrap_or_default(),
            excluded: raw.exclude.unwrap_or_default(),
            materials: raw.materials.unwrap_or_default(),
            connectors: raw.connectors.unwrap_or_default(),
        })
    }

    /// Phrase che non descrivono un'istanza: il piano stesso, e le parti.
    pub fn ignores(&self, phrase: &str) -> bool {
        let p = phrase.trim().to_lowercase();
        self.roi_prompts
            .iter()
            .chain(&self.roi_aliases)
            .chain(&self.excluded)
            .any(|s| s.to_lowercase() == p)
    }

    /// Concetto esistente, o nuovo concetto che usa la frase stessa come prompt.
    pub fn resolve(&mut self, phrase: &str) -> Concept {
        let p = phrase.trim().to_lowercase();
        if let Some(c) = self.concepts.iter().find(|c| c.has_key(&p)) {
            return c.clone();
        }
        let c = Concept {
            display_label: phrase.to_string(),
            segmentation_prompts: vec![phrase.to_string()],
            aliases: vec![],
            discovered: true,
        };
        self.concepts.push(c.clone());
        c
    }
}
