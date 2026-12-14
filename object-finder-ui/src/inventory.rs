//! Gli oggetti della foto con le correzioni dell'utente, e l'elenco da copiare. Solo dati:
//! niente DOM, niente segnali.

use crate::api::Instance;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Item {
    pub id: usize,
    pub name: String,
    /// il contenitore
    pub parent: Option<usize>,
    /// il macro gruppo scelto dall'utente
    pub group: Option<String>,
    pub area: u64,
    pub bbox: [f64; 4],
    pub path: Arc<str>,
}

impl From<Instance> for Item {
    fn from(i: Instance) -> Self {
        Self {
            id: i.id,
            name: i.label.unwrap_or_default(),
            parent: i.parent,
            group: None,
            area: i.area,
            bbox: i.bbox,
            path: i.path,
        }
    }
}

impl Item {
    pub fn title(&self) -> &str {
        match self.name.trim() {
            "" => "object",
            n => n,
        }
    }
}

/// Toglie gli oggetti; il loro contenuto passa al primo contenitore rimasto.
pub fn remove(items: &mut Vec<Item>, ids: &[usize]) {
    let up: HashMap<usize, Option<usize>> = items.iter().map(|i| (i.id, i.parent)).collect();
    items.retain(|i| !ids.contains(&i.id));
    for i in items {
        while let Some(p) = i.parent.filter(|p| ids.contains(p)) {
            i.parent = up.get(&p).copied().flatten();
        }
    }
}

/// `new` al posto di `old`: prende nome, gruppo e contenitore di chi tra loro non sta
/// dentro un altro di loro, e tutto il contenuto.
pub fn replace(items: &mut Vec<Item>, old: &[usize], mut new: Item) {
    let up: HashMap<usize, Option<usize>> = items.iter().map(|i| (i.id, i.parent)).collect();
    let outer = |id: usize| {
        let mut p = up.get(&id).copied().flatten();
        while let Some(q) = p {
            if old.contains(&q) {
                return false;
            }
            p = up.get(&q).copied().flatten();
        }
        true
    };
    if let Some(top) = old.iter().filter(|&&id| outer(id)).find_map(|id| items.iter().find(|i| i.id == *id)) {
        (new.name, new.group, new.parent) = (top.name.clone(), top.group.clone(), top.parent);
    }
    items.retain(|i| !old.contains(&i.id));
    for i in items.iter_mut().filter(|i| i.parent.is_some_and(|p| old.contains(&p))) {
        i.parent = Some(new.id);
    }
    items.push(new);
}

/// I macro gruppi in uso, in ordine alfabetico.
pub fn groups(items: &[Item]) -> Vec<String> {
    let mut g: Vec<String> = items.iter().filter_map(|i| i.group.clone()).collect();
    g.sort_by_key(|n| n.to_lowercase());
    g.dedup();
    g
}

/// Gli oggetti con lo stesso nome.
#[derive(Clone, Debug, PartialEq)]
pub struct Kind {
    pub name: String,
    pub ids: Vec<usize>,
}

/// Macro gruppo → oggetti per nome, in ordine alfabetico; per ultimi quelli senza gruppo.
pub fn kinds(items: &[Item]) -> Vec<(Option<String>, Vec<Kind>)> {
    groups(items)
        .into_iter()
        .map(Some)
        .chain([None])
        .map(|g| {
            let mut by: BTreeMap<(String, &str), Vec<usize>> = BTreeMap::new();
            for i in items.iter().filter(|i| i.group == g) {
                by.entry((i.title().to_lowercase(), i.title())).or_default().push(i.id);
            }
            (g, by.into_iter().map(|((_, n), ids)| Kind { name: n.into(), ids }).collect::<Vec<_>>())
        })
        .filter(|(_, k)| !k.is_empty())
        .collect()
}

/// Gli oggetti di più foto come se fossero una sola. Un oggetto che si vede in due foto
/// conta due volte: dalle immagini non si sa che è lo stesso.
pub fn combine(photos: impl IntoIterator<Item = Vec<Item>>) -> Vec<Item> {
    let mut all: Vec<Item> = Vec::new();
    for items in photos {
        let shift = all.iter().map(|i| i.id + 1).max().unwrap_or(0);
        all.extend(items.into_iter().map(|i| Item { id: i.id + shift, parent: i.parent.map(|p| p + shift), ..i }));
    }
    all
}

type Kids<'a> = HashMap<usize, Vec<&'a Item>>;
type Section<'a> = (Option<String>, Vec<&'a Item>);

/// Le sezioni dell'elenco, una per macro gruppo, e il contenuto di ogni contenitore. Un
/// oggetto di un altro gruppo esce dal contenitore e va nella sua sezione.
fn sections(items: &[Item]) -> (Vec<Section<'_>>, Kids<'_>) {
    let by_id: HashMap<usize, &Item> = items.iter().map(|i| (i.id, i)).collect();
    let mut kids = Kids::new();
    let mut tops: Vec<&Item> = Vec::new();
    for i in items {
        match i.parent.and_then(|p| by_id.get(&p)) {
            Some(p) if i.group.is_none() || i.group == p.group => kids.entry(p.id).or_default().push(i),
            _ => tops.push(i),
        }
    }
    let all = groups(items).into_iter().map(Some).chain([None]);
    let all = all.map(|g| (g.clone(), tops.iter().copied().filter(|i| i.group == g).collect::<Vec<_>>()));
    (all.filter(|(_, mine)| !mine.is_empty()).collect(), kids)
}

/// L'elenco: una sezione per macro gruppo, se ce ne sono; dentro, gli oggetti raggruppati
/// per nome. I contenitori con qualcosa dentro restano a sé, col contenuto rientrato.
pub fn export_text(items: &[Item]) -> String {
    let (sections, kids) = sections(items);
    let grouped = sections.iter().any(|(g, _)| g.is_some());
    let mut out = String::new();
    for (g, mine) in sections {
        if grouped {
            out.push_str(&format!("{}{}\n", if out.is_empty() { "" } else { "\n" }, g.as_deref().unwrap_or("Not grouped")));
        }
        walk(&kids, &mine, usize::from(grouped), &mut |depth, n, name| out.push_str(&format!("{}{n} × {name}\n", "  ".repeat(depth))));
    }
    out
}

/// Lo stesso elenco in Markdown. Un gruppo è un titolo; `Office / Cables` è il sottogruppo
/// `Cables` di `Office`, un titolo sotto.
pub fn export_markdown(title: &str, items: &[Item]) -> String {
    let (sections, kids) = sections(items);
    let grouped = sections.iter().any(|(g, _)| g.is_some());
    let mut out = format!("# {}\n", escape(title));
    let mut open: Vec<String> = Vec::new(); // i titoli sopra la riga che si scrive
    for (g, mine) in sections {
        if grouped {
            let g = g.unwrap_or_else(|| "Not grouped".into());
            let path: Vec<String> = g.split('/').map(str::trim).filter(|p| !p.is_empty()).map(Into::into).collect();
            let same = open.iter().zip(&path).take_while(|(a, b)| a == b).count();
            for (k, p) in path.iter().enumerate().skip(same) {
                // Markdown ha sei livelli di titolo
                out.push_str(&format!("\n{} {}\n", "#".repeat((k + 2).min(6)), escape(p)));
            }
            open = path;
        }
        out.push('\n');
        walk(&kids, &mine, 0, &mut |depth, n, name| out.push_str(&format!("{}- {n} × {}\n", "  ".repeat(depth), escape(name))));
    }
    out
}

/// Un nome resta un nome anche con dentro i segni di Markdown.
fn escape(name: &str) -> String {
    name.chars().flat_map(|c| "\\`*_[]<>#|~&".contains(c).then_some('\\').into_iter().chain([c])).collect()
}

/// Chiama `line` con rientro, quantità e nome di ogni riga dell'elenco.
fn walk(kids: &Kids, list: &[&Item], depth: usize, line: &mut impl FnMut(usize, usize, &str)) {
    // (nome, quanti, contenitore)
    let mut entries: Vec<(&str, usize, Option<usize>)> = Vec::new();
    for i in list {
        if kids.contains_key(&i.id) {
            entries.push((i.title(), 1, Some(i.id)));
        } else if let Some(e) = entries.iter_mut().find(|e| e.2.is_none() && e.0 == i.title()) {
            e.1 += 1;
        } else {
            entries.push((i.title(), 1, None));
        }
    }
    entries.sort_by_key(|&(name, _, id)| (name.to_lowercase(), id));
    for (name, n, id) in entries {
        line(depth, n, name);
        if let Some(k) = id.and_then(|id| kids.get(&id)) {
            walk(kids, k, depth + 1, line);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn item(id: usize, name: &str, parent: Option<usize>) -> Item {
        Item { id, name: name.into(), parent, group: None, area: 1, bbox: [0.0; 4], path: "".into() }
    }

    fn grouped(id: usize, name: &str, parent: Option<usize>, group: &str) -> Item {
        Item { group: Some(group.into()), ..item(id, name, parent) }
    }

    fn parents(items: &[Item]) -> Vec<(usize, Option<usize>)> {
        items.iter().map(|i| (i.id, i.parent)).collect()
    }

    #[test]
    fn elenco_raggruppato_con_i_contenitori() {
        let items = [
            item(1, "box", None),
            item(2, "clip", Some(1)),
            item(3, "clip", Some(1)),
            item(4, "box", None),
            item(5, "Apple", None),
            item(6, " ", None),
        ];
        assert_eq!(export_text(&items), "1 × Apple\n1 × box\n1 × box\n  2 × clip\n1 × object\n");
    }

    #[test]
    fn elenco_per_macro_gruppi() {
        let items = [
            grouped(1, "box", None, "Office"),
            item(2, "clip", Some(1)),              // senza gruppo: resta nella scatola
            grouped(3, "screw", Some(1), "Tools"), // esce dalla scatola
            item(4, "cup", None),
        ];
        assert_eq!(export_text(&items), "Office\n  1 × box\n    1 × clip\n\nTools\n  1 × screw\n\nNot grouped\n  1 × cup\n");
        let k = kinds(&items);
        assert_eq!(k.iter().map(|(g, k)| (g.as_deref(), k.len())).collect::<Vec<_>>(), [(Some("Office"), 1), (Some("Tools"), 1), (None, 2)]);
    }

    #[test]
    fn elenco_markdown_con_i_sottogruppi() {
        let items = [
            grouped(1, "box", None, "Office"),
            item(2, "clip", Some(1)),
            item(3, "clip", Some(1)),
            grouped(4, "usb_c", None, "Office / Cables"),
            grouped(5, "screw", None, "Tools/Small"), // il gruppo sopra non ha oggetti suoi
            item(6, "cup", None),
        ];
        assert_eq!(
            export_markdown("My desk", &items),
            "# My desk\n\n## Office\n\n- 1 × box\n  - 2 × clip\n\n### Cables\n\n- 1 × usb\\_c\n\n## Tools\n\n### Small\n\n- 1 × screw\n\n## Not grouped\n\n- 1 × cup\n"
        );
        assert_eq!(export_markdown("Desk", &items[5..]), "# Desk\n\n- 1 × cup\n");
    }

    #[test]
    fn il_contenuto_di_un_eliminato_sale() {
        let mut items = vec![item(1, "bag", None), item(2, "box", Some(1)), item(3, "clip", Some(2))];
        remove(&mut items, &[2]);
        assert_eq!(parents(&items), [(1, None), (3, Some(1))]);
        remove(&mut items, &[1]);
        assert_eq!(parents(&items), [(3, None)]);
    }

    #[test]
    fn unione_prende_il_contenitore_piu_esterno() {
        // bag > box > clip > pin: unire clip e bag non deve creare un ciclo con box
        let mut items = vec![item(1, "bag", None), item(2, "box", Some(1)), item(3, "clip", Some(2)), item(4, "pin", Some(3))];
        replace(&mut items, &[3, 1], item(9, "", None));
        assert_eq!(parents(&items), [(2, Some(9)), (4, Some(9)), (9, None)]);
        assert_eq!(items[2].name, "bag");
    }

    #[test]
    fn elenco_di_piu_foto() {
        let a = vec![item(0, "box", None), item(1, "clip", Some(0)), item(2, "cup", None)];
        let b = vec![item(0, "cup", None), item(1, "box", None), grouped(2, "lamp", None, "Lights")];
        assert_eq!(
            export_text(&combine([a, b])),
            "Lights\n  1 × lamp\n\nNot grouped\n  1 × box\n  1 × box\n    1 × clip\n  2 × cup\n"
        );
    }

    #[test]
    fn istanza_dal_json_del_programma() {
        let json = r#"{"id":3,"label":null,"parent":1,"area":1,"box":[0,0,0,0],"path":""}"#;
        let i: Instance = serde_json::from_str(json).unwrap();
        assert_eq!(Item::from(i), item(3, "", Some(1)));
    }
}
