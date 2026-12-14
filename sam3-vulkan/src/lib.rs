//! SAM 3 int8 su Vulkan (grafi di `Autognosi/sam3-onnx-vulkan`): la libreria che usano
//! il binario `sam3-vulkan` (il processo di `object_finder/sam3_vulkan.py`) e
//! `object-finder-rs`, in-process.
//!
//! Le feature dell'immagine e quelle di ogni testo restano in VRAM: il testo si codifica
//! una volta per processo. Anche i logit delle 200 maschere restano in VRAM: sul bus
//! passano solo quelli delle istanze sopra soglia.

pub use onnx_vulkan::device_name;
use onnx_vulkan::{DeviceValue, HostTensor, Session};
use onnx_vulkan_frontend::proto::{
    AttributeProto, GraphProto, ModelProto, NodeProto, OperatorSetIdProto, TensorShapeProto,
    TypeProto, ValueInfoProto, attribute_proto::AttributeType, tensor_shape_proto::Dimension,
    tensor_shape_proto::dimension, type_proto,
};
use prost::Message;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;

pub type Error = Box<dyn std::error::Error>;

pub const SIDE: i64 = 1008;
pub const TOKENS: i64 = 32;
const QUERIES: usize = 200;
pub const MASK_BYTES: usize = 288 * 288 * 4;
const FPN: [&str; 3] = ["fpn_0", "fpn_1", "fpn_2"];

#[derive(Deserialize)]
pub struct Prompt {
    pub text: String,
    pub ids: Vec<i64>,
    pub mask: Vec<i64>,
}

#[derive(Deserialize)]
pub struct Request {
    pub threshold: f32,
    pub prompts: Vec<Prompt>,
}

#[derive(Serialize)]
pub struct Found {
    pub score: f32,
    #[serde(rename = "box")]
    pub bbox: [f32; 4],
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Le query sopra soglia, nell'ordine del modello: score = σ(logit)·σ(presence), come
/// `post_process_instance_segmentation` di transformers.
fn keep(logits: &[f32], presence: f32, threshold: f32) -> Vec<(usize, f32)> {
    let p = sigmoid(presence);
    logits
        .iter()
        .enumerate()
        .map(|(q, &l)| (q, sigmoid(l) * p))
        .filter(|&(_, s)| s > threshold)
        .collect()
}

pub struct Sam3 {
    vision: Session,
    text: Session,
    detector: Session,
    gather: Session,
    /// text_features per prompt, in VRAM
    texts: HashMap<String, DeviceValue>,
}

/// Il detector del bundle esce con le maschere già binarizzate (`pred_masks_bits`: logit
/// positivi a 288×288). Qui l'uscita diventa `pred_masks`, i logit da cui quei bit nascono:
/// Python li ingrandisce bilineari come il percorso PyTorch, poi binarizza.
fn detector_with_logits(dir: &Path) -> Result<Session, Error> {
    let mut model = ModelProto::decode(std::fs::read(dir.join("model.onnx"))?.as_slice())?;
    let graph = model.graph.as_mut().ok_or("detector: graph missing")?;
    let out = graph
        .output
        .iter_mut()
        .find(|o| o.name() == "pred_masks_bits")
        .ok_or("detector: pred_masks_bits output missing")?;
    // tipo e forma li ricava la shape inference del frontend
    *out = ValueInfoProto {
        name: Some("pred_masks".into()),
        ..Default::default()
    };
    Ok(Session::load_from_bytes(&model.encode_to_vec(), Some(dir))?)
}

/// Un grafo di un solo `Gather` sull'asse delle query: dai logit [1,200,288,288] in VRAM
/// le righe delle istanze tenute, così il bus non porta i 66 MB delle 200 maschere.
fn kept_masks() -> Result<Session, Error> {
    let value = |name: &str, elem_type: i32, dims: Vec<dimension::Value>| ValueInfoProto {
        name: Some(name.into()),
        r#type: Some(TypeProto {
            value: Some(type_proto::Value::TensorType(type_proto::Tensor {
                elem_type: Some(elem_type),
                shape: Some(TensorShapeProto {
                    dim: dims
                        .into_iter()
                        .map(|v| Dimension {
                            value: Some(v),
                            ..Default::default()
                        })
                        .collect(),
                }),
            })),
            ..Default::default()
        }),
        ..Default::default()
    };
    let (float, int64) = (1, 7);
    let n = dimension::Value::DimValue;
    let k = || dimension::Value::DimParam("k".into());
    let model = ModelProto {
        ir_version: Some(8),
        opset_import: vec![OperatorSetIdProto {
            domain: Some(String::new()),
            version: Some(18),
        }],
        graph: Some(GraphProto {
            name: Some("kept_masks".into()),
            node: vec![NodeProto {
                input: vec!["pred_masks".into(), "kept".into()],
                output: vec!["masks".into()],
                op_type: Some("Gather".into()),
                attribute: vec![AttributeProto {
                    name: Some("axis".into()),
                    r#type: Some(AttributeType::Int as i32),
                    i: Some(1),
                    ..Default::default()
                }],
                ..Default::default()
            }],
            input: vec![
                value(
                    "pred_masks",
                    float,
                    vec![n(1), n(QUERIES as i64), n(288), n(288)],
                ),
                value("kept", int64, vec![k()]),
            ],
            output: vec![value("masks", float, vec![n(1), k(), n(288), n(288)])],
            ..Default::default()
        }),
        ..Default::default()
    };
    Ok(Session::load_from_bytes(&model.encode_to_vec(), None)?)
}

impl Sam3 {
    pub fn load(root: &Path) -> Result<Self, Error> {
        let load = |graph: &str| Session::load(root.join(graph).join("model.onnx"));
        Ok(Self {
            vision: load("vision_encoder")?,
            text: load("text_encoder")?,
            detector: detector_with_logits(&root.join("detector"))?,
            gather: kept_masks()?,
            texts: HashMap::new(),
        })
    }

    fn encode_text(&mut self, p: &Prompt) -> Result<(), Error> {
        if !self.texts.contains_key(&p.text) {
            let tokens = |v: &[i64]| HostTensor::from_i64(vec![1, TOKENS], v);
            let mut run = self.text.run([
                ("input_ids", tokens(&p.ids)),
                ("attention_mask", tokens(&p.mask)),
            ])?;
            let features = run.take("text_features")?;
            run.finish();
            self.texts.insert(p.text.clone(), features);
        }
        Ok(())
    }

    /// Per prompt le istanze trovate, e le loro maschere concatenate.
    pub fn image(
        &mut self,
        req: &Request,
        pixels: &[f32],
    ) -> Result<(Vec<Vec<Found>>, Vec<u8>), Error> {
        let mut run = self.vision.run([(
            "pixel_values",
            HostTensor::from_f32(vec![1, 3, SIDE, SIDE], pixels),
        )])?;
        let fpn: Vec<DeviceValue> = FPN.iter().map(|n| run.take(n)).collect::<Result<_, _>>()?;
        run.finish();

        let (mut found, mut masks) = (Vec::new(), Vec::new());
        for p in &req.prompts {
            self.encode_text(p)?;
            let mut device: Vec<(&str, &DeviceValue)> = FPN.iter().copied().zip(&fpn).collect();
            device.push(("text_features", &self.texts[&p.text]));
            let mask = HostTensor::from_i64(vec![1, TOKENS], &p.mask);
            let mut run = self
                .detector
                .run_with_device([("attention_mask", mask)], &device)?;
            let all_masks = run.take("pred_masks")?;
            let out = run.get_many(&["pred_logits", "presence_logits", "pred_boxes"])?;
            run.finish();
            let (logits, presence, boxes) = (out[0].to_f32()?, out[1].to_f32()?, out[2].to_f32()?);
            if logits.len() != QUERIES {
                return Err(format!("detector: {} queries instead of {QUERIES}", logits.len()).into());
            }
            let kept = keep(&logits, presence[0], req.threshold);
            found.push(
                kept.iter()
                    .map(|&(q, score)| Found {
                        score,
                        bbox: std::array::from_fn(|i| boxes[4 * q + i]),
                    })
                    .collect(),
            );
            if kept.is_empty() {
                continue;
            }
            let idx: Vec<i64> = kept.iter().map(|&(q, _)| q as i64).collect();
            let run = self.gather.run_with_device(
                [("kept", HostTensor::from_i64(vec![idx.len() as i64], &idx))],
                &[("pred_masks", &all_masks)],
            )?;
            let bytes = run.get("masks")?.data;
            run.finish();
            if bytes.len() != idx.len() * MASK_BYTES {
                return Err(
                    format!("gather: {} bytes for {} masks", bytes.len(), idx.len()).into(),
                );
            }
            masks.extend_from_slice(&bytes);
        }
        Ok((found, masks))
    }
}

// --- percorso a punti: un oggetto dai clic, come `segment()` di `sam3_onnx.py` ---

const EMBEDDINGS: [&str; 3] = ["image_embeddings_0", "image_embeddings_1", "image_embeddings_2"];
const MASK: usize = 288;
const STABILITY_DELTA: f32 = 0.05;
const STABILITY_THRESH: f32 = 0.98;

/// `tracker_vision_encoder` e `prompt_decoder`: grafi propri, non quelli del testo.
pub struct Points {
    encoder: Session,
    decoder: Session,
}

/// Le feature di un'immagine per i clic, in VRAM: si calcolano una volta per immagine.
pub struct Embeddings(Vec<DeviceValue>);

/// Un clic in coordinate normalizzate 0..1 dell'immagine; `on`: sopra l'oggetto o fuori.
#[derive(Clone, Copy, Debug)]
pub struct Click {
    pub x: f32,
    pub y: f32,
    pub on: bool,
}

/// La maschera scelta: logit 288×288, IoU che il decoder si aspetta, oggetto presente.
pub struct Segment {
    pub logits: Vec<f32>,
    pub iou: f32,
    pub present: bool,
}

/// Quale dei 4 token: col solo clic positivo l'oggetto è ambiguo (parte o intero) e vince
/// il migliore dei 3 multimask; altrimenti il token 0, se è stabile.
fn pick(masks: &[f32], iou: &[f32], multimask: bool) -> usize {
    let best = (1..4).max_by(|&a, &b| iou[a].total_cmp(&iou[b])).expect("3 token multimask");
    if multimask {
        return best;
    }
    let first = &masks[..MASK * MASK];
    let inner = first.iter().filter(|&&l| l > STABILITY_DELTA).count();
    let outer = first.iter().filter(|&&l| l > -STABILITY_DELTA).count();
    if outer == 0 || inner as f32 / outer as f32 >= STABILITY_THRESH { 0 } else { best }
}

/// Il `prompt_decoder` proietta le coordinate dei clic con un `MatMulInteger` a K = 2, che
/// onnx-vulkan esegue su CPU, dove accetta solo zero point scalari; il bundle li ha
/// per-canale. Sono tutti uguali (int8 simmetrico: 0), quindi diventano un solo valore:
/// stesso risultato.
fn decoder_scalar_zero_points(dir: &Path) -> Result<Session, Error> {
    let mut model = ModelProto::decode(std::fs::read(dir.join("model.onnx"))?.as_slice())?;
    let graph = model.graph.as_mut().ok_or("prompt_decoder: graph missing")?;
    let dims = |g: &GraphProto, name: &str| g.initializer.iter().find(|t| t.name() == name).map(|t| t.dims.clone());
    let targets: Vec<String> = graph
        .node
        .iter()
        .filter(|n| n.op_type() == "MatMulInteger" && n.input.len() == 4)
        .filter(|n| dims(graph, &n.input[1]).is_some_and(|d| d.len() == 2 && d[0] % 4 != 0))
        .map(|n| n.input[3].clone())
        .collect();
    for name in targets {
        let Some(zp) = graph.initializer.iter_mut().find(|t| t.name() == name) else {
            continue; // zero point calcolato, non costante: lo lascia al backend
        };
        if zp.dims.len() != 1 {
            continue;
        }
        if let Some(raw) = zp.raw_data.as_mut().filter(|r| !r.is_empty()) {
            if raw.iter().any(|&b| b != raw[0]) {
                return Err(format!("prompt_decoder: zero points of {name} differ").into());
            }
            raw.truncate(1);
        } else {
            let v = &mut zp.int32_data;
            if v.is_empty() || v.iter().any(|&x| x != v[0]) {
                return Err(format!("prompt_decoder: zero points of {name} differ").into());
            }
            v.truncate(1);
        }
        zp.dims.clear();
    }
    Ok(Session::load_from_bytes(&model.encode_to_vec(), Some(dir))?)
}

impl Points {
    pub fn load(root: &Path) -> Result<Self, Error> {
        let load = |graph: &str| Session::load(root.join(graph).join("model.onnx"));
        Ok(Self {
            encoder: load("tracker_vision_encoder")?,
            decoder: decoder_scalar_zero_points(&root.join("prompt_decoder"))?,
        })
    }

    pub fn embed(&mut self, pixels: &[f32]) -> Result<Embeddings, Error> {
        let mut run = self.encoder.run([(
            "pixel_values",
            HostTensor::from_f32(vec![1, 3, SIDE, SIDE], pixels),
        )])?;
        let e = EMBEDDINGS.iter().map(|n| run.take(n)).collect::<Result<_, _>>()?;
        run.finish();
        Ok(Embeddings(e))
    }

    pub fn segment(&mut self, emb: &Embeddings, clicks: &[Click]) -> Result<Segment, Error> {
        if clicks.is_empty() {
            return Err("at least one click is needed".into());
        }
        let n = clicks.len() as i64;
        let side = SIDE as f32;
        let coords: Vec<f32> = clicks.iter().flat_map(|c| [c.x * side, c.y * side]).collect();
        let labels: Vec<i64> = clicks.iter().map(|c| i64::from(c.on)).collect();
        let device: Vec<(&str, &DeviceValue)> = EMBEDDINGS.iter().copied().zip(&emb.0).collect();
        let run = self.decoder.run_with_device(
            [
                ("input_points", HostTensor::from_f32(vec![1, 1, n, 2], &coords)),
                ("input_labels", HostTensor::from_i64(vec![1, 1, n], &labels)),
            ],
            &device,
        )?;
        let out = run.get_many(&["pred_masks", "iou_scores", "object_score_logits"])?;
        run.finish();
        let (masks, iou, object) = (out[0].to_f32()?, out[1].to_f32()?, out[2].to_f32()?);
        if masks.len() != 4 * MASK * MASK || iou.len() != 4 {
            return Err(format!("prompt_decoder: {} mask values, {} scores", masks.len(), iou.len()).into());
        }
        let multimask = clicks.len() == 1 && clicks[0].on;
        let k = pick(&masks, &iou, multimask);
        Ok(Segment {
            logits: masks[k * MASK * MASK..(k + 1) * MASK * MASK].to_vec(),
            iou: iou[k],
            present: object[0] > 0.0,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keep_moltiplica_presence_e_conserva_l_ordine() {
        // σ(0)=0.5: con presence 0 nessuna query arriva sopra 0.5
        assert!(keep(&[10.0, 10.0], 0.0, 0.5).is_empty());
        let k = keep(&[-10.0, 10.0, 3.0], 10.0, 0.5);
        assert_eq!(k.iter().map(|&(q, _)| q).collect::<Vec<_>>(), vec![1, 2]);
        assert!((k[0].1 - sigmoid(10.0) * sigmoid(10.0)).abs() < 1e-6);
    }

    #[test]
    fn token_della_maschera_come_python() {
        let n = MASK * MASK;
        let iou = [0.9, 0.2, 0.8, 0.5];
        // un clic solo: il migliore dei multimask (token 2), anche se il token 0 ha IoU più alto
        assert_eq!(pick(&vec![1.0; 4 * n], &iou, true), 2);
        // token 0 stabile: tutti i logit lontani da 0
        assert_eq!(pick(&vec![1.0; 4 * n], &iou, false), 0);
        // token 0 instabile: metà dei logit vicino a 0 → di nuovo il migliore dei multimask
        let mut m = vec![1.0; 4 * n];
        m[..n / 2].fill(0.0);
        assert_eq!(pick(&m, &iou, false), 2);
    }
}
