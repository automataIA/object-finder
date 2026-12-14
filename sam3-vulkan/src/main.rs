//! Il processo che `object_finder/sam3_vulkan.py` tiene acceso: i pesi si caricano una
//! volta sola.
//!
//! ```text
//! sam3-vulkan MODEL_DIR    # vision_encoder/, text_encoder/, detector/
//! ```
//!
//! Una richiesta per immagine (o tile) su stdin, la risposta su stdout:
//! - richiesta: una riga JSON `{"threshold": f, "prompts": [{"text", "ids", "mask"}]}`
//!   (`ids`/`mask`: i 32 token del prompt), poi `pixel_values` [1,3,1008,1008] f32 LE;
//! - risposta: una riga JSON, per prompt la lista `{"score", "box"}` delle istanze sopra
//!   soglia (box normalizzato x0 y0 x1 y1), poi i logit delle maschere di quelle istanze
//!   nello stesso ordine, 288×288 f32 LE l'una.
//!
//! stdin chiuso: il processo esce.

use sam3_vulkan::{Error, Request, SIDE, Sam3};
use std::io::{BufRead, Read, Write};
use std::path::Path;

fn main() -> Result<(), Error> {
    let root = std::env::args()
        .nth(1)
        .ok_or("usage: sam3-vulkan MODEL_DIR")?;
    let mut sam = Sam3::load(Path::new(&root))?;
    eprintln!("sam3-vulkan: {} on {}", root, onnx_vulkan::device_name()?);

    let (mut input, mut output) = (std::io::stdin().lock(), std::io::stdout().lock());
    let mut line = String::new();
    let mut raw = vec![0u8; (3 * SIDE * SIDE) as usize * 4];
    loop {
        line.clear();
        if input.read_line(&mut line)? == 0 {
            return Ok(());
        }
        let req: Request = serde_json::from_str(&line)?;
        input.read_exact(&mut raw)?;
        let pixels: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let (found, masks) = sam.image(&req, &pixels)?;
        serde_json::to_writer(&mut output, &found)?;
        output.write_all(b"\n")?;
        output.write_all(&masks)?;
        output.flush()?;
    }
}
