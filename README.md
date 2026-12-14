# Object Finder

**Counts and segments every object on a table from a single photo.** The vocabulary is
open, every instance is found, and everything runs on your own GPU.

![The Object Finder page: 19 objects on a desk, after a few corrections, outlined in the colour of their group, the list with counts on the left, and the five clothespins filled with colour while the mouse is on their line](assets/screenshot.png)

Give it a 12 MP photo of a cluttered desk and it returns an inventory: every physical
object with a pixel mask, a label and parent/child links. Four identical paper clips come
back as four instances; clips inside a box are nested under the box. Nothing leaves the
machine.

The code is Rust only: `object-finder-rs/` is the pipeline, `sam3-vulkan/` runs SAM 3
int8 on Vulkan and is used as a library.

## Use it

Download [`Object_Finder-x86_64.AppImage`](https://github.com/automataIA/object-finder/releases/latest),
make it executable and double-click it (or run it from a terminal). It opens a page in
your browser:

1. Drop a JPEG or PNG photo of the table.
2. Wait. A progress bar shows each stage, with the time left.
3. The photo comes back with every object outlined and the list of objects on the left.
   Scroll to zoom, drag to move. Every change is saved at once and can be undone
   while the photo is open, with Ctrl+Z or the Back button of the mouse; Forward redoes.
4. **Copy list** or **Download** gives the list grouped by name, with the contents of
   each container indented under it, as plain text or as **Markdown**.

**Home** keeps every photo you analysed, with its corrections. Click one to open it again.
Tick some to rename them, delete them, or put them in a group such as "Living room". *One
list for all* adds up the objects of a group, or of the ticked photos. An object that
appears in two photos is counted twice.

**Fixing objects.** Click an object, or a line of the list, to change its name.
Ctrl-click (or Shift, or AltGr) to choose several. Then you can:

- rename them all at once;
- put them in a **group** of your own, such as "Office": groups become the sections of
  the list. "Office / Cables" is a subgroup: in Markdown, a heading under "Office". An
  object is in one group at most;
- **Join into one** what was found as two objects but is one;
- **Isolate** them, to see nothing else (I);
- remove them (Del).

**Adding a missed object.** Click an empty spot: SAM 3 cuts out what is under the point
and the VLM names it. For a larger or complex object use the **Marker** (M): draw a line
over it or click on it, as many times as needed, and use the right button on what does
not belong. The outline
updates after each line. *Done* adds the object, with a suggested name ready to be
replaced. *Redraw the outline* does the same for an object already in the list. The first use
takes a few seconds, the next ones a fraction of a second.

**Higher accuracy.** Tick *Higher accuracy* under the photo box before dropping the
photo. Discovery then runs on Qwen3-VL-8B instead of LFM2.5-VL-3B: it finds more objects,
small ones above all, and names them better, but takes about twice as long. It needs about
11 GB of free video memory: with less, the photo is refused instead of filling the card.
The first time it downloads 7.9 GB more. Clicks always use LFM, because Qwen does not fit
next to the point model in 12 GB.

The first start downloads the models from Hugging Face into its cache
(`~/.cache/huggingface/hub`): about 5.2 GB, once, 0.5 GB of which for the point clicks.
An interrupted download resumes, and every file is checked against its pinned size and
sha256. After that nothing leaves the machine: the page and the models run on
`127.0.0.1`. Closing the page stops the program within two minutes.

### Requirements

- Linux x86_64 with glibc ≥ 2.39: Ubuntu 24.04, Fedora 40, Debian 13 or newer, when the
  AppImage is built on Ubuntu 24.04.
- A GPU with Vulkan drivers and about 4 GB of free video memory. The two models run one
  after the other: LFM2.5-VL-3B takes 3.8 GB, SAM 3 int8 peaks at 3.5 GB. Adding objects
  by click keeps the point model and the VLM loaded together: about 7.4 GB.
- `fusermount` (package `fuse3`, present on desktop installs). Without it, run the
  AppImage with `--appimage-extract-and-run`.

The AppImage is about 780 MB because it carries two `llama-server` builds: CUDA 12.8 with
its runtime, used when an NVIDIA driver accepts it, and Vulkan for every other case.

### System check

At start the program checks the computer and shows the result on the page, above the
photo box:

| Check | Fails when | Warns when |
|---|---|---|
| Graphics card | no Vulkan GPU for SAM 3 | |
| Recognition | no `llama-server` sees a GPU | an NVIDIA GPU falls back to Vulkan (old driver): slower and less accurate |
| Video memory | with *Higher accuracy* / `--quality`: under about 11 GB free | under 4 GB free on the GPU the engine uses |
| Models | not enough disk space for the missing ones | |

A failed check stops the program and says why; a warning lets it run. The terminal
prints the same report, and `Object_Finder-x86_64.AppImage check` prints it without
downloading anything (exit status 1 on a failure). Even earlier, the AppImage compares
the system glibc with the one its binaries need and shows a dialog (`zenity`, `kdialog`
or `notify-send`) when it is too old.

## How it works

![Pipeline: Photo, Discover (LFM2.5-VL-3B, GPU), Segment (SAM 3 int8, GPU), Reconcile (no model, CPU), then the list of objects with name.json and name.png](assets/pipeline.png)

The stages run one after the other and never share the GPU: `llama-server` stops before
SAM 3 loads. Decoding is greedy, so two runs on the same photo give identical output.

A plain detector is not enough, for these reasons:

| Problem | What goes wrong with the obvious approach | What this project does |
|---|---|---|
| Nobody knows the categories in advance | Closed-set detectors only see their training classes | A VLM (LFM2.5-VL-3B) lists *which kinds* of object are present |
| VLMs are bad at counting | Asking a VLM for "all objects" misses small, repeated items | SAM 3 concept segmentation finds *every instance* of each phrase |
| Small objects vanish | SAM 3 resizes to 1008²: a 40 px clip on a 4096 px photo shrinks to ~3 mask cells | 20 overlapping 1024² tiles (stride 768) plus one full-image pass |
| Tiling creates duplicates and fragments | An object in the tile overlap is found in up to 4 tiles; big objects are cut at tile edges | Reconciliation: core-box ownership, IoS dedup within a concept, seam stitching |
| Containment looks like duplication | IoS(clip, box) = 1, so naive dedup deletes the contents of every container | Overlap across *different* concepts becomes a parent/child link, unless it is the parent's own part or material, which is absorbed instead |

Models, pinned to exact revisions:

| Model | Role | Source | License |
|---|---|---|---|
| LFM2.5-VL-3B | discovery | `LiquidAI/LFM2.5-VL-3B-GGUF@6f730e9` (Q8_0 + mmproj F16) | LFM Open License v1.0: commercial use free only below US$10M annual revenue |
| Qwen3-VL-8B-Instruct | discovery with *Higher accuracy* / `--quality` | `unsloth/Qwen3-VL-8B-Instruct-GGUF@b93a7ee` (Q6_K + mmproj F16), downloaded on first use | Apache 2.0 |
| SAM 3 | segmentation | `Autognosi/sam3-onnx-vulkan@0e5e14e` (int8 ONNX for [onnx-vulkan-rs](https://github.com/automataIA/onnx-vulkan-rs)), from Meta's `facebook/sam3` | [SAM License](https://huggingface.co/facebook/sam3) |

## Results

One hand-labelled development photo (`foto.jpg`, not in the repository, 4096×3072, 63 objects),
RTX 4070 12 GB, greedy 1-to-1 matching at box IoU ≥ 0.5:

| Discovery VLM | F1 | `find` time | GGUF size |
|---|---|---|---|
| **LFM2.5-VL-3B** (default) | 0.841 | 70 s | 3.7 GB |
| Qwen3-VL-8B-Instruct Q6_K (`--quality`) | 0.919 | 88 s | 7.9 GB |

On three more labelled desk photos (187 objects) the gap is wider: F1 0.623 against
0.775, small and tiny objects found 9/24 against 21/24. On 33 MVTec D2S photos (groceries,
flat ground truth) the two are level: top-level F1 0.962 against 0.955. Qwen's discovery
takes 2–3 times longer and peaks at 9.5 GB of video memory against 4.0 GB.

LFM is the default for speed and size. It misses the small metal parts inside the
containers and names some things vaguely (`black object`).

> [!IMPORTANT]
> One labelled photo, whose ground truth was bootstrapped from an earlier pipeline
> output and then corrected by hand. It shows which step matters on that photo, not how
> well the tool generalises.

## Build and run

You need a Rust toolchain (edition 2024) with the `wasm32-unknown-unknown` target,
[Trunk](https://trunkrs.dev), `cmake` for libjpeg-turbo, and a
`llama-server` binary with `--mmproj` support
([llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases), CUDA or Vulkan
build), next to `object-finder-rs` or on the `PATH`. The program asks each candidate
`llama-server --list-devices` and takes the first that sees a GPU, in this order:
`../lib/llama/cuda/`, `../lib/llama/vulkan/` (the AppImage layout), next to the binary,
the `PATH`.

```bash
(cd object-finder-ui && trunk build --release)    # the page, embedded in the binary
(cd object-finder-rs && cargo build --release)

# the AppImage: object-finder-rs plus the official llama.cpp CUDA 12.8 and Vulkan
# builds, all pinned by version and sha256
tools/appimage.sh          # → dist/Object_Finder-x86_64.AppImage
```

Without a command the binary opens the browser page described above; `find`, `check`,
`reconcile` and `bench` are the command line. `find` and the page download the missing models
on first use.

```bash
BIN=object-finder-rs/target/release/object-finder-rs

# full pipeline on photos or folders
$BIN find photos/*.jpg --out out

# higher accuracy: Qwen3-VL-8B for discovery (7.9 GB download on first use, ~11 GB VRAM)
$BIN find photo.jpg --quality

# another GGUF VLM
$BIN find photo.jpg --vlm models/Qwen3-VL-8B-Instruct-Q6_K.gguf --mmproj models/mmproj-F16.gguf

# a server you already run instead of local GGUFs
$BIN find photo.jpg --vlm-url http://localhost:11434/v1 --vlm-model qwen3-vl:8b

# no VLM: search only the concepts in vocabulary.yaml
$BIN find photo.jpg --skip-discovery

# save the raw SAM 3 detections, then re-run only the reconciliation (JSON + PNG), without GPU
$BIN find photo.jpg --stage2 out/stage2
$BIN reconcile out/stage2/*.stage2.json --out out/rec --images photos

# score inventories against your own hand-made labels in data/labels (P, R, F1, label accuracy,
# recall by size; greedy 1-to-1 matching at box IoU ≥ 0.5)
$BIN bench out/foto.json
```

Each photo produces two files:

- `<name>.json`: every instance with `display_label`, `box`, `mask_rle` (COCO RLE),
  `score`, `parent_id`, `candidate_labels`, `flags` (`fragment`, `stitched`, `joined`,
  `full_only`) and `provenance` (which prompt and which tile found it).
- `<name>.png`: an overlay of the masks.

Display labels come from [`vocabulary.yaml`](vocabulary.yaml) and stay separate from the
segmentation prompts, because the name you want to read is not always a phrase SAM 3
recognises: the prompt `power cable` finds nothing, while `cable` works.

| Variable | Purpose |
|---|---|
| `OBJECT_FINDER_VLM`, `OBJECT_FINDER_MMPROJ` | GGUF model and vision projector, both or neither (default LFM2.5-VL-3B in the Hugging Face cache) |
| `OBJECT_FINDER_VLM_URL`, `OBJECT_FINDER_VLM_MODEL` | OpenAI-compatible server instead of GGUFs |
| `OBJECT_FINDER_VLM_API_KEY` | key for that server, sent only in the header |
| `HF_HUB_CACHE`, `HF_HOME` | where the models are downloaded and looked up |

## Privacy

Photos of a desk tend to contain documents, bills and addresses.

- The page keeps a copy of each photo, with its results, in
  `~/.local/share/object-finder/photos` (or under `$XDG_DATA_HOME`), readable only by your
  user. Deleting a photo from *Home* deletes its folder. The command line
  does not use the history.
- `llama-server` runs on `127.0.0.1`, on a random free port, and must pass a strict
  health check before it receives a photo.
- The VLM is told to name documents, not read them.
- If `--vlm-url` points to a server outside your machine or LAN, `find` warns that the
  photos will leave it.

## Development

In `object-finder-rs/`, `sam3-vulkan/` and `object-finder-ui/`:

```bash
cargo clippy -- -D warnings
cargo test
```

`object-finder-ui/` is the browser page, in Leptos. The binary embeds its build, so run
`trunk build --release` there before any `cargo` command in `object-finder-rs/`. To work on it, run the program and Trunk together,
then open <http://127.0.0.1:3000>:

```bash
OBJECT_FINDER_PORT=8777 object-finder-rs/target/release/object-finder-rs
cd object-finder-ui && trunk serve    # in another terminal
```

There is no CI. The tests cover tiles, RLE, preprocessing and the parsing of the VLM
answer, without the models. `reconcile.rs` has tests only for the thin-object and plug
joins, the confirmed bridges and the covered-fragment drop; check the rest with
`reconcile` on saved stage-2 detections.

```
object-finder-rs/src/
  main.rs          CLI: find, check, reconcile, bench; no command opens the browser page
  ui.rs            local web page: tiny_http server, embeds object-finder-ui/dist
  check.rs         system check: GPU, recognition engine, video memory, disk space
  models.rs        pinned model files: download from Hugging Face, resume, sha256
  discovery.rs     stage 1: llama-server choice and lifecycle, JSON-schema requests
  segmentation.rs  stage 2: SAM 3 through sam3-vulkan
  reconcile.rs     stage 3: ROI, ownership, dedup, stitching, part absorption, nesting
  bench.rs         inventory against hand-made labels: matching, P/R/F1, recall by size
  geometry.rs      tiles and boxes
  rle.rs           COCO RLE masks
  library.rs       the history: photos, results and corrections on disk
  outline.rs       from a mask to a smooth SVG outline for the page
  points.rs        an object from clicks or a marker line: SAM 3 point prompts
  preprocess.rs    image loading, crops, SAM 3 input
  vocabulary.rs    vocabulary.yaml: labels, prompts, aliases
  output.rs        instance JSON and overlay PNG
  types.rs         shared types
```

## Limitations

- **Evaluation**: one labelled photo. A held-out set of cluttered desks is missing.
- **Thin objects**: pieces of a thin object (mask under 20% of its box) are joined when
  they belong to the same concept, touch within 2 px and have the same median colour.
  A straight cable fills its box and is not seen as thin; a cable hidden under another
  object leaves a gap that is not bridged; two black cables that cross become one.
  A plug (the `connectors:` list in `vocabulary.yaml`) is merged into the cable it
  touches, anywhere along it, not only at the end.
- **Tiling is scale-blind**: fixed 1024² tiles find small objects on a 12 MP photo and
  cut large objects into fragments.
- **Discovery**: LFM2.5-VL-3B misses small parts and can return vague names. Greedy
  decoding can loop on near-synonyms (`usb cable tie`, `usb cable clip`…): 5 or more
  phrases with the same first two words in one answer are cut to the shortest.
- **Discovery depends on the llama.cpp build**: greedy decoding is not identical across
  backends and versions. On `foto.jpg` the AppImage gives 57 instances with CUDA and 96
  with Vulkan, which adds false objects (`marking` ×23, `hole` ×8, `code` ×6); the local
  CUDA build behind the numbers above gives 63.
- **Platforms**: tested on Linux with one NVIDIA GPU (RTX 4070) only. The Vulkan
  fallback was tested by hiding the GPU from CUDA, not on an AMD or Intel card. The
  AppImage needs the glibc of the machine that built it or newer.

## License

The code is under [Apache-2.0](LICENSE). Model weights keep their own licenses: SAM 3
under Meta's SAM License, LFM2.5-VL under the LFM Open License v1.0.
