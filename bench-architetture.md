# Benchmark delle tre architetture di `proposta.md`

Data: 19 settembre 2026. GPU: RTX 4070 12 GB.

Sono state provate le tre architetture proposte in `proposta.md`:

- **A — Smart-Wide**: Qwen3.5-2B, poi SAM 3.
- **B — Full ONNX Fast**: Qwen3.5-2B, poi Grounding DINO Tiny, poi EfficientViT-SAM.
- **C — Minimal**: Florence-2, poi EfficientViT-SAM.

Il confronto è con la pipeline attuale: Qwen3-VL-8B, poi SAM 3.

**In breve:** nessuna delle tre batte la baseline in qualità. A1 (lo scambio del solo VLM)
pareggia su D2S ed è 2.2 volte più veloce, ma sulla scrivania perde la minuteria. Il planner
adattivo di A, come è descritto nella proposta, ha un difetto strutturale. Una variante del
trigger ottiene la qualità della baseline col 20% di tempo in meno su D2S, misurato
end-to-end con i cambi di modello. Qwen3.5-4B migliora poco sul 2B: sulla scrivania F1
0.851 contro lo 0.967 dell'8B. B e C, così come sono, non sono utilizzabili.

## Protocollo

- **Stessi dati e stesso benchmark di `report.md` §5.**
  - dev: la foto di scrivania etichettata, 76 oggetti. È una foto sola, quindi niente
    intervallo di confidenza.
  - D2S holdout: 33 foto, 199 oggetti.
- **Isolamento dell'effetto.** Ogni architettura produce le proprie detection di stage 2.
  Le detection passano poi dalla **stessa** riconciliazione e dallo stesso
  `object-finder bench`, quindi le differenze vengono solo da discovery, detection e
  segmentazione.
- **Metrica corretta per D2S: il top-level F1.** Le metriche D2S sono class-agnostic. D2S non
  annota le parti, per cui l'F1 "tutte le istanze" premia chi trova *meno* concetti
  annidati (tappo, etichetta…).
- **Soglie invariate.** Nessuna soglia della riconciliazione è stata ritoccata. L'unica
  scelta di progetto presa durante il test, il trigger "concetto mancante" di A2, è stata
  derivata dalla foto dev e misurata una volta sola su D2S. La variante D del trigger è
  venuta dopo, sviluppata anche sulle 33 foto D2S: la sua riga non è un run cieco (nota 4).

## Cosa è stato eseguito davvero

Alcune scelte differiscono dalla proposta. Sono elencate qui perché cambiano come vanno
letti i numeri.

| | Proposta | Eseguito |
|---|---|---|
| VLM (A, B) | Qwen3.5-2B GGUF Q4, poi ONNX | `unsloth/Qwen3.5-2B-GGUF` Q4_K_M + mmproj F16 (rev `f6d5376`) su llama-server con **`--reasoning off`**. Senza quel flag il modello ragiona e non restituisce JSON. La versione ONNX non è stata provata. |
| A1 | passo 1: solo lo scambio del VLM | come proposto: 21 richieste di discovery e SAM 3 su immagine intera + 20 tile |
| A2 | planner: STOP / tile 1536 / tile 768–1024 / tile locali sul bordo | immagine intera; si scende ai tile di default solo se una detection del pass intero è sotto 32 px (soglia COCO "small"), misurati alla risoluzione d'ingresso di SAM 3 (1008 px). **Non implementati**: tile 1536, tile locali sul bordo, stima di densità. La discovery sui tile avviene solo se si scende ai tile. |
| A2-8B | — | ablation: stesso planner di A2 con il VLM attuale. Le frasi dell'8B sono state raccolte una volta e salvate con i tempi misurati, perché 8B e SAM 3 non stanno insieme in VRAM. |
| A2-8B-m | — | come A2-8B, ma scende ai tile **anche** quando un concetto nominato dal VLM non ha nessuna detection nel pass intero |
| A1-4B, A2-4B-m | Qwen3.5-4B "se il 2B perde minuteria" | `unsloth/Qwen3.5-4B-GGUF` **UD-Q4_K_XL** + mmproj F16 (rev `e87f176`) su llama-server con `--reasoning off --cache-ram 1024`. La quantizzazione non è la stessa del 2B (Q4_K_M). A1-4B è A1 con il 4B. A2-4B-m è A2-8B-m con il 4B, e la discovery gira dal vivo, perché 4B e SAM 3 stanno insieme in VRAM. |
| B | GDINO Tiny **INT8** ONNX + EfficientViT-SAM **L0**, TensorRT EP | `onnx-community/grounding-dino-tiny-ONNX` (rev `ff690b0a`) in **fp16**, EfficientViT-SAM **L1** ONNX (`mit-han-lab/efficientvit-sam`, rev `a2f0c592`), **CUDA EP**. Tiling uguale alla baseline. |
| B-torch | — | variante aggiunta: B con il Grounding DINO PyTorch di riferimento (`IDEA-Research/grounding-dino-tiny`, rev `a2bb814`) |
| C | Florence-2-base-ft **ONNX** | `florence-community/Florence-2-base-ft` (rev `0b03b6f1`) in **PyTorch fp16** (transformers 5.15.1). `<OD>` fornisce oggetti e label, `<CAPTION_TO_PHRASE_GROUNDING>` il piano del tavolo (ROI). Florence non restituisce score: come score si usa l'IoU stimata da EfficientViT-SAM. Tiling uguale alla baseline. |

## Risultati

### Foto dev (scrivania, 76 oggetti)

| Architettura | P | R | F1 | mask AP | dup rate | merge rate | label acc | recall small | s/foto | picco VRAM MiB |
|---|---|---|---|---|---|---|---|---|---|---|
| **baseline**: Qwen3-VL-8B → SAM 3 | 0.973 | 0.961 | **0.967** | 0.827 | 0.027 | 0.039 | 0.986 | 1.00 | 80.3 | ~10 GB (VLM), poi ~5 GB (SAM 3) ¹ |
| A1: Qwen3.5-2B → SAM 3 | 0.908 | 0.776 | 0.837 | 0.623 | 0.062 | 0.184 | 0.915 | 0.27 | 50.8 | 7963 |
| A1-4B: Qwen3.5-4B → SAM 3 | 0.923 | 0.789 | 0.851 | 0.633 | 0.046 | 0.171 | 0.917 | 0.36 | 55.5 | 9823 |
| A2: 2B + planner | 0.500 | 0.013 | 0.026 | 0.010 | 0.000 | 0.092 | 0.000 | 0.00 | 5.9 | 6503 |
| A2-8B: 8B + planner | 0.912 | 0.408 | 0.564 | 0.313 | 0.059 | 0.526 | 0.903 | 0.00 | 22.2 ² | 5024 ¹ |
| A2-8B-m: + trigger "concetto mancante" | 0.973 | 0.961 | **0.967** | 0.830 | 0.027 | 0.039 | 0.986 | 1.00 | 78.6 ² | 5026 ¹ |
| A2-8B-D: + trigger "candidati deboli" ⁴ | 0.973 | 0.961 | **0.967** | 0.830 | 0.027 | 0.039 | 0.986 | 1.00 | 78.6 ² | 5014 ¹ |
| A2-4B-m: 4B + planner + trigger "concetto mancante" | 0.923 | 0.789 | 0.851 | 0.634 | 0.046 | 0.171 | 0.917 | 0.36 | 54.8 | 9769 |
| B: 2B → GDINO ONNX → EViT-SAM | 0.315 | 0.382 | 0.345 | 0.136 | 0.598 | 0.618 | 0.621 | 0.00 | 515.9 | 10051 |
| B-torch: 2B → GDINO PyTorch → EViT-SAM | 0.493 | 0.447 | 0.469 | 0.230 | 0.435 | 0.447 | 0.618 | 0.09 | 33.7 | 7903 |
| C: Florence-2 → EViT-SAM | 0.750 | 0.158 | 0.261 | 0.136 | 0.062 | 0.237 | 0.417 | 0.00 | 6.5 | 5497 ³ |

### D2S holdout (33 foto, 199 oggetti)

| Architettura | P | R | F1 | mask AP | dup rate | merge rate | label acc | **top-level F1** | s/foto | picco VRAM MiB |
|---|---|---|---|---|---|---|---|---|---|---|
| **baseline**: Qwen3-VL-8B → SAM 3 | 0.455 | 0.985 | 0.622 | 0.882 | 0.543 | 0.015 | 0.117 | 0.933 | 16.5 | ~10 GB (VLM), poi ~5.7 GB (SAM 3) ¹ |
| A1: Qwen3.5-2B → SAM 3 | 0.685 | 0.940 | 0.792 | 0.866 | 0.315 | 0.015 | 0.128 | 0.932 | 7.5 | 7963 |
| A1-4B: Qwen3.5-4B → SAM 3 | 0.442 | 0.965 | 0.607 | 0.877 | 0.532 | 0.010 | 0.109 | 0.927 | 9.0 | 9889 |
| A2: 2B + planner | 0.914 | 0.854 | 0.883 | 0.785 | 0.081 | 0.045 | 0.100 | 0.909 | 1.6 | 9033 |
| A2-8B: 8B + planner | 0.774 | 0.945 | 0.851 | 0.852 | 0.226 | 0.030 | 0.112 | **0.959** | 5.5 ² | 5686 ¹ |
| A2-8B-m: + trigger "concetto mancante" | 0.467 | 0.985 | 0.633 | 0.879 | 0.531 | 0.015 | 0.112 | 0.935 | 12.2 ² | 5688 ¹ |
| A2-8B-D: + trigger "candidati deboli" ⁴ | 0.774 | 0.945 | 0.851 | 0.852 | 0.226 | 0.030 | 0.112 | **0.959** | 5.5 ² | 5674 ¹ |
| A2-4B-m: 4B + planner + trigger "concetto mancante" | 0.469 | 0.965 | 0.632 | 0.857 | 0.521 | 0.010 | 0.109 | 0.939 | 6.0 | 10581 |
| B: 2B → GDINO ONNX → EViT-SAM | 0.655 | 0.955 | 0.777 | 0.660 | 0.331 | 0.045 | 0.111 | 0.822 | 39.2 | 7955 |
| B-torch: 2B → GDINO PyTorch → EViT-SAM | 0.636 | 0.894 | 0.743 | 0.641 | 0.325 | 0.075 | 0.096 | 0.752 | 5.9 | 7069 |
| C: Florence-2 → EViT-SAM | 0.762 | 0.658 | 0.706 | 0.542 | 0.105 | 0.121 | 0.069 | 0.711 | 1.1 | 5447 ³ |

Note alle tabelle:

1. **Quando i modelli sono in VRAM.**
   - **Baseline e A2-8B**: VLM 8B e SAM 3 non sono mai in VRAM insieme. Il VLM da solo arriva
     a circa 8.9–10 GB. Nelle righe A2-8B il picco misurato è quello del solo SAM 3.
   - **A1, A2 e B**: il server del 2B resta in VRAM accanto al resto, e il picco include i
     suoi 2934 MiB.
   - **A1-4B e A2-4B-m**: lo stesso vale per il server del 4B, 4348 MiB appena avviato.
2. **Tempi di A2-8B.**
   - Incluso: il tempo di discovery misurato davvero per ogni richiesta all'8B.
   - Escluso: il cambio di modello VLM ↔ SAM 3. Il planner ne richiede uno in più per lotto
     di foto:
     1. VLM sul pass intero;
     2. SAM 3;
     3. VLM sui tile;
     4. SAM 3.

     Con i file già in page cache l'8B è pronto in 2–5 s e SAM 3 si carica in 2–3 s. Il
     tempo con i cambi compresi è nella sezione [Tempi end-to-end](#tempi-end-to-end-baseline-8b-contro-a2-8b-m).
3. **Picco di C.** Include il server del 2B, acceso ma non usato. Florence-2 +
   EfficientViT-SAM da soli, misurati in una seconda esecuzione, hanno un picco di 2508 MiB
   (dev) e 2458 MiB (D2S), con metriche identiche.
4. **A2-8B-D non è un run cieco.** Le sue costanti sono state scelte guardando queste stesse
   foto ([Variante D](#variante-d-del-trigger-candidati-deboli-e-small)). Le altre righe
   sono il run cieco originale.

### Dove va il tempo (s/foto, media)

| Architettura | discovery | detection | segmentazione | foto passate ai tile |
|---|---|---|---|---|
| baseline (D2S) | 13.2 | — | 3.3 | tutte |
| A1 dev / D2S | 19.7 / 4.9 | — | 31.1 / 2.6 | tutte |
| A2 dev / D2S | 3.9 / 1.2 | — | 2.0 / 0.5 | 0/1, 1/33 |
| A2-8B dev / D2S | 12.0 / 4.6 | — | 10.2 / 0.9 | 0/1, 2/33 |
| A2-8B-m dev / D2S | 41.9 / 9.6 | — | 36.7 / 2.6 | 1/1, 20/33 |
| A1-4B dev / D2S | 21.6 / 6.2 | — | 33.9 / 2.8 | tutte |
| A2-4B-m dev / D2S | 22.0 / 4.1 | — | 32.9 / 1.9 | 1/1, 16/33 |
| B dev / D2S | 19.5 / 4.9 | **485.4 / 33.4** | 10.9 / 0.9 | tutte |
| B-torch dev / D2S | 20.7 / 4.7 | 7.8 / 0.9 | 5.3 / 0.3 | tutte |
| C dev / D2S | — | 3.5 / 0.9 | 2.9 / 0.3 | tutte |

### Tempi end-to-end: baseline 8B contro A2-8B-m

I tempi sopra contano solo inferenza. Qui si misura un processo intero, dall'avvio di Python
ai file di output, con l'8B e SAM 3 caricati e scaricati davvero (`e2e.sh`). La baseline è
`object-finder find`. A2-8B-m va a fasi, perché l'8B e SAM 3 non stanno insieme in VRAM:

1. l'8B sul pass intero di tutte le foto;
2. SAM 3 sul pass intero, poi il trigger;
3. l'8B sui tile delle sole foto segnate;
4. SAM 3 sui tile.

Condizioni: GPU senza altri processi, verificato con `nvidia-smi` prima di ogni run. File
dei modelli in page cache: un avvio da disco costa di più (SAM 3, una volta riletto da
disco, ha impiegato 9 s invece di 3).

| Caso | Baseline 8B | A2-8B-m | Differenza |
|---|---|---|---|
| Cold, foto dev (va ai tile) | 96.5 s / 99.1 s | 103.8 s / 106.8 s | +7% |
| Cold, una foto D2S (non va ai tile) | 23.0 s | 14.6 s | −37% |
| Batch, D2S holdout (33 foto) | 569.7 s, 17.3 s/foto | 455.0 s, 13.8 s/foto | −20% |

- **Cold** vuol dire un processo nuovo per una foto sola. La foto dev è stata misurata due
  volte per variante, alternando. Per la foto D2S (`D2S_006615`) vale il secondo run di
  ognuna: nel primo della baseline SAM 3 è stato riletto da disco (32.8 s).
- **Batch** vuol dire un processo per tutte le 33 foto, un run per variante.
- **Qualità:** identica ai run a detection congelate. Scrivania F1 0.967 per entrambe; D2S
  top-level 0.933 per la baseline e 0.935 per A2-8B-m. Il trigger manda ai tile 20 foto su
  33, come prima.
- **Dove va il tempo nel batch.**
  - Baseline: discovery 431.5 s, segmentazione 107.7 s, riconciliazione 1.0 s; il resto
    (circa 30 s) è avvio, caricamenti e output.
  - A2-8B-m: 8B sul pass intero 133.1 s, SAM 3 sul pass intero 15.2 s, 8B sui tile 204.0 s,
    SAM 3 sui tile 78.5 s, riconciliazione e output 19.6 s. Ogni fase comprende il
    caricamento del suo modello.
- **Picco di VRAM:** 9.2–9.5 GB in tutti i run, cioè quello dell'8B (SAM 3 da solo resta
  sotto 5.7 GB, nota 1). Nel secondo avvio dell'8B di A2 resta in VRAM il contesto CUDA di
  torch: fra le due varianti il picco non cambia di più di 100 MiB.

Il −26% misurato sulle detection congelate diventa −20% end-to-end sul lotto. Su una foto
sola, A2-8B-m guadagna solo se il trigger non scatta.

## Cosa si impara

### A1 — il 2B regge gli oggetti grandi, perde la minuteria

- **D2S:** la discovery scende da 13.2 a 4.9 s/foto. Il top-level F1 resta lo stesso
  (0.932 contro 0.933) e il mask AP scende poco (0.866 contro 0.882).
- **Scrivania:** F1 0.837 contro 0.967, recall small 0.27 contro 1.00, merge rate 0.18.
  Il 2B non nomina graffette, penne e simili, e un concetto non nominato SAM 3 non lo cerca.
  È esattamente il rischio che la proposta prevedeva ("Qwen3.5-4B … se il 2B perde
  minuteria").

### A2 — il planner "scendi ai tile se vedi oggetti piccoli" si annulla da solo

- **Perché non scatta mai quando serve.** SAM 3 lavora a 1008 px. Su una foto 4096×3072 un
  oggetto COCO-small (32–96 px nativi) diventa di 8–24 px, e il pass intero non lo trova
  proprio. Sulla foto dev la detection più piccola del pass intero misura 35 px a
  risoluzione SAM, quindi la soglia dei 32 px non scatta mai. Il trigger dipende da ciò che
  il pass intero ha visto, e gli oggetti piccoli sono proprio quelli che non vede.
- **A2 con il 2B:** sull'immagine intera il 2B nomina solo "backpack". Il planner dice STOP
  e il risultato è F1 0.026.
- **A2-8B:** sull'immagine intera l'8B nomina 16 concetti, 7 dei quali senza nessuna
  detection (graffetta, laptop, siringa, tortellini, penna, nastro, beccuccio). Il planner
  dice lo stesso STOP: F1 0.564, recall small 0.00.
- **Su D2S A2-8B è il migliore della prova** (top-level 0.959). Qui gli oggetti sono grandi,
  e togliere i tile vale +0.03 di F1, lo stesso effetto già misurato in `report.md`
  (tiling −0.05). Lo stesso planner però distrugge la scrivania, quindi non è una regola
  utilizzabile.

**La variante A2-8B-m** scende ai tile anche quando un concetto nominato non ha detection
nel pass intero:

- **Scrivania:** qualità identica alla baseline (0.967).
- **D2S:** top-level 0.935 a 12.2 s/foto invece di 16.5, cioè −26% sulle detection
  congelate. End-to-end, con i cambi di modello, il lotto scende del 20% (sopra).
- **Limite:** su D2S scende ai tile 20 foto su 33: 2 per oggetti piccoli, 18 solo per un
  concetto senza detection ("document" 6 volte, "bar"/"snack bar"/"chocolate bar" 10). Solo
  in 6 di queste 18 i tile servono (analisi sotto).
- **Cosa non risolve:** non recupera il +0.03 del non-tiling su D2S.
- **Quanto è solida la prova:** è stata derivata da una sola foto dev.

#### Analisi degli errori del trigger: D2S diventa dev per il planner

Per ogni foto D2S si confronta il solo pass intero (run `a28`, stesse frasi dell'8B) con
A2-8B-m end-to-end. Vista top-level, matching class-agnostic come nel bench.

- **Le 13 foto che non scendono ai tile:** il pass intero non manca nessun oggetto.
- **Le 18 foto che scendono ai tile per un concetto senza detection:** in 9 il pass intero
  manca 12 oggetti, e i tile ne recuperano 8 in 6 foto. Nelle altre 12 i tile non
  recuperano niente. In tutto +8 TP e +19 FP.
- **Il concetto senza detection, letto a mano:**
  - inventato o fuori GT in 7 foto ("document", "plate", "pliers", "metal clip", "straw");
  - oggetto già trovato con un altro nome in 4 (la barretta chiamata "bar" è già
    "package");
  - oggetto davvero mancato in 5;
  - dubbio in 2.
- **Gli oggetti li recuperano i concetti nuovi della discovery sui tile**, non quello
  mancante, spesso con un'etichetta sbagliata. Il trigger quindi non dice "questo concetto è
  troppo piccolo", ma "questa foto guadagna da una seconda discovery ad alta risoluzione".
  Non ci sono veri sinonimi: canonicalizzare le stringhe su D2S non cambia niente.
- **Tetto:** con un trigger perfetto, 12 discese ai tile in meno da circa 14 s. Il lotto
  scenderebbe a circa 285 s invece di 455, con la stessa qualità. È un limite superiore,
  non misurato.

**Holdout:**

- **Cosa ha guardato l'analisi:** GT e predizioni delle 33 foto D2S.
- **I risultati sopra restano il run cieco originale.**
- **Da qui:** ogni variante del planner usa quelle 33 foto come dev, e va valutata su un
  holdout di scene disgiunte scelto prima del run.
- **Dentro D2S un holdout così non c'è.** Con i criteri di `scripts/import_d2s.py`, nessuna
  scena di validation non vista è idonea: 46 hanno meno di 4 oggetti, 23 sono multi-pezzo,
  18 sono clutter. In training le scene idonee sono 7 su 146.
- **Holdout nuovo: GraspNet-1Billion `test_novel`**, scene 160–189, una vista RealSense per
  scena: la più vicina alla verticale del tavolo (10.1–11.6°), scelta dalla sola geometria
  delle camere. Importer `scripts/import_graspnet.py`, lista in `data/graspnet_holdout_v1.txt`,
  fissata prima di qualunque run e senza aprire le RGB. 30 scene su 30, 212 istanze (4–9 per
  foto), nessuna sotto 32² px, 8 sotto 96². Lo zip passa `testzip`: CRC corretto per tutti i
  77430 file. Una scena che si rivelasse corrotta più avanti
  si documenta come eccezione tecnica: non si toglie perché difficile.
- **Cosa si misura su GraspNet:** metriche class-agnostic (F1, P/R, mask AP, duplicati e
  fusioni, recall per taglia). Le label GraspNet sono id di oggetto: l'etichetta conta poco.
  "Novel" vuol dire nuovo per il training di GraspNet, non per Qwen o SAM 3, e le scene
  188–189 possono avere oggetti simili a quelli visti. Licenza non commerciale: il dataset
  resta in `datasets/`, non si ridistribuisce.
- **Cosa prova GraspNet e cosa no:** prova la selettività del planner: discese ai tile
  evitate, tempo end-to-end, FP, duplicati e fusioni, recall persa su oggetti medi e grandi.
  Non prova il recupero della minuteria, perché di oggetti piccoli non ne ha. Quello resta
  affidato alla scrivania, ed eventualmente a un controllo separato su HOTS (scene tabletop
  con maschere di istanza) dopo GraspNet.
- **Ordine:** la variante del trigger si sviluppa e si congela sulle 33 D2S e sulla
  scrivania. Poi un solo confronto su GraspNet: baseline, A2 attuale, A2 nuovo.

#### Variante D del trigger: candidati deboli e small

Sviluppata sulle 33 foto D2S e sulla scrivania dopo l'analisi sopra, e **congelata** prima di
qualunque run su GraspNet. È una variante sperimentale candidata, non il comportamento di
default del prodotto: `arch.py a2 --trigger weak`.

- **Regola:** tile se il full ha una detection small a risoluzione SAM 3 (il trigger "small"
  di prima), oppure almeno **20** candidati di SAM 3 deboli e small.
  - Debole: score in (0.2, 0.5], cioè sopra 0.2 ma non sopra la soglia di istanza (> 0.5).
  - Small: lato medio √(w·h) del box sotto 32 px a risoluzione SAM 3 (1008), la stessa
    misura del trigger "small".
  - Si contano i candidati di tutti i prompt dei concetti del full, ROI esclusa. Vengono
    dallo stesso forward del pass intero, quindi niente forward in più.
- **Perché questo segnale:** i tile servono quando SAM 3 intravede tanti oggetti piccoli
  senza esserne sicuro. La scrivania ha 30 candidati così; fra le foto D2S che il trigger
  "small" non manda già ai tile, il massimo è 10. Nelle 9 combinazioni provate (soglia bassa
  0.1/0.2/0.3 × lato 24/32/48) la scrivania resta sempre sopra il doppio del massimo D2S.
- **Alternative scartate**, sulle stesse foto:
  - A, score massimo del concetto mancante: non separa. La scrivania scende ai tile solo con
    soglia ≤ 0.35, e lì D2S sta a F1 0.930–0.941;
  - B, pochi concetti: la scrivania è la foto con più concetti (16);
  - C, frazione di concetti mancanti ≥ 0.4: F1 0.962, ma la scrivania è a 0.4375, un
    margine fragile;
  - E, A oppure B: dominata.
- **Come sono state scelte le costanti:** 0.2, 0.5, 32 e 20 sono stati fissati dopo lo sweep
  sulle 33 D2S e sulla scrivania. Sono parametri di sviluppo, non validati, e non si
  ritoccano dopo GraspNet né dopo le altre foto di scrivania.
- **Controllo dell'implementazione:** un solo rerun (`a28w`), nessuno sweep. Conteggi,
  discese ai tile e TP/FP/FN coincidono con quelli dello sviluppo in tutte le 34 foto.
  - Scrivania: 30 candidati, scende ai tile, F1 0.967.
  - D2S: top-level 0.959, come A2-8B. Scendono solo le 2 foto già segnate dal trigger
    "small", nessuna per D. 5.5 s/foto contro i 12.2 di A2-8B-m, esclusi i cambi di modello.
- **Cosa lascia:** i tile recuperano 8 oggetti in 6 foto D2S, e D non ci scende. Con un
  oracolo che scende solo in quelle 6 il top-level sarebbe 0.968. D sta fra A2-8B-m (0.935)
  e l'oracolo. Rispetto al solo trigger "small" guadagna solo sulla scrivania; rispetto a
  "concetto mancante" evita tutte le 18 discese su D2S, perdendo quei +8 TP ma anche i +19 FP.
- **Prossimi passi:**
  1. un solo confronto su GraspNet fra baseline, A2-8B-m e A2-8B-D. Se lì D non scende,
     prova la specificità, non il recupero della minuteria: GraspNet non ne ha;
  2. prima di farne il default, etichettare e misurare le altre 3 foto di scrivania con la
     soglia ferma. Se D ne manca una si documenta, senza toccare il 20.
- **Esito su GraspNet: D fallisce** ([sotto](#holdout-graspnet-baseline-a2-8b-m-a2-8b-d)).

#### Holdout GraspNet: baseline, A2-8B-m, A2-8B-D

Un solo run per variante, con le costanti congelate, su 30 foto e 212 oggetti. Tempi
end-to-end di un processo intero (`e2e.sh`), con i cambi di modello; metriche class-agnostic
dal bench. GraspNet non annota parti, quindi, come per D2S, conta il top-level.

| Run | P | R | F1 [95% CI] | mask AP | AP50 | dup rate | merge rate | recall medium / large | foto ai tile | e2e s | s/foto | picco VRAM MiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline 8B → SAM 3 | 0.932 | 0.835 | 0.881 [0.794, 0.948] | 0.621 | 0.815 | 0.047 | 0.005 | 0.80 / 0.93 | 30 (sempre) | 276.5 | 9.2 | 9088 |
| A2-8B-m | 0.937 | 0.835 | **0.883** [0.796, 0.950] | 0.625 | 0.814 | 0.042 | 0.005 | 0.80 / 0.93 | 22 | 238.2 | 7.9 | 9359 |
| A2-8B-D | 0.910 | 0.717 | 0.802 [0.676, 0.904] | 0.527 | 0.688 | 0.012 | 0.005 | 0.68 / 0.83 | 1 | 115.8 | 3.9 | 9357 |

Tutte le colonne di qualità sono top-level. Recall sugli 8 oggetti sotto 96² px: 1.00 per
tutti e tre.

Gli intervalli della tabella sono di un run alla volta. Quelli sotto sono sulla differenza,
appaiati: 2000 ricampionamenti delle foto, con gli stessi indici per tutti i run e seed 0
come il bench (`paired_ci.py`).

| Differenza | ΔF1 [95% CI] | Δrecall [95% CI] | Δmask AP [95% CI] |
|---|---|---|---|
| A2-8B-m − baseline | +0.002 [+0.000, +0.007] | +0.000 [+0.000, +0.000] | +0.004 [−0.002, +0.008] |
| A2-8B-D − A2-8B-m | −0.081 [−0.158, −0.021] | −0.118 [−0.228, −0.029] | −0.099 [−0.189, −0.019] |
| A2-8B-D − baseline | −0.078 [−0.156, −0.019] | −0.118 [−0.228, −0.029] | −0.094 [−0.188, −0.016] |

- **La previsione era:** senza vera minuteria, D evita le discese ai tile del trigger
  "concetto mancante" senza perdere qualità. Metà regge: D scende in 1 foto su 30 (la 0188,
  per il ramo "small"; il ramo dei candidati deboli non scatta mai, massimo 10 contro 20)
  e dimezza il tempo di A2-8B-m. La qualità no: recall −0.118 e F1 −0.08 contro A2-8B-m.
- **Le perdite sono appaiate e vanno in una sola direzione.** Contro A2-8B-m, D perde 25
  oggetti in 8 foto e ne guadagna 1 in una sola (0167), e ha 3 FP in più nella 0171. Le perdite
  sono oggetti medi e grandi: 9 su 9 nella 0182, 6 su 7 nella 0176, 5 su 7 nella 0162.
  Gli intervalli dei singoli run si sovrappongono, quello appaiato sulla differenza no:
  ΔF1 −0.081 [−0.158, −0.021], Δrecall −0.118 [−0.228, −0.029]. Delle 9 foto con TP
  diversi, 8 vanno a A2-8B-m e 1 a D.
- **Perché:** anche qui a salvare gli oggetti è la seconda discovery sui tile, non la
  risoluzione. Sul pass intero l'8B non nomina intere famiglie di oggetti; sui tile le
  nomina ("connector", "plug", "grip", "toy bell"…), e SAM 3 le trova su tutta la foto. È lo
  stesso meccanismo visto su D2S: il trigger "concetto mancante" lo segue, D per costruzione
  no.
- **Esito, secondo la regola fissata prima del run:** D ha un calo netto di recall e F1 su
  scene senza minuteria, quindi **la variante è fallita**. Il 20 non si ritocca, e GraspNet
  non si usa più per sviluppare il trigger: una variante nuova vorrebbe un holdout nuovo.
- **A2-8B-m regge sull'holdout:** trova gli stessi oggetti della baseline in tutte le 30
  foto (177 TP ciascuno), con il 14% di tempo in meno. L'unica differenza è un duplicato in
  meno nella 0177, che A2-8B-m non manda ai tile: da lì viene il +0.002 di F1. L'intervallo
  appaiato di ΔF1, [+0.000, +0.007], sta tutto dentro ±0.01. È il margine del gate sulla
  scrivania, fissato dopo questo run: è una lettura, non un test registrato prima. Scende
  ai tile in 22 foto su 30, e quelle discese servono: 25 oggetti in 8 foto. È il primo
  risultato cieco del trigger "concetto mancante" fuori dalle foto su cui è nato.
- **Cosa non dice:** se due run trovano gli stessi oggetti in ogni foto, il bootstrap non
  vede variabilità, e l'intervallo della recall si chiude su zero. Vuol dire che su queste
  scene A2-8B-m non perde niente, non che non perderà mai. Il caso a rischio è una scena di
  minuteria in cui la discovery sul full non nomina una famiglia e il trigger non scatta.
  GraspNet non lo contiene: lo copre il [gate sulla scrivania](#gate-sulla-scrivania-prima-del-default).

#### Gate sulla scrivania prima del default

Fissato prima di annotare le foto: A2-8B-m diventa il default del prodotto solo se lo
passa. Il codice è il prodotto di `9a0b448` e A2-8B-m di `603fd0a`, trigger "concetto
mancante", senza ritocchi. Criteri, soglie, bande e procedura non cambiano dopo aver visto
le label.

- **Foto:** le 3 scrivanie senza label, IMG_20260823_094647976, _094704801 e _094712633.
  Il planner non le ha mai viste. Per il prodotto invece non sono cieche: la baseline ci è
  girata durante lo sviluppo, per esempio per l'OOM di SAM 3 sulla 094712633. `foto.jpg`
  resta fuori, perché A2-8B-m è nato lì.
- **Protocollo:**
  1. prima dei run, in `out/desk-gate-env.txt`: il commit (`git rev-parse HEAD`), lo
     sha256 dei GGUF, la revisione di SAM 3 e la versione di llama-server;
  2. `e2e.sh desk-base baseline` sulle 3 foto: un solo run, che dà tempi e output;
  3. `object-finder bench data --bootstrap --out out/e2e/desk-base`, poi correzione a mano
     nell'editor, esaustiva. Non basta sistemare box e maschere già presenti: va aggiunto
     ogni oggetto fisico mancante, minuteria compresa, vanno tolti i falsi positivi e
     corretti i parent. Pre-compilare dalla baseline favorisce la baseline, quindi il gate
     è più severo con A2-8B-m, non più facile;
  4. label chiuse: il loro sha256 va in `out/desk-gate-labels.sha256`. Da lì non si
     toccano più;
  5. solo allora `e2e.sh desk-a2m a2` sulle 3 foto, un solo run;
  6. le 3 foto nello split `holdout` di `data/split.yaml`, e `bench --report` su tutti e
     due.
- **Passa se valgono entrambe:**
  1. la recall sugli oggetti con box della GT sotto 96² px (bande tiny e small del bench)
     non scende: A2-8B-m ≥ baseline. Si contano gli oggetti delle 3 foto insieme, dai
     conteggi per banda, non dalla media dei due rapporti;
  2. F1 full, cioè su tutte le istanze, parti comprese, come la tabella dev, in
     micro-media sulle 3 foto: F1(A2-8B-m) − F1(baseline) ≥ −0.01.

  Mask AP, tempi e il resto si riportano, ma non diventano criteri a risultato visto.
- **Esito:** se passa, A2-8B-m diventa il default e la baseline resta come profilo quality
  (tile sempre). Se non passa, si documenta e A2-8B-m resta sperimentale: niente ritocchi
  al trigger su queste foto.

### Qwen3.5-4B — meglio del 2B, lontano dall'8B sulla minuteria

- **Scrivania:** F1 0.851 (2B 0.837, 8B 0.967), recall small 0.36 (2B 0.27, 8B 1.00). Il
  divario viene dalla discovery. Il 4B nomina 32 concetti contro 39, e fra quelli che
  mancano ci sono battery, pen, knife, usb stick, magnet, syringe e tortellini: concetti
  mai nominati, che SAM 3 quindi non cerca. A2-4B-m sulla scrivania scende ai tile e dà
  le stesse metriche di A1-4B.
- **Quantizzazione superiore: non provata.** Aveva senso solo con un 4B molto vicino all'8B
  e poco sotto sulla minuteria. Qui mancano 0.12 di F1. Il 4B non nomina 22 concetti
  dell'8B e ne nomina 15 diversi. Fra questi ci sono pencil e paperclip, vicini a pen e
  metal clip dell'8B. Nessuno lo ha misurato, ma è improbabile che il passaggio da Q4 a Q8
  recuperi questo divario.
- **D2S:** A2-4B-m dà top-level 0.939 a 6.0 s/foto. Si confronta con la baseline (0.933 a
  16.5 s/foto) e con A2-8B-m (0.935 a 12.2). Le differenze di top-level stanno sotto 0.01,
  cioè 1–2 oggetti su 199: è un pareggio. Il 4B sta in VRAM accanto a SAM 3 (picco
  10.6 GB), quindi non paga il cambio di modello che A2-8B-m escluderebbe dal tempo.
- **Il trigger resta poco selettivo anche col 4B.** Scende ai tile in 16 foto su 33, per
  concetti senza detection: "bar" 6 volte, "document" 4, "tea box" 2, "coffee bag" 2.
- **Rumore.** Il primo run di A2-4B-m, con `--cache-ram 0` sul server, dava sulla scrivania
  F1 0.859. La sola configurazione degli slot del server sposta il decoding greedy di
  circa 0.01. I due run di A1-4B danno invece metriche identiche: uno con la prompt cache
  di default, l'altro con `--cache-ram 1024`. In tabella c'è il secondo.

### B — l'export ONNX di Grounding DINO è il collo di bottiglia

- **Più frasi per forward, meno recall.** L'export `onnx-community` peggiora quando riceve
  più frasi nello stesso forward. Recall delle box sul pass intero di D2S:

  | Configurazione | Recall box |
  |---|---|
  | ONNX, 16 frasi per forward | 0.387 |
  | ONNX, 4 frasi | 0.573 |
  | ONNX, 1 frase | 0.834 |
  | PyTorch di riferimento, 16 frasi | 0.819 |

  fp16 e fp32 si comportano allo stesso modo. Il primo run di B, a 16 frasi, dava D2S
  top-level 0.610 e scrivania 0.283; è archiviato in `out/arch/b16/`.
- **Una frase per forward funziona, ma è lenta.** Richiede un forward per concetto: circa
  0.58 s ciascuno, e il backbone immagine viene ricalcolato ogni volta. Il grafo ha 158
  nodi Memcpy, cioè copie tra CPU e GPU. Sulla scrivania la sola detection costa 485 s.
- **Con PyTorch (B-torch) è veloce ma debole.** La detection costa 0.9 s/foto su D2S, ma la
  qualità è bassa: top-level 0.752, scrivania 0.469, dup rate 0.44. Grounding DINO Tiny con
  queste soglie trova meno oggetti e più doppioni di SAM 3.
- **EfficientViT-SAM non è il problema.** Usando come prompt le box della ground truth D2S,
  EfficientViT-SAM L1 dà un'IoU media della maschera di 0.955 (mediana 0.962, nessuna sotto
  0.5). La perdita viene dalle box.

### C — il più leggero e veloce, ma recall bassa

C è il più veloce (1.1 s/foto su D2S) e il più leggero (circa 2.5 GB). Però `<OD>` di
Florence-2 ha di fatto un vocabolario chiuso:

- **recall:** 0.658 su D2S, 0.158 sulla scrivania;
- **label acc:** 0.42 sulla scrivania.

Come fast profile non basta.

## Conclusione

1. **La baseline resta il profilo quality.** Nessuna architettura la supera in qualità su
   entrambi i dataset.
2. **La direzione più promettente è il planner con trigger "concetto mancante".** Dà la
   stessa qualità in meno tempo sulle scene semplici: −20% end-to-end sul lotto D2S, ma
   +7% su una foto sola che scende ai tile. Prima di farne il default deve passare il
   [gate sulla scrivania](#gate-sulla-scrivania-prima-del-default), fissato prima di
   annotare le 3 foto IMG. Va anche reso più selettivo: su D2S i tile servono
   in 6 foto su 18. La variante successiva si sviluppa sulle 33 foto D2S, ora dev per il
   planner, e va provata su un holdout nuovo. È la [variante D](#variante-d-del-trigger-candidati-deboli-e-small),
   congelata prima di GraspNet, e su GraspNet è fallita: perde 0.12 di recall su oggetti
   medi e grandi. Lì invece "concetto mancante" trova gli stessi oggetti della baseline in
   ogni foto (ΔF1 appaiato +0.002 [+0.000, +0.007]) col 14% di tempo in meno
   ([holdout GraspNet](#holdout-graspnet-baseline-a2-8b-m-a2-8b-d)).
3. **A1 può fare da profilo fast solo per scene con oggetti grandi.** Sulla minuteria cede.
4. **Qwen3.5-4B non sostituisce l'8B.** Sulla scrivania la qualità resta vicina a quella
   del 2B (F1 0.851). Su D2S, con il trigger "concetto mancante", pareggia la baseline in
   poco più di un terzo del tempo (6.0 contro 16.5 s/foto). È quindi un candidato fast
   profile per scene con oggetti grandi, al posto di A1-2B.
5. **B e C, così come sono, non sono utilizzabili.** B lo diventerebbe solo con un export
   ONNX di Grounding DINO corretto per più frasi (o con backbone e testo separati), e anche
   allora la qualità misurata con PyTorch resta sotto SAM 3.
6. **Non provati:** TensorRT EP, INT8, Qwen3.5 ONNX, EfficientViT-SAM L0.

## Riproducibilità

- **Output.** Tutti gli output sono in `out/arch/` e `out/e2e/` (ignorate da git):
  - stage 2 per architettura: `out/arch/<arch>-{dev,d2s}/stage2`;
  - report: `out/arch/report-<arch>-{dev,d2s}/report.md`;
  - log e picchi di VRAM (campionati con `nvidia-smi` ogni 250 ms);
  - tempi end-to-end: `out/e2e/<nome>` (stage 2, fasi), con accanto `.log`, `.vram` e
    `.time`; report in `out/e2e/report-<nome>`.
- **Codice.** Il runner sperimentale, i verificatori e i comandi per ogni riga sono in
  [`scripts/experiments/architectures/`](scripts/experiments/architectures/README.md).
  Il pacchetto `object_finder` non li importa. Il codice di prodotto è cambiato solo dopo
  i run: `llama_server` ora limita la prompt cache (`--cache-ram 1024`), e la baseline
  end-to-end dà le stesse metriche. Controllo: rieseguire C da lì dà metriche identiche.
- **Riprodurre un report.** Ogni riga si ricalcola dalle sue detection congelate:

  ```bash
  object-finder bench datasets/d2s/subset --split holdout \
      --report out/arch/<arch>-d2s/stage2 --report-out out/arch/report-<arch>-d2s
  ```
