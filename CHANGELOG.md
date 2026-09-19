# Changelog

Formato: [Keep a Changelog](https://keepachangelog.com/it/1.1.0/).

## [Non rilasciato]

### Sicurezza
- `llama_server` sceglie una porta libera invece della 8080 fissa, e considera pronto il
  server solo con `/health` → 200 `{"status":"ok"}`. Prima un'altra applicazione in
  ascolto sulla 8080, che risponde 200 a qualunque path, veniva scambiata per il VLM e
  riceveva le foto (in locale; fallito con 413). Test in `tests/test_discovery.py`.
- Editor (`annotate`): ogni richiesta passa da `Handler._refusal`. Rifiuta con 403 un
  `Host` diverso da `127.0.0.1`/`localhost` (DNS rebinding, anche in lettura: le foto
  erano leggibili da `/image/`), un `Origin` estraneo (CSRF) e i POST senza
  `Content-Type: application/json`. Test end-to-end in `tests/test_editor_origine.py`.
- Foto personali spostate da root a `data/images/` (ignorata da git). `.gitignore` ora
  esclude le immagini in root, i `.bak` dell'editor e gli output di esperimenti.

### Modificato
- Le label dell'inventario sono in inglese («zaino» → «backpack», …): `vocabulary.yaml`,
  la GT di `data/labels/foto.json` e le fixture di regressione, rinominate 1:1. Tolti gli
  alias italiani. Le metriche geometriche non cambiano (i prompt di SAM 3 erano già in
  inglese); la traduzione dell'interfaccia resta un passo separato.
- Le soglie e i passi della riconciliazione sono in `reconcile.Params` (frozen, default
  identici alle vecchie costanti): ogni passo si può spegnere per le ablation.
- `find` logga i tempi per stage (discovery, segmentazione, riconciliazione).
- La maschera di un tile si codifica in RLE a dimensione immagine senza incollarla su una
  tela 4096x3072 (`geometry.encode_mask_at`): 74 → 4.7 ms per detection. Segmentazione
  delle 4 foto di test 252 → 155 s, detection byte-identiche (test di equivalenza in
  `tests/test_rle.py`).
- SAM 3: il testo di ogni prompt si codifica una volta sola (cache in `Segmenter.text`),
  i prompt passano 8 alla volta sullo stesso embedding del tile, e la passata full
  codifica l'immagine una volta invece di due (concetti e ROI insieme). Segmentazione
  delle 4 foto 155 → 117 s. In fp16 il batch sposta un po' i numeri (IoU mediana delle
  maschere 1.000, minima 0.982, una detection in più a score 0.500); P/R/F1, mask AP e
  istanze per foto invariati.
- Discovery: provate e scartate le richieste concorrenti agli slot di llama-server. Con 4
  alla volta (e 16384 token di contesto: con 8192 fallivano con "Context size has been
  exceeded.") la discovery di `foto` scende da 42 a 32 s, ma il decode in batch cambia i
  numeri e il greedy diverge: 35–38 concetti da un run all'altro, F1 0.954–0.973. In
  sequenza due run danno output identico (F1 0.967, mask AP 0.827). Restano sequenziali:
  metriche riproducibili prima di 10 s a foto.
- Discovery: resta greedy. Provato e scartato `presence_penalty` 1.5 della model card di
  Qwen3-VL contro i loop di enumerazione ("tool bench, tool box, tool cabinet, …"). Con 3
  run per variante, a 4 richieste concorrenti: run più stabili (Jaccard delle phrase fra
  run 0.79–0.94 → 0.91–0.97), ma su `foto` sparisce sempre la minuteria metallica:
  recall 0.961 → 0.882, F1 0.954–0.973 → 0.924–0.931, mask AP 0.809–0.830 → 0.743–0.745.
  Scartato anche il sampling completo della card (temperature 0.7, top_p 0.8): inventava
  oggetti (butter, cologne, printer). La prompt cache di llama.cpp (`cache_prompt`) non
  cambia i tempi: 42 s con e senza.
- I percorsi del VLM non sono più scritti nel codice: `find --vlm/--mmproj`, oppure
  `OBJECT_FINDER_VLM`/`OBJECT_FINDER_MMPROJ`. Senza, errore esplicito (o `--skip-discovery`).
- SAM 3 non legge più `os.environ["HF_TOKEN"]` a mano: huggingface_hub cerca da solo
  `HF_TOKEN` e poi il login di `hf auth login`. Prima, senza variabile, `KeyError`.
- `eval/` → `object_finder/eval/` e `web/` → `object_finder/web/`: finiscono nel wheel,
  e `annotate`/`bench` funzionano anche da pacchetto installato.
- Documenti di progettazione in `docs/design/`, `probe.py` in `scripts/`.
- Gli `id` delle istanze partono da 1 (inventario, overlay, nuove istanze dell'editor,
  label importate da D2S): il numero nell'overlay è quello che si conta a occhio. Le label
  già salvate con `id` da 0 restano valide: un `id` è solo un identificativo.
- Pulizia DRY, senza cambi di comportamento (report dev identico, tempi a parte):
  - la pre-compilazione delle label dalle predizioni era scritta due volte, in
    `bench --bootstrap` e nell'editor: ora `eval.run.prefill`;
  - le estensioni d'immagine erano due insiemi diversi (`find` apriva i `.bmp`, `bench`
    no): ora `geometry.IMAGE_EXT`;
  - `Endpoint.headers` al posto dell'header `Authorization` costruito in due moduli;
  - `reconcile.Params.same` al posto dello stesso predicato di duplicato in due fasi;
    `geometry.box_hull` al posto di due unioni di box scritte a mano;
  - via `geometry.touches_inner_edge` (inoltrava a `touches_crop_edge`) e
    `metrics._band` (mai usata).
- `llama_server` avvia llama-server con `--cache-ram 1024`: la prompt cache in RAM di
  default arriva a 8 GiB, circa 140 MiB per richiesta con immagine, e alla discovery non
  serve (nessuna richiesta si ripete). Con `0` il server spegne anche
  `--cache-idle-slots`, la KV unificata si riempie e va in segfault. Test in
  `tests/test_discovery.py`.
- Type check anche con ty (`ty==0.0.82` nel gruppo dev, `[tool.ty]` in `pyproject.toml`,
  step in CI accanto a pyright). Corrette nel codice 17 diagnostiche su 24, in tre punti:
  `stage2._det` tipizza il dict prima di spacchettarlo, `segmentation._instances`
  costruisce il box a 4 elementi, il test di regressione legge la fixture con
  `stage2.load` invece di una copia della stessa funzione. Le altre 7 vengono dai tipi di
  terzi (stub di transformers, gradio e socket; pycocotools, che ty legge dal sorgente):
  `# ty: ignore[regola]` sulla riga, col motivo accanto.

### Corretto
- Fusione fra concetti: vince la label con lo score SAM 3 più alto, non quella con più
  conferme (a parità, ancora l'alfabeto). Le conferme contavano i prompt, quindi un
  concetto del seme con due prompt batteva la frase scoperta, più specifica: su D2S un
  sacchetto di pasta diventava «backpack». Label palesemente sbagliate su D2S da 22 a 5;
  sulla foto di sviluppo label esatte da 71 a 67 su 73, count MAE 0.28 → 0.50. Geometria
  invariata. Fixture di regressione rigenerata (solo label), test in
  `tests/test_reconcile.py`.
- README, tabella D2S: tolta la colonna Count MAE. Si calcola per label, e le label di D2S
  (nomi di prodotto) non combaciano mai con le nostre: anche una foto perfetta aveva MAE
  ~1.3.
- `bench --report` scriveva sempre le stesse avvertenze: "soglie tarate su queste foto" e
  "GT bootstrappata dalla pipeline", false su un holdout con label altrui. Ora la prima
  dipende dallo split (solo `dev`), la provenienza della GT la dichiara `split.yaml`
  (`ground_truth:`; se manca, il report dice che non è dichiarata). La tabella delle
  istanze per foto compare solo se qualche foto non ha label: con 33 foto erano 33 colonne.
  La nota "meno di 3 foto, niente intervallo di confidenza" compare solo sotto le 3 foto.
- `vocabulary.yaml`: `can` non è più alias di «spray can». Su D2S ogni lattina diventava
  "spray can" e SAM 3, con quei prompt, non la trovava: 11 dei 14 oggetti mancati erano
  lattine, 9 in una foto sola (D2S_010525, 0 detection).
- `transformers>=4.57` → `>=5.9`. SAM 3 non c'è in 4.57, e fino a 5.8.1 `Sam3Model` vuole
  `text_embeds` come tensore invece che come output con `pooler_output`: con 5.8.1 `find`
  fallisce con "'BaseModelOutputWithPooling' object has no attribute 'shape'". Con 5.9.0
  il JSON di `foto` (`--skip-discovery`) è identico byte per byte a quello con 5.15.1.
- Annotazioni sbagliate trovate da pyright, senza effetto a runtime: `_Node.tiles` contiene
  anche `None` (la passata full), `Handler.surface` mappa su liste (gli omografi).
- `discovery.ask`: una risposta del VLM troncata a `max_tokens` non è JSON e faceva cadere
  l'intera pipeline. Ora si tengono le voci complete, con un warning.
- SAM 3 andava in CUDA OOM sulla passata full di una foto con 60 concetti
  (IMG_20260823_094712633, "Tried to allocate 1.97 GiB"). Il post-process di transformers
  calcola le maschere di tutti gli 8 prompt del batch prima di restituirle, a dimensione
  immagine e in int64 (100 MB l'una a 4096x3072). Ora `segmentation._instances` fa gli
  stessi conti un prompt e una maschera alla volta, in bool: istanze identiche bit per
  bit (140 confrontate, tile e full di `foto`).
- `e2e.sh` contava le foto con `$#`, quindi anche i flag: il run GraspNet con
  `--trigger weak` segnava 32 foto e 3.6 s/foto invece di 30 e 3.86. Ora conta solo gli
  argomenti che sono file. Verificato con `uv` e `nvidia-smi` finti: 30 foto con
  `--trigger weak`, `--trigger missing` e baseline. I numeri di `bench-architetture.md`
  erano già corretti a mano.

### Aggiunto
- `bench-architetture.md`: benchmark delle tre architetture di `proposta.md` (A:
  Qwen3.5-2B → SAM 3 con planner adattivo; B: 2B → Grounding DINO Tiny → EfficientViT-SAM;
  C: Florence-2 → EfficientViT-SAM) contro la baseline, su foto dev e D2S holdout, con la
  stessa riconciliazione. Nessuna batte la baseline in qualità. A1 (solo il 2B) pareggia su
  D2S (top-level F1 0.932 contro 0.933) a 7.5 invece di 16.5 s/foto, ma sulla scrivania
  scende a F1 0.837 (recall small 0.27). Il planner "tile se il pass intero vede oggetti
  piccoli" non scatta mai sulla scrivania (F1 0.564 con l'8B). Con il trigger "concetto
  nominato senza detection" la qualità è quella della baseline (0.967 dev, 0.935 D2S) con
  il 20% di tempo in meno sul lotto D2S, misurato end-to-end (26% senza i cambi di modello).
  L'export ONNX di Grounding DINO perde recall con più frasi per forward (0.39 a 16 frasi,
  0.83 a una). Codice di prodotto invariato: il runner sperimentale sta fuori dal pacchetto.
- `scripts/experiments/architectures/`: il codice di `bench-architetture.md` (`arch.py`, i
  verificatori di Grounding DINO ed EfficientViT-SAM, `arch_table.py`, `run.sh` per una
  riga di risultati) con un README di comandi, revisioni dei modelli e configurazioni.
  `object_finder` non lo importa. Rieseguito C con `run.sh`: metriche identiche.
- `report.md` §7, "Alternative architetturali benchmarkate": tre conclusioni e il link a
  `bench-architetture.md`. I tempi sono end-to-end: −20% sul lotto D2S, +7% su una foto sola
  che scende ai tile.
- `AGENTS.md`: ruff, ty e pyright, gli stessi controlli della CI, devono passare tutti. Le
  correzioni automatiche si fanno solo con ruff. pyright resta finché ty è in beta.
- `bench-architetture.md`: righe Qwen3.5-4B (UD-Q4_K_XL). A1-4B dà sulla scrivania F1
  0.851 (2B 0.837, 8B 0.967) e recall small 0.36: il 4B non nomina 22 concetti dell'8B.
  A2-4B-m (4B + trigger "concetto mancante") dà su D2S top-level 0.939 a 6.0 s/foto
  (baseline 0.933 a 16.5). La quantizzazione superiore non è stata provata: il divario
  sulla scrivania è troppo ampio. Nel README degli esperimenti: il server del 4B va
  avviato con `--cache-ram 1024`. Con la cache di default (8 GiB in RAM) l'host è andato
  in OOM; con `--cache-ram 0` il server va in segfault a KV pieno.
- Tempi end-to-end di A2-8B-m contro la baseline (`e2e.py`, `e2e.sh` negli esperimenti):
  processo intero, con l'8B e SAM 3 caricati e scaricati davvero, a GPU libera. Lotto D2S
  (33 foto) 569.7 → 455.0 s (−20%); una foto D2S che non scende ai tile 23.0 → 14.6 s; la
  foto dev, che ci scende, 96.5–99.1 → 103.8–106.8 s. Qualità identica ai run a detection
  congelate. Il trigger di A2 ora è `arch.plan`, lo stesso per `run_a2` ed `e2e.py`.
- `bench-architetture.md`: analisi degli errori del trigger "concetto mancante" su D2S. Delle
  18 foto che scendono ai tile solo per un concetto senza detection, in 6 i tile recuperano
  oggetti (+8 TP, +19 FP in tutto), e li trovano i concetti nuovi nati sui tile. Da qui le
  33 foto D2S sono dev per il planner. Con i criteri di `import_d2s.py` D2S non ha altre
  scene idonee per un holdout nuovo (validation 0, training 7 su 146).
- `scripts/import_graspnet.py`: holdout del planner da GraspNet-1Billion `test_novel.zip`.
  Scene 160–189, una vista RealSense per scena, la più vicina alla verticale del tavolo,
  scelta dalla sola geometria delle camere; converte RGB e label image nel formato di
  `bench`. Lista in `data/graspnet_holdout_v1.txt`, scritta prima di qualunque run: 30
  scene su 30, 212 istanze, 10.1–11.6° dalla verticale. Nessuna istanza sotto 32² px:
  l'holdout prova la selettività del planner, non il recupero della minuteria. Test in
  `tests/test_import_graspnet.py`.
- Variante D del trigger di A2 (`arch.py a2 --trigger weak`), sperimentale e **congelata**
  prima di GraspNet, non default del prodotto. Tile se il full ha una detection small,
  oppure almeno 20 candidati di SAM 3 con score in (0.2, 0.5] e lato medio sotto 32 px a
  risoluzione SAM 3. I candidati si contano dallo stesso forward del pass intero. Le
  costanti sono state scelte dopo lo sweep sulle 33 D2S e sulla scrivania: sono parametri
  di sviluppo, non validati. Un rerun conferma i numeri dello sviluppo: scrivania F1 0.967
  (scende ai tile), D2S top-level 0.959 senza discese dovute a D, 5.5 s/foto contro i 12.2
  del trigger "concetto mancante". `full_raw.py` salva i candidati grezzi del pass intero.
- `bench-architetture.md`: confronto congelato sull'holdout GraspNet (30 foto, un run per
  variante, tempi end-to-end). Baseline top-level F1 0.881 in 276.5 s; A2-8B-m 0.883 in
  238.2 s (22 foto ai tile); A2-8B-D 0.802 in 115.8 s (1 foto ai tile). D perde 25 oggetti
  medi e grandi in 8 foto, che in A2-8B-m recupera la seconda discovery sui tile: secondo la
  regola fissata prima del run la variante D è fallita, e il 20 non si ritocca. `e2e.py`
  accetta `--trigger missing|weak` (default `missing`) e scrive `weak_small` nei meta; la
  regola resta quella di `arch.py`.
- `paired_ci.py` negli esperimenti: bootstrap appaiato sulla differenza fra run sulle
  stesse foto, con gli stessi indici per tutti i run e le metriche del bench. Su GraspNet,
  A2-8B-m meno baseline: ΔF1 +0.002 [+0.000, +0.007]; i TP sono identici in tutte le 30
  foto (177), e l'unica differenza è un duplicato in meno. A2-8B-D meno A2-8B-m: ΔF1 −0.081
  [−0.158, −0.021]. In `bench-architetture.md` c'è anche il gate sulla scrivania, fissato
  prima di annotare le 3 foto IMG: A2-8B-m diventa default solo se la recall sotto 96² px
  non scende e ΔF1 full ≥ −0.01.
- Interfaccia web locale (`object-finder app`, extra `uv sync --extra app`, Gradio 6):
  scheda "Trova" (foto → overlay, conteggi per etichetta, JSON e PNG scaricabili, log
  in diretta) e scheda "Setup", un wizard in 4 passi (GPU e llama-server, token per il
  modello gated SAM 3, backend del VLM fra GGUF locali, server OpenAI-compatibile o
  nessuno, riepilogo). Al primo avvio si apre sul setup. Impostazioni in
  `~/.config/object-finder/settings.json`, senza chiavi API. Ascolta solo su
  `127.0.0.1`, niente link di condivisione, telemetria di Gradio spenta (la pagina chiama
  solo 127.0.0.1). Inglese o italiano secondo il locale del sistema: `gr.I18n` non basta,
  perché il frontend di Gradio 6.28 non ha l'italiano fra le sue lingue e resta in
  inglese. Test in `tests/test_app.py`; provata dal browser (setup completo e una
  ricerca su `foto`: 75 istanze, come da CLI).
- Discovery su qualunque server OpenAI-compatibile già attivo (Ollama, vLLM, LM Studio),
  al posto dei GGUF: `find --vlm-url URL --vlm-model NAME`, chiave in
  `OBJECT_FINDER_VLM_API_KEY`. Se l'host non è loopback o LAN, warning: le foto escono
  dalla macchina.
- `find --stage2 DIR`: salva le detection grezze di SAM 3 (`object_finder/stage2.py`),
  così le varianti della riconciliazione si misurano su CPU e sulle stesse maschere.
- `bench DATA --report STAGE2_DIR [--extra DIR...]`: tabella di ablation e baseline
  (SAM 3 a immagine intera + NMS, tiling + NMS) in `out/report/report.md`, con mask AP
  COCO class-agnostic, intervallo bootstrap sulle foto, recall per dimensione, istanze
  per foto anche senza label, sensibilità di F1 a ciascuna soglia, tempi per stage e
  galleria d'errori locale.
- `metrics.classify` (unica definizione di TP/FP/FN/duplicato/fusione), `mask_ap`,
  `bootstrap_ci`.
- `LICENSE` Apache-2.0 per il codice. I pesi di SAM 3 restano sotto la SAM License di Meta.
- Configurazione ruff (`E,F,W,I,N,B,UP,BLE`) e pyright (`standard`) in `pyproject.toml`.
  pyright a 0 errori (erano 47) e nel gruppo `dev`. Gli `ignore` sono solo al confine con
  librerie dagli stub più stretti del loro comportamento: pycocotools (in `geometry`, un
  solo punto), transformers (`segmentation`), COCO (`eval/metrics`), AnnotatedImage di
  Gradio.
- CI GitHub Actions: ruff, pyright e test senza GPU, torch CPU, Python 3.12, con l'extra
  `app`, così girano anche i test dell'interfaccia. Emulata in locale su una copia pulita
  (torch 2.14 CPU): tutto verde, 111 test.
- `README.md` in inglese: pipeline, risultati e ablation dal report di `bench` (con il
  limite dichiarato: una sola foto annotata, GT bootstrappata, soglie tarate su di essa),
  tempi per stage, avvio col wizard, alternative one-click, CLI, privacy, limiti noti.
  Nessuna foto e nessuna etichetta delle foto personali.
- `docs/adr/`: sei decisioni di architettura in inglese (due modelli dai ruoli disgiunti;
  tiling e riconciliazione; locale per default; discovery greedy e sequenziale; backend del
  VLM intercambiabile; deploy solo locale, senza launcher né demo ospitata).
- `scripts/import_d2s.py`: un subset di MVTec D2S (validation) nel formato di `bench`. Regola
  fissata prima di eseguire la pipeline: fuori le scene `clutter` (oggetto di disturbo non
  annotato) e quelle con confezioni di più pezzi annotate come un'istanza sola, una foto
  per scena con seed 0, almeno 4 oggetti: 33 foto, 199 oggetti. Tutto `holdout`. Immagini
  e label in `datasets/`, ignorata da git (CC BY-NC-SA 4.0). Test in
  `tests/test_import_d2s.py`.
- `bench --report`: riga «top-level instances only», la pipeline completa senza i figli
  annidati. Serve contro una GT piatta come D2S, dove l'immagine di un chicco stampata su
  una confezione diventa un figlio e quindi un falso positivo: su D2S 207 dei 235 falsi
  positivi erano figli annidati. Aggiunta dopo l'analisi degli errori, non prima.
- README: sezione "Public benchmark: MVTec D2S, zero-shot". Numeri del run cieco (prima
  del fix su `can`): tutte le istanze F1 0.598 contro 0.263 di tiling + NMS sulle stesse
  detection, top-level F1 0.904 [0.85, 0.95], mask AP 0.854; senza discovery recall 0.613
  contro 0.930. Dopo il fix, dichiarato a parte: top-level recall 0.980, F1 0.933, mask AP
  0.905. La tabella della foto di sviluppo è rimisurata col vocabolario attuale: `can`
  ora è un concetto a sé su `foto` (+8 detection), la pipeline le fonde (F1 0.967
  invariato, mask AP 0.832 → 0.827) mentre le baseline NMS si spostano (tiling + NMS F1
  0.485 → 0.477). ADR 0002 e Limitations aggiornati.
- README: immagine d'esempio in cima (`docs/images/d2s-example.jpg`, 1280×960): output di
  `find` col codice attuale su D2S_022729, 6 agrumi su 6, nessun falso positivo. È
  un'opera derivata da D2S, quindi resta sotto CC BY-NC-SA 4.0 e non sotto Apache-2.0:
  attribuzione e modifiche nella didascalia, eccezione dichiarata nella sezione License.
- `report.md`: report tecnico in italiano per chi non legge il codice. Modelli con
  revisione, logica dei tre stage, stack, protocollo di misura, risultati su D2S e sulla
  foto di sviluppo, ablation affiancate sui due set (anche dove un passo peggiora D2S),
  tabella delle scelte con l'alternativa scartata e il numero che la decide, buone
  pratiche, limiti. README: test 111 → 114, istanze senza ROI 99 → 98 (report attuale).
