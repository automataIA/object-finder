# Esperimenti: architetture alternative

Questa cartella contiene il codice che ha prodotto i numeri di
[`bench-architetture.md`](../../../bench-architetture.md). Confronta le tre architetture di
[`proposta.md`](../../../proposta.md) con la pipeline attuale.

È solo sperimentale:

- `object_finder` non importa niente da qui;
- niente di questa cartella è nel percorso runtime del prodotto.

Tutti i comandi si lanciano dalla root del repo.

| File | Cosa fa |
|---|---|
| `arch.py` | Esegue un'architettura (`a2`, `b`, `b-torch`, `c`) e salva lo stesso `*.stage2.json` della pipeline. Così `object-finder bench --report` le misura con la stessa riconciliazione, le stesse metriche e la stessa GT. `phrases` raccoglie in anticipo le frasi del VLM. |
| `run.sh` | Genera una riga dei risultati: `arch.py` su dev e D2S holdout, picco di VRAM, poi `bench`. |
| `full_raw.py` | Il pass intero di A2 senza soglia di SAM 3: score e box di tutti i candidati per prompt, senza maschere. Sono i segnali su cui è stata sviluppata la variante D del trigger. |
| `e2e.py`, `e2e.sh` | Tempo end-to-end di A2-8B-m (o A2-8B-D, `--trigger weak`) con i cambi di modello veri, contro `object-finder find` (la baseline): processo intero, dall'avvio di Python ai file di output. |
| `arch_table.py` | Stampa le tabelle di `bench-architetture.md` dai report di `bench`, dai tempi nei meta e dai picchi di VRAM. |
| `paired_ci.py` | Intervalli bootstrap appaiati sulla differenza fra run sulle stesse foto (ΔF1, Δrecall, Δmask AP top-level), con la riconciliazione e le metriche del bench. |
| `gdino_check.py` | Confronta la recall delle box sul pass intero di D2S: export ONNX di Grounding DINO (fp16/fp32) contro il PyTorch originale. Il numero di frasi per forward si passa come argomento. |
| `gdino_diff.py` | Dà a ONNX e PyTorch lo stesso input su un'immagine, e confronta logit, box e preprocessing. |
| `evit_check.py` | Controlla EfficientViT-SAM: usa le box della GT D2S come prompt e misura l'IoU delle maschere contro la GT. |

Non esiste un verificatore per Florence-2: C si valuta solo con il bench completo.

## Modelli (revisioni fissate)

| Modello | Repo @ revisione | Runtime |
|---|---|---|
| Qwen3.5-2B | `unsloth/Qwen3.5-2B-GGUF@f6d5376be1edb4d416d56da11e5397a961aca8ae`, `Qwen3.5-2B-Q4_K_M.gguf` + `mmproj-F16.gguf` | llama-server `--reasoning off` |
| Qwen3.5-4B | `unsloth/Qwen3.5-4B-GGUF@e87f176479d0855a907a41277aca2f8ee7a09523`, `Qwen3.5-4B-UD-Q4_K_XL.gguf` + `mmproj-F16.gguf` | llama-server `--reasoning off` |
| Qwen3-VL-8B (baseline) | `unsloth/Qwen3-VL-8B-Instruct-GGUF@b93a7ee713758252c555be4210c00540df954dc2`, Q6_K + `mmproj-F16.gguf` | llama-server |
| SAM 3 | `facebook/sam3` (gated), come nel prodotto | transformers |
| Grounding DINO Tiny ONNX | `onnx-community/grounding-dino-tiny-ONNX@ff690b0a8050566c290287545bd059350f3e9096`, `onnx/model_fp16.onnx` | onnxruntime-gpu 1.30.0, CUDA EP |
| Grounding DINO Tiny | `IDEA-Research/grounding-dino-tiny@a2bb814dd30d776dcf7e30523b00659f4f141c71` | transformers |
| EfficientViT-SAM L1 | `mit-han-lab/efficientvit-sam@a2f0c5929196a13ef1ffc9338d3f9e482e1e0e68`, `onnx/l1_{encoder,decoder}.onnx` | onnxruntime-gpu 1.30.0, CUDA EP |
| Florence-2-base-ft | `florence-community/Florence-2-base-ft@0b03b6f15a4a211370fb204aee4e7dd48887ea37` | transformers, fp16 |

I modelli su Hugging Face si scaricano da soli in cache al primo uso. I GGUF invece vanno
scaricati a mano, come nel README principale:

```bash
uv run hf download unsloth/Qwen3.5-2B-GGUF Qwen3.5-2B-Q4_K_M.gguf mmproj-F16.gguf \
    --revision f6d5376be1edb4d416d56da11e5397a961aca8ae --local-dir models/qwen3.5-2b
uv run hf download unsloth/Qwen3.5-4B-GGUF Qwen3.5-4B-UD-Q4_K_XL.gguf mmproj-F16.gguf \
    --revision e87f176479d0855a907a41277aca2f8ee7a09523 --local-dir models/qwen3.5-4b
```

`onnxruntime-gpu` non è una dipendenza del progetto. `run.sh` lo aggiunge solo per la
durata del comando (`uv run --with onnxruntime-gpu==1.30.0`), per `b`, `b-torch` e `c`.

## Server del VLM

`arch.py` si collega a un llama-server già acceso (`--vlm-url`, di default
`http://127.0.0.1:47811/v1`). Qwen3.5 va avviato con **`--reasoning off`**: senza quel
flag il modello ragiona e non restituisce il JSON richiesto.

```bash
llama-server -m models/qwen3.5-2b/Qwen3.5-2B-Q4_K_M.gguf --mmproj models/qwen3.5-2b/mmproj-F16.gguf \
    -ngl 99 -c 8192 --host 127.0.0.1 --port 47811 --reasoning off
```

Le righe 4B usano lo stesso comando con i file del 4B, più **`--cache-ram 1024`**. Di default
llama-server tiene fino a 8 GiB di prompt cache in RAM, circa 140 MiB per richiesta con
immagine. Le richieste di discovery non si ripetono mai, quindi quella cache non serve. Su
una macchina da 32 GB, però, si somma a SAM 3 e al bench e manda l'host in OOM. Non usare
`--cache-ram 0`: spegne anche `--cache-idle-slots`, la cache KV unificata dei 4 slot si
riempie e il server va in errore.

L'8B non sta in VRAM insieme a SAM 3. Per le righe A2-8B quindi si procede in due fasi:

1. si raccolgono le frasi con il solo VLM acceso (`phrases`);
2. si spegne il server e si esegue `a2 --phrases`.

## Una riga per risultato

Ogni comando scrive in `out/arch/` (ignorata da git):

- `out/arch/<nome>-{dev,d2s}/stage2`;
- `out/arch/<nome>-{dev,d2s}.{log,vram}`;
- `out/arch/report-<nome>-{dev,d2s}/report.md`.

A1 non è un'architettura nuova: è la pipeline di prodotto collegata al server del 2B, con
lo stesso formato di output.

```bash
uv run object-finder find data/images/foto.jpg --out out/arch/a1-dev \
    --vlm-url http://127.0.0.1:47811/v1 --stage2 out/arch/a1-dev/stage2
uv run object-finder find datasets/d2s/subset/images/*.jpg --out out/arch/a1-d2s \
    --vlm-url http://127.0.0.1:47811/v1 --stage2 out/arch/a1-d2s/stage2
uv run object-finder bench datasets/d2s/subset --split holdout \
    --report out/arch/a1-d2s/stage2 --report-out out/arch/report-a1-d2s
uv run object-finder bench data --report out/arch/a1-dev/stage2 --report-out out/arch/report-a1-dev
```

Le altre righe:

```bash
R=scripts/experiments/architectures

# con il server del 2B acceso
$R/run.sh a2 a2                       # planner, trigger "small"
$R/run.sh b b                         # GDINO ONNX, una frase per forward
$R/run.sh b-torch b-torch             # GDINO PyTorch, 16 frasi per forward
$R/run.sh c c                         # Florence-2 (il VLM non serve)

# con il server del 4B acceso (A1-4B: i comandi A1 sopra, con out/arch/a1-4b-*)
$R/run.sh a2-4b-m a2 --trigger missing

# A2 con l'8B: prima le frasi, con il solo server dell'8B acceso (porta 47812)...
uv run python $R/arch.py phrases data/images/foto.jpg \
    --stage2 out/arch/phrases-8b-dev.json --vlm-url http://127.0.0.1:47812/v1
uv run python $R/arch.py phrases datasets/d2s/subset/images/*.jpg \
    --stage2 out/arch/phrases-8b-d2s.json --vlm-url http://127.0.0.1:47812/v1
# ...poi, a server spento, SAM 3 da solo
$R/run.sh a28 a2 --phrases 'out/arch/phrases-8b-{set}.json'
$R/run.sh a28m a2 --phrases 'out/arch/phrases-8b-{set}.json' --trigger missing
$R/run.sh a28w a2 --phrases 'out/arch/phrases-8b-{set}.json' --trigger weak   # variante D
uv run python $R/full_raw.py datasets/d2s/subset/images/*.jpg \
    --phrases out/arch/phrases-8b-d2s.json --out out/arch/raw-d2s   # candidati grezzi

uv run python $R/arch_table.py        # tabelle di bench-architetture.md
```

La baseline è la pipeline di prodotto. Le sue detection sono in `out/dev-en/stage2` e
`out/d2s-v2/stage2`.

## Tempi end-to-end

I tempi di `run.sh` per A2-8B escludono i cambi di modello: le frasi dell'8B sono raccolte
prima. `e2e.sh` misura invece un processo intero, con l'8B e SAM 3 caricati e scaricati
davvero. A2-8B-m ne fa fino a due per tipo:

1. l'8B sul pass intero;
2. SAM 3;
3. l'8B sui tile;
4. SAM 3.

Il confronto è `object-finder find`. `e2e.sh` parte solo se `nvidia-smi` non mostra altri
processi sulla GPU. Scrive in `out/e2e/<nome>` stage 2, log, picco di VRAM e tempo.

```bash
export OBJECT_FINDER_VLM=... OBJECT_FINDER_MMPROJ=...   # i GGUF dell'8B
$R/e2e.sh cold-base-dev baseline data/images/foto.jpg   # cold: una foto, processo nuovo
$R/e2e.sh cold-a2-dev a2 data/images/foto.jpg
$R/e2e.sh batch-base-d2s baseline datasets/d2s/subset/images/*.jpg
$R/e2e.sh batch-a2-d2s a2 datasets/d2s/subset/images/*.jpg

# holdout GraspNet (un solo run per variante), poi il bench su ognuno
G=(datasets/graspnet/holdout/images/*.png)
$R/e2e.sh gn-base baseline "${G[@]}"
$R/e2e.sh gn-a2m a2 "${G[@]}"
$R/e2e.sh gn-a2d a2 "${G[@]}" --trigger weak
for n in gn-base gn-a2m gn-a2d; do
  uv run object-finder bench datasets/graspnet/holdout --split holdout \
      --report out/e2e/$n/stage2 --report-out out/e2e/report-$n
done
uv run python $R/paired_ci.py datasets/graspnet/holdout holdout \
    base=out/e2e/gn-base/stage2 a2m=out/e2e/gn-a2m/stage2 a2d=out/e2e/gn-a2d/stage2
```

Le verifiche:

```bash
uv run --with onnxruntime-gpu==1.30.0 python $R/gdino_check.py 1   # frasi per forward
uv run --with onnxruntime-gpu==1.30.0 python $R/gdino_diff.py
uv run --with onnxruntime-gpu==1.30.0 python $R/evit_check.py l1
```
