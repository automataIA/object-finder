#!/usr/bin/env bash
# Tempo end-to-end di un processo intero (avvio di Python, caricamenti, cambi di modello,
# output), baseline 8B contro A2-8B-m o A2-8B-D. Picco di VRAM da nvidia-smi ogni 250 ms.
#
#   e2e.sh NOME baseline|a2 IMMAGINI... [--trigger missing|weak]
#
# baseline: `object-finder find` del prodotto. a2: e2e.py. GGUF da $OBJECT_FINDER_VLM e
# $OBJECT_FINDER_MMPROJ. Parte solo con la GPU libera: un altro processo sposta i tempi.
# Da lanciare dalla root del repo. SAM 3 è gated: HF_TOKEN da .env, se c'è.
set -u
[ $# -ge 3 ] || { sed -n 2,9p "$0"; exit 2; }
name=$1 arch=$2; shift 2
n=0; for f in "$@"; do [ -f "$f" ] && n=$((n + 1)); done   # le foto: $# conta anche i flag
here=$(dirname "$0")
[ -f .env ] && { set -a; . ./.env; set +a; }
busy=$(nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader)
[ -z "$busy" ] || { printf 'GPU occupata:\n%s\n' "$busy"; exit 1; }
models=(--vlm "${OBJECT_FINDER_VLM:?}" --mmproj "${OBJECT_FINDER_MMPROJ:?}")
out=out/e2e/$name
rm -rf "$out"; mkdir -p "$out"
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 250 > "$out.vram" &
mon=$!
t0=$(date +%s.%N)
if [ "$arch" = baseline ]; then
  uv run object-finder find "$@" --out "$out" --stage2 "$out/stage2" "${models[@]}" > "$out.log" 2>&1
else
  uv run python "$here/e2e.py" "$@" --out "$out" "${models[@]}" > "$out.log" 2>&1
fi
rc=$?
t1=$(date +%s.%N)
kill $mon
echo "$name: exit $rc, $n foto, $(awk -v a="$t0" -v b="$t1" -v n=$n 'BEGIN { printf "%.1f s, %.1f s/foto", b - a, (b - a) / n }'), picco $(sort -n "$out.vram" | tail -n 1) MiB" | tee "$out.time"
