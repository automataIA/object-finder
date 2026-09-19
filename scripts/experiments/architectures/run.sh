#!/usr/bin/env bash
# Una riga di bench-architetture.md: arch.py su dev (foto) e D2S holdout, picco di VRAM
# (nvidia-smi ogni 250 ms), poi `object-finder bench` sulle detection congelate.
#
#   run.sh NOME ARCH [opzioni di arch.py]
#
# {set} nelle opzioni diventa dev / d2s. Esempi:
#   run.sh c c
#   run.sh a28m a2 --phrases 'out/arch/phrases-8b-{set}.json' --trigger missing
#
# Da lanciare dalla root del repo. SAM 3 è gated: HF_TOKEN da .env, se c'è.
set -u
[ $# -ge 2 ] || { sed -n 2,11p "$0"; exit 2; }
name=$1 arch=$2; shift 2
here=$(dirname "$0")
[ -f .env ] && { set -a; . ./.env; set +a; }
with=(); [ "$arch" != a2 ] && with=(--with onnxruntime-gpu==1.30.0)
for set in dev d2s; do
  if [ $set = dev ]; then imgs=(data/images/foto.jpg); data=(data)
  else imgs=(datasets/d2s/subset/images/*.jpg); data=(datasets/d2s/subset --split holdout); fi
  opts=("${@//\{set\}/$set}")
  out=out/arch/$name-$set
  rm -rf "$out"; mkdir -p "$out"
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 250 > "$out.vram" &
  mon=$!
  uv run "${with[@]}" python "$here/arch.py" "$arch" "${imgs[@]}" --stage2 "$out/stage2" "${opts[@]}" > "$out.log" 2>&1
  rc=$?
  kill $mon
  echo "$name-$set: exit $rc, $(ls "$out/stage2" | wc -l) foto, picco $(sort -n "$out.vram" | tail -n 1) MiB"
  [ $rc = 0 ] || continue
  uv run object-finder bench "${data[@]}" --report "$out/stage2" --report-out "out/arch/report-$name-$set" \
    > "out/arch/bench-$name-$set.log" 2>&1 || echo "$name-$set: bench fallito"
done
