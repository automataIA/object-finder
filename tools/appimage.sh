fetch#!/usr/bin/env bash
# dist/Object_Finder-x86_64.AppImage: object-finder-rs più due llama-server ufficiali di
# llama.cpp, CUDA 12.8 (con le sue librerie) e Vulkan, versioni e sha256 fissati. Il
# programma usa CUDA se c'è una NVIDIA con driver recente, altrimenti Vulkan. I pesi non
# ci sono: li scarica il programma al primo avvio. Serve una glibc ≥ quella che i binari
# chiedono: AppRun la controlla prima di partire.
set -euo pipefail

LLAMA=b12177
VULKAN_SHA=9b1e56f828ad3164b52f4c33946d495b3274e02dba94f569d2d168d5e8e218c2
CUDA_SHA=226e2af7525e838748ddd23dcfd5fad6c99a81b44a3ba7001e8660ab8a57bed7
CUDART_SHA=fff69ca746bfb00bd136d2306d92b356a6dddddc4443c83b8846f914f2f64853
TOOL=1.9.1
TOOL_SHA=ed4ce84f0d9caff66f50bcca6ff6f35aae54ce8135408b3fa33abfc3cb384eb0

root=$(cd "$(dirname "$0")/.." && pwd)
dist=$root/dist
cache=$dist/.cache
mkdir -p "$cache"

# scarica una volta, verifica sempre
fetch() {
    local url=$1 sha=$2 out=$cache/$3
    if [ ! -f "$out" ]; then
        curl -fL --retry 3 -o "$out.part" "$url"
        mv "$out.part" "$out"
    fi
    echo "$sha  $out" | sha256sum -c --quiet
}

rel=https://github.com/ggml-org/llama.cpp/releases/download/$LLAMA
fetch "$rel/llama-$LLAMA-bin-ubuntu-vulkan-x64.tar.gz" "$VULKAN_SHA" "llama-$LLAMA-vulkan.tar.gz"
fetch "$rel/llama-$LLAMA-bin-ubuntu-cuda-12.8-x64.tar.gz" "$CUDA_SHA" "llama-$LLAMA-cuda.tar.gz"
fetch "$rel/cudart-llama-$LLAMA-bin-ubuntu-cuda-12.8-x64.tar.gz" "$CUDART_SHA" "cudart-$LLAMA-cuda.tar.gz"
fetch "https://github.com/AppImage/appimagetool/releases/download/$TOOL/appimagetool-x86_64.AppImage" \
    "$TOOL_SHA" "appimagetool-$TOOL.AppImage"
chmod +x "$cache/appimagetool-$TOOL.AppImage"

# niente percorsi di questa macchina nei binari, né da Rust né dal C delle dipendenze
export RUSTFLAGS="--remap-path-prefix=$HOME=/build"
export CFLAGS="-ffile-prefix-map=$HOME=/build" CXXFLAGS="-ffile-prefix-map=$HOME=/build"

# la pagina prima: il binario la incorpora
(cd "$root/object-finder-ui" && trunk build --release)
cargo build --release --manifest-path "$root/object-finder-rs/Cargo.toml"

app=$cache/AppDir
rm -rf "$app" "$cache/x"
mkdir -p "$app/usr/bin" "$cache/x"/{vulkan,cuda,cudart}
cp "$root/object-finder-rs/target/release/object-finder-rs" "$app/usr/bin/"
# ogni llama-server ha RUNPATH=$ORIGIN: le sue librerie vanno accanto, in una cartella sua
for b in vulkan cuda; do
    tar xzf "$cache/llama-$LLAMA-$b.tar.gz" -C "$cache/x/$b" --strip-components=1
    mkdir -p "$app/usr/lib/llama/$b"
    cp -a "$cache/x/$b/llama-server" "$cache/x/$b/"*.so* "$app/usr/lib/llama/$b/"
done
tar xzf "$cache/cudart-$LLAMA-cuda.tar.gz" -C "$cache/x/cudart" --strip-components=1
cp -a "$cache/x/cudart/"*.so* "$app/usr/lib/llama/cuda/"
rm -rf "$cache/x"

# la glibc più nuova che chiede uno dei binari, per il controllo in AppRun
glibc=$(find "$app/usr" -type f \( -name '*.so*' -o -perm -u+x \) -exec objdump -T {} + 2>/dev/null |
    grep -o 'GLIBC_[0-9.]*' | sed 's/GLIBC_//' | sort -uV | tail -1)
sed "s/@GLIBC@/$glibc/" "$root/tools/appimage/AppRun" >"$app/AppRun"
chmod +x "$app/AppRun"
cp "$root/tools/appimage/object-finder.desktop" "$app/"
cp "$root/object-finder-ui/favicon.svg" "$app/object-finder.svg"

APPIMAGE_EXTRACT_AND_RUN=1 ARCH=x86_64 "$cache/appimagetool-$TOOL.AppImage" --no-appstream \
    "$app" "$dist/Object_Finder-x86_64.AppImage"
echo "pronto: $dist/Object_Finder-x86_64.AppImage (glibc ≥ $glibc)"
