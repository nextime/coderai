#!/bin/sh
# Build Project Maya (github.com/mw00/project-maya) for coderai.
#
#   maya.sh PREFIX GIT_REF CUDA_ARCHS [PYTHON] [REPO_URL] [LLAMA_CPP_COMMIT]
#
# Run on a host (codai/api/engines/maya.py) and in the coderai-maya pod image alike. The same
# steps as Maya's own docker/Dockerfile, without its interactive setup (maya.py), which would
# also download a model:
#   * llama.cpp's source at the commit Maya's setup.py pins (ggml's CPU backend and gguf-py);
#   * cmake -DMAYA_ENABLE_CUDA=ON -DMAYA_NATIVE_EXPERTS=ON for the listed archs, target `maya`
#     (the GLM-5.3-Flash engine; maya-ds4 / maya-mm3 serve other models);
#   * a venv with the server's and the pack builder's packages (setup.py's PY_PACKAGES).
# MAYA_PORTABLE=ON (the image's choice: an AVX2 baseline instead of this CPU's own flags) is the
# default; MAYA_PORTABLE=OFF builds for the machine it runs on.
set -eu
PREFIX=$1; REF=$2; ARCHS=$3; PY=${4:-python3}; REPO=${5:-https://github.com/mw00/project-maya}
LLAMA=${6:-3cf03257f219afbe7334045ff7c6a06ac68c627d}
PORTABLE=${MAYA_PORTABLE:-ON}
SRC="$PREFIX/src"
mkdir -p "$PREFIX"
if [ ! -d "$SRC/.git" ]; then git init -q "$SRC"; git -C "$SRC" remote add origin "$REPO"; fi
git -C "$SRC" fetch -q --depth 1 origin "$REF"
git -C "$SRC" checkout -q --force FETCH_HEAD
# Where setup.py puts llama.cpp, and where tools/_paths.py and the server look for gguf-py.
G="$SRC/third_party/llama.cpp"
if [ ! -f "$G/ggml/CMakeLists.txt" ] || [ ! -f "$PREFIX/.llama-$LLAMA" ]; then
  rm -rf "$G" "$PREFIX/llama.zip" "$PREFIX/llama.cpp-$LLAMA"
  curl -fsSL -o "$PREFIX/llama.zip" "https://github.com/ggml-org/llama.cpp/archive/$LLAMA.zip"
  ( cd "$PREFIX" && "$PY" -c "import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" llama.zip . )
  mkdir -p "$SRC/third_party"; mv "$PREFIX/llama.cpp-$LLAMA" "$G"; rm -f "$PREFIX/llama.zip"
  : > "$PREFIX/.llama-$LLAMA"
fi
V="$PREFIX/venv/bin"
if [ ! -x "$V/python" ]; then
  if ! "$PY" -m venv "$PREFIX/venv" 2>/dev/null; then
    rm -rf "$PREFIX/venv"
    command -v uv >/dev/null 2>&1 || { echo "$PY has no ensurepip and uv is not installed"; exit 1; }
    uv venv -q --seed -p "$PY" "$PREFIX/venv"
  fi
fi
"$V/pip" install -q --no-cache-dir --upgrade pip
# setup.py's PY_PACKAGES (cmake and ninja build the engine here too).
"$V/pip" install -q --no-cache-dir numpy jinja2 regex pyyaml tqdm requests cmake ninja pillow psutil "jsonschema>=4.18,<5"
NVCC=${CUDACXX:-$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)}
[ -x "$NVCC" ] || { echo "maya: nvcc not found (set CUDACXX)"; exit 1; }
CUDA_ROOT=$(dirname "$(dirname "$NVCC")")
JOBS=${MAX_JOBS:-$(( $(nproc) / 2 ))}; [ "$JOBS" -ge 1 ] || JOBS=1
PATH="$V:$PATH"; export PATH
cmake -S "$SRC" -B "$SRC/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DMAYA_ENABLE_CUDA=ON "-DCMAKE_CUDA_ARCHITECTURES=$ARCHS" \
    -DMAYA_NATIVE_EXPERTS=ON -DMAYA_BUILD_TESTS=OFF "-DMAYA_PORTABLE=$PORTABLE" \
    "-DCMAKE_CUDA_COMPILER=$NVCC" "-DCUDAToolkit_ROOT=$CUDA_ROOT" "-DMAYA_GGML_DIR=$G" \
    ${MAYA_HOST_COMPILER:+"-DCMAKE_CUDA_HOST_COMPILER=$MAYA_HOST_COMPILER"}
cmake --build "$SRC/build" --target maya -j "$JOBS"
test -x "$SRC/build/maya" || { echo "maya: no build/maya after the build"; exit 1; }
echo "{\"engine\": \"maya\", \"repo\": \"$REPO\", \"ref\": \"$REF\", \"archs\": \"$ARCHS\", \"llama_cpp\": \"$LLAMA\", \"portable\": \"$PORTABLE\"}" > "$PREFIX/CODERAI_BUILD.json"
echo "MAYA_BUILT $PREFIX"
