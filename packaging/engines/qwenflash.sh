#!/bin/sh
# Build lean-qwenflash (github.com/MaxDevv/lean-qwenflash) for coderai, in its own venv.
#
#   qwenflash.sh PREFIX GIT_REF CUDA_ARCHS [PYTHON] [REPO_URL]
#
# Run on a host (codai/api/engines/qwenflash.py) and in the coderai-qwenflash pod image alike.
# torch (cu128), the vendored ExLlamaV3 and the three offload extensions are compiled for the
# listed archs. The extensions are built INTO src/qwen38-flash-offload/build/{nv,ec,nv2},
# the place the server's own QWEN_PREBUILT_EXT=1 switch loads them from: with it set the
# server imports the .so files directly, so a pod needs neither nvcc nor ninja at runtime.
set -eu
PREFIX=$1; REF=$2; ARCHS=$3; PY=${4:-python3}; REPO=${5:-https://github.com/MaxDevv/lean-qwenflash}
# torch's CUDA major must match the nvcc that compiles the extensions: cu128 for the pod
# image (CUDA 12.8 toolkit), cu130 on a host whose toolkit is CUDA 13.
TORCH_VERSION=${QWENFLASH_TORCH_VERSION:-2.8.0}
TORCH_INDEX=${QWENFLASH_TORCH_INDEX:-https://download.pytorch.org/whl/cu128}
SRC="$PREFIX/src"
mkdir -p "$PREFIX"
if [ ! -d "$SRC/.git" ]; then git init -q "$SRC"; git -C "$SRC" remote add origin "$REPO"; fi
git -C "$SRC" fetch -q --depth 1 origin "$REF"
git -C "$SRC" checkout -q --force FETCH_HEAD
# "80;86;89;90" -> "8.0;8.6;8.9;9.0", the form torch's extension builder reads
TARCH=$(echo "$ARCHS" | tr ',' ';' | awk -F';' '{for(i=1;i<=NF;i++){a=$i; printf "%s%s.%s", (i>1?";":""), substr(a,1,length(a)-1), substr(a,length(a))}}')
# A distro interpreter may ship without ensurepip (Debian's python3.X-venv split): fall back
# to uv, which seeds pip itself.
rm -rf "$PREFIX/venv"
if ! "$PY" -m venv "$PREFIX/venv" 2>/dev/null; then
  rm -rf "$PREFIX/venv"
  command -v uv >/dev/null 2>&1 || { echo "$PY has no ensurepip and uv is not installed"; exit 1; }
  uv venv -q --seed -p "$PY" "$PREFIX/venv"
fi
V="$PREFIX/venv/bin"
"$V/pip" install -q --no-cache-dir --upgrade pip wheel setuptools ninja
"$V/pip" install -q --no-cache-dir "torch==$TORCH_VERSION" --index-url "$TORCH_INDEX"
"$V/pip" install -q --no-cache-dir fastapi uvicorn safetensors jinja2 huggingface_hub
TORCH_CUDA_ARCH_LIST="$TARCH" MAX_JOBS="${MAX_JOBS:-8}" "$V/pip" install -q --no-cache-dir --no-build-isolation -e "$SRC/exllamav3"
EXT="$SRC/qwen38-flash-offload/build"
mkdir -p "$EXT/nv" "$EXT/ec" "$EXT/nv2"
cd "$SRC"
TORCH_CUDA_ARCH_LIST="$TARCH" MAX_JOBS="${MAX_JOBS:-8}" \
QWEN38_NV_BUILD="$EXT/nv" QWEN38_EC_BUILD="$EXT/ec" QWEN38_NV2_BUILD="$EXT/nv2" \
  "$V/python" compile_local.py
for n in nv/qwen38_nv ec/qwen38_ec nv2/qwen38_nv2; do
  test -f "$EXT/$n.so" || { echo "missing extension $EXT/$n.so"; exit 1; }
done
echo "{\"engine\": \"qwenflash\", \"repo\": \"$REPO\", \"ref\": \"$REF\", \"archs\": \"$ARCHS\", \"torch\": \"$TORCH_VERSION\", \"torch_index\": \"$TORCH_INDEX\"}" > "$PREFIX/CODERAI_BUILD.json"
echo "QWENFLASH_BUILT $PREFIX"
