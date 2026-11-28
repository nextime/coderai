#!/bin/sh
# Build glm-flash-lite (github.com/sybil-solutions/glm-flash-lite) for coderai, in its own venv.
#
#   glmflashlite.sh PREFIX GIT_REF CUDA_ARCHS [PYTHON] [REPO_URL] [EXLLAMAV3_REF]
#
# Run on a host (codai/api/engines/glmflashlite.py) and in the coderai-glmflashlite pod image alike.
# The engine's own image is lmsysorg/sglang v0.5.20 plus ExLlamaV3 v1.5.1; only torch, Triton,
# fastapi/uvicorn and transformers are used from that stack, so the venv here is that much of it:
# torch 2.13.0+cu130 (the version the measurements ran on, which brings Triton 3.7.1 -- the
# engine's data/triton_pin_exact.json was tuned on it), ExLlamaV3 at the same commit, and the
# repo's scripts/install.sh, which compiles its seven torch extensions into src/build/ so the
# first start compiles none of them. Needs nvcc (CUDA 13, to match cu130) and no GPU.
set -eu
PREFIX=$1; REF=$2; ARCHS=$3; PY=${4:-python3}; REPO=${5:-https://github.com/sybil-solutions/glm-flash-lite}
EXL3_REF=${6:-958ec933361b24eb8426ec7222e5b0062a679dcd}
EXL3_REPO=${GLMFLASHLITE_EXLLAMAV3_REPO:-https://github.com/turboderp-org/exllamav3}
TORCH_VERSION=${GLMFLASHLITE_TORCH_VERSION:-2.13.0}
TORCH_INDEX=${GLMFLASHLITE_TORCH_INDEX:-https://download.pytorch.org/whl/cu130}
SRC="$PREFIX/src"
# torch's extension builder takes the compiler the INTERPRETER was built with unless CXX says
# otherwise; a standalone CPython (python-build-standalone, coderai's image) names clang++, which
# CUDA 13 then refuses. gcc/g++ when nothing else is set.
if [ -z "${CXX:-}" ] && command -v g++ >/dev/null 2>&1; then
  CC=${CC:-gcc}; CXX=g++; CUDAHOSTCXX=${CUDAHOSTCXX:-g++}; export CC CXX CUDAHOSTCXX
fi
mkdir -p "$PREFIX"
if [ ! -d "$SRC/.git" ]; then git init -q "$SRC"; git -C "$SRC" remote add origin "$REPO"; fi
git -C "$SRC" fetch -q --depth 1 origin "$REF"
git -C "$SRC" checkout -q --force FETCH_HEAD
# "80;86;89;90" -> "8.0;8.6;8.9;9.0", the form torch's extension builder reads
TARCH=$(echo "$ARCHS" | tr ',' ';' | awk -F';' '{for(i=1;i<=NF;i++){a=$i; printf "%s%s.%s", (i>1?";":""), substr(a,1,length(a)-1), substr(a,length(a))}}')
V="$PREFIX/venv/bin"
# GLMFLASHLITE_STAGE=venv builds the venv (torch + ExLlamaV3, the long part) and stops;
# GLMFLASHLITE_STAGE=ext builds only the engine's extensions into an existing venv.
if [ "${GLMFLASHLITE_STAGE:-all}" != "ext" ]; then
rm -rf "$PREFIX/venv"
# A distro interpreter may ship without ensurepip (Debian's python3.X-venv split): fall back to uv.
if ! "$PY" -m venv "$PREFIX/venv" 2>/dev/null; then
  rm -rf "$PREFIX/venv"
  command -v uv >/dev/null 2>&1 || { echo "$PY has no ensurepip and uv is not installed"; exit 1; }
  uv venv -q --seed -p "$PY" "$PREFIX/venv"
fi
"$V/pip" install -q --no-cache-dir --upgrade pip wheel setuptools ninja
"$V/pip" install -q --no-cache-dir "torch==$TORCH_VERSION" --index-url "$TORCH_INDEX"
"$V/pip" install -q --no-cache-dir fastapi uvicorn safetensors "transformers>=5" huggingface_hub \
    numpy tokenizers marisa-trie pydantic rich pillow
X="$PREFIX/exllamav3-src"
rm -rf "$X"; git init -q "$X"; git -C "$X" remote add origin "$EXL3_REPO"
git -C "$X" fetch -q --depth 1 origin "$EXL3_REF"; git -C "$X" checkout -q --force FETCH_HEAD
# --no-deps as the engine's own image does: torch is the one above, never a second one.
PATH="$V:$PATH" TORCH_CUDA_ARCH_LIST="$TARCH" MAX_JOBS="${MAX_JOBS:-4}" \
  "$V/pip" install -q --no-cache-dir --no-build-isolation --no-deps "$X"
rm -rf "$X"
"$V/python" -c "import exllamav3, torch; print('exllamav3', getattr(exllamav3, '__version__', '?'), 'torch', torch.__version__)"
fi
# The switch that makes a later load() import the prebuilt .so instead of asking ninja again
# (whose dependency files name CUDA headers a runtime without the toolkit lacks): off unless
# CODERAI_PREBUILT_EXT=1, which the adapter sets. See coderai_prebuilt_ext.py.
HOOK=${CODERAI_PREBUILT_HOOK:-$(dirname "$0")/coderai_prebuilt_ext.py}
SP=$("$V/python" -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
cp "$HOOK" "$SP/coderai_prebuilt_ext.py"
echo "import coderai_prebuilt_ext" > "$SP/coderai_prebuilt_ext.pth"
if [ "${GLMFLASHLITE_STAGE:-all}" = "venv" ]; then echo "GLMFLASHLITE_VENV_BUILT $PREFIX"; exit 0; fi
# The engine's own pre-build of its extensions (expert cache, CPU tier -mavx2/-mfma/-mf16c,
# fused hyper-connection, fast split, nv_tier, nv2) into src/build/. torch's extension builder
# runs `ninja` and `python3` from PATH, both from the venv.
PATH="$V:$PATH"; export PATH
TORCH_CUDA_ARCH_LIST="$TARCH" MAX_JOBS="${MAX_JOBS:-4}" bash "$SRC/scripts/install.sh" "$SRC"
test -d "$SRC/build" || { echo "glm-flash-lite: no build/ after install.sh"; exit 1; }
echo "{\"engine\": \"glmflashlite\", \"repo\": \"$REPO\", \"ref\": \"$REF\", \"archs\": \"$ARCHS\", \"exllamav3\": \"$EXL3_REF\", \"torch\": \"$TORCH_VERSION\", \"torch_index\": \"$TORCH_INDEX\"}" > "$PREFIX/CODERAI_BUILD.json"
echo "GLMFLASHLITE_BUILT $PREFIX"
