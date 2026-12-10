#!/bin/sh
# Build Strata (github.com/Niko1221/Strata) for coderai: engines + its Terminal front end.
#
#   strata.sh PREFIX GIT_REF CUDA_ARCHS [REPO_URL]
#
# The SAME script runs on a host (codai/api/engines/strata.py, on first use) and in the
# coderai-strata pod image, so a model behaves the same on either. It runs Strata's own
# release script (tools/packaging/build_cuda_linux.sh) twice from one checkout:
#   * the Strata engine (Qwen3.8-Flash-Next and the other GGUF families), and
#   * the q4_lite shape engine (SHAPE=q4_lite: Qwen4-35B-A3B, `qwen4exp`), a component of its
#     own that Strata looks up under components/shapes/q4_lite/.
# Both are compiled for the listed archs (plus PTX for the last); the q4_lite package's second
# program (strata-q4-lite) uses Strata's own fixed arch list. The CUDA variant follows nvcc:
# CUDA 13 -> cuda13, CUDA 12 -> cuda12 (which Strata only packages WITH sm_60/61/70 in the list).
# Result:
#   PREFIX/terminal/bin/strata                         the launcher coderai runs
#   PREFIX/components/engine/<ver>-...                 the Strata engine component
#   PREFIX/components/shapes/q4_lite/engine/<ver>-...  the q4_lite engine component
#   PREFIX/venv                                        build-time tools only; the Terminal bundles its own CPython
#   PREFIX/CODERAI_BUILD.json                          what was built, from which commit, for which archs
set -eu
PREFIX=$1; REF=$2; ARCHS=$3; REPO=${4:-https://github.com/Niko1221/Strata}
SRC="$PREFIX/src"
mkdir -p "$PREFIX"
if [ ! -d "$SRC/.git" ]; then git init -q "$SRC"; git -C "$SRC" remote add origin "$REPO"; fi
git -C "$SRC" fetch -q --depth 1 origin "$REF"
git -C "$SRC" checkout -q --force FETCH_HEAD
cd "$SRC"
python3 -m venv "$PREFIX/venv"
"$PREFIX/venv/bin/pip" install -q --no-cache-dir -r terminal/requirements.txt -r terminal/requirements-build.txt cmake ninja
cudafull=$(nvcc --version | sed -n 's/.*release \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -1)
variant="cuda${cudafull%%.*}"
export PATH="$PREFIX/venv/bin:$PATH" PYTHON="$PREFIX/venv/bin/python" ARCHS VARIANT="$variant"
export CUDA_HOME="${CUDA_HOME:-$(dirname "$(dirname "$(command -v nvcc)")")}"
# The release script packages only programs that find their libraries beside them ($ORIGIN): a
# RUNPATH into the build machine's CUDA is refused (tools/packaging/elf_check.py).
rpath='-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON -DCMAKE_SKIP_BUILD_RPATH=OFF -DCMAKE_INSTALL_RPATH=$ORIGIN'
rm -rf "$PREFIX/out-engine" "$PREFIX/out-q4lite"
STRATA_CMAKE_EXTRA="$rpath" OUT="$PREFIX/out-engine" BUILD="$PREFIX/build-engine" \
  sh tools/packaging/build_cuda_linux.sh
SHAPE=q4_lite OUT="$PREFIX/out-q4lite" BUILD="$PREFIX/build-q4lite" Q4LITE_BUILD="$PREFIX/build-q4lite-host" \
  BUILD_VISION_DIR="$PREFIX/build-vision-q4lite" sh tools/packaging/build_cuda_linux.sh
rm -rf "$PREFIX/components/engine" "$PREFIX/components/shapes/q4_lite/engine"
mkdir -p "$PREFIX/components/engine" "$PREFIX/components/shapes/q4_lite/engine"
cp -a "$PREFIX"/out-engine/*/ "$PREFIX/components/engine/"
cp -a "$PREFIX"/out-q4lite/*/ "$PREFIX/components/shapes/q4_lite/engine/"
ver=$(sed -n 's/^[[:space:]]*project([^)]*VERSION[[:space:]]*\([0-9][0-9.]*\).*/\1/p' engine/CMakeLists.txt | head -1)
rm -rf "$PREFIX/out" "$PREFIX/terminal"
STRATA_BUILD_COMMIT="$REF" "$PYTHON" tools/packaging/package_terminal.py --out "$PREFIX/out" --cache "$PREFIX/cache"
mkdir -p "$PREFIX/terminal.tmp"
tar -xzf "$PREFIX"/out/strata-terminal-*-linux-x86_64.tar.gz -C "$PREFIX/terminal.tmp"
mv "$PREFIX"/terminal.tmp/strata-terminal-* "$PREFIX/terminal"; rmdir "$PREFIX/terminal.tmp"
"$PREFIX/terminal/bin/strata" --version
rm -rf "$PREFIX/out" "$PREFIX/out-engine" "$PREFIX/out-q4lite" "$PREFIX/cache" \
  "$PREFIX/build-engine" "$PREFIX/build-q4lite" "$PREFIX/build-q4lite-host" "$PREFIX/build-vision-q4lite" \
  "$SRC"/build-vision-* "$SRC/symbols"
echo "{\"engine\": \"strata\", \"repo\": \"$REPO\", \"ref\": \"$REF\", \"archs\": \"$ARCHS\", \"cuda\": \"$cudafull\", \"version\": \"$ver\", \"shapes\": [\"q4_lite\"]}" > "$PREFIX/CODERAI_BUILD.json"
echo "STRATA_BUILT $PREFIX"
