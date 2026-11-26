#!/bin/sh
# Build Strata (github.com/Niko1221/Strata) for coderai: engine + its Terminal front end.
#
#   strata.sh PREFIX GIT_REF CUDA_ARCHS [REPO_URL]
#
# The SAME script runs on a host (codai/api/engines/strata.py, on first use) and in the
# coderai-strata pod image, so a model behaves the same on either. It follows Strata's own
# tools/docker/Dockerfile.src, minus the families coderai does not serve (Hy4, Inkling) and
# the vision reader: the engine is compiled for the listed archs as a fat binary (plus PTX for
# the last), packaged as an engine component, and the Terminal archive is built from the same
# checkout. Result:
#   PREFIX/terminal/bin/strata     the launcher coderai runs
#   PREFIX/components/engine/...   the engine component it starts
#   PREFIX/venv                    build-time tools only (cmake, ninja); the Terminal bundles its own CPython
#   PREFIX/CODERAI_BUILD.json      what was built, from which commit, for which archs
set -eu
PREFIX=$1; REF=$2; ARCHS=$3; REPO=${4:-https://github.com/Niko1221/Strata}
SRC="$PREFIX/src"
mkdir -p "$PREFIX"
if [ ! -d "$SRC/.git" ]; then git init -q "$SRC"; git -C "$SRC" remote add origin "$REPO"; fi
git -C "$SRC" fetch -q --depth 1 origin "$REF"
git -C "$SRC" checkout -q --force FETCH_HEAD
cd "$SRC"
python3 -m venv "$PREFIX/venv"
"$PREFIX/venv/bin/pip" install -q --no-cache-dir -r terminal/requirements.txt -r terminal/requirements-build.txt
CMAKE="$PREFIX/venv/bin/cmake"
real=""; for a in $(echo "$ARCHS" | tr ';,' '  '); do real="$real;${a}-real"; done; real=${real#;}
last=$(echo "$ARCHS" | tr ';,' '  ' | awk '{print $NF}')
PATH="$PREFIX/venv/bin:$PATH" "$CMAKE" -G Ninja -S engine -B build -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF -DSTRATA_BUILD_HY4=OFF -DSTRATA_BUILD_INKLING=OFF \
  -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_PORTABLE=ON -DSTRATA_Q6K_EXPERTS=ON \
  "-DCMAKE_CUDA_ARCHITECTURES=${real};${last}-virtual"
. tools/packaging/engine_targets.sh
targets=$(engine_targets "$CMAKE" build)
PATH="$PREFIX/venv/bin:$PATH" "$CMAKE" --build build --target $targets -j "$(nproc)"
rm -rf "$PREFIX/stage" "$PREFIX/components/engine"; mkdir -p "$PREFIX/stage" "$PREFIX/components/engine"
cp build/strata "$PREFIX/stage/"
[ -f build/libstrata_kq.so ] && cp build/libstrata_kq.so "$PREFIX/stage/" || true
ver=$(sed -n 's/^[[:space:]]*project([^)]*VERSION[[:space:]]*\([0-9][0-9.]*\).*/\1/p' engine/CMakeLists.txt | head -1)
cudafull=$(nvcc --version | sed -n 's/.*release \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -1); cudamajor=${cudafull%%.*}
if [ "$cudamajor" = 13 ]; then mindriver=580.65; else mindriver=575.51; fi
echo "{\"version\": \"$ver\", \"source\": \"coderai build\", \"archs\": \"$ARCHS\", \"cuda\": \"$cudafull\", \"portable\": true}" > "$PREFIX/stage/BUILD.json"
cudalib=$(dirname "$(dirname "$(command -v nvcc)")")/lib64
"$PREFIX/venv/bin/python" tools/packaging/collect_libs.py --binary build/strata --search "$cudalib" --out "$PREFIX/stage" --also 'libcublasLt.so*'
arch_args=""; for a in $(echo "$ARCHS" | tr ';,' '  '); do arch_args="$arch_args --arch sm_$a"; done
"$PREFIX/venv/bin/python" tools/packaging/package_engine.py --src "$PREFIX/stage" --backend cuda --version "$ver" \
  --out "$PREFIX/components/engine" $arch_args --arch "compute_$last" --min-driver nvidia=$mindriver \
  --variant "cuda$cudamajor" --platform linux-x86_64 --build-id "coderai-${REF}-cuda${cudafull}" \
  --include SYSTEM-LIBS.txt --include 'libstrata_kq*'
for d in "$PREFIX"/components/engine/*/; do "$PREFIX/venv/bin/python" tools/packaging/package_engine.py --verify "$d"; done
rm -rf "$PREFIX/out" "$PREFIX/terminal"
STRATA_BUILD_COMMIT="$REF" python3 tools/packaging/package_terminal.py --out "$PREFIX/out" --cache "$PREFIX/cache"
mkdir -p "$PREFIX/terminal.tmp"
tar -xzf "$PREFIX"/out/strata-terminal-*-linux-x86_64.tar.gz -C "$PREFIX/terminal.tmp"
mv "$PREFIX"/terminal.tmp/strata-terminal-* "$PREFIX/terminal"; rmdir "$PREFIX/terminal.tmp"
"$PREFIX/terminal/bin/strata" --version
rm -rf "$PREFIX/stage" "$PREFIX/out" "$SRC/build"
echo "{\"engine\": \"strata\", \"repo\": \"$REPO\", \"ref\": \"$REF\", \"archs\": \"$ARCHS\", \"cuda\": \"$cudafull\", \"version\": \"$ver\"}" > "$PREFIX/CODERAI_BUILD.json"
echo "STRATA_BUILT $PREFIX"
