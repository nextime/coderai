#!/bin/sh
# Install Magnitude's headless inference service (magnitude-inference) from a pinned release.
#
#   magnitude.sh PREFIX RELEASE_URL SHA256 VERSION [NATIVE_BUILD]
#
# A release, not a source build: it is the project's own distribution path, and the build
# would download the same NVRTC redistributable this archive already bundles. The checksum
# comes from the release's magnitude-release.json and is checked before anything is unpacked.
#
# The archive carries no installation.json: Magnitude's CLI writes it on install, binding the
# layout to the engine build ({"schemaVersion": 1, "nativeBuild": ...}, the build the binary
# reports itself). This writes the same declaration, and refuses a binary whose build differs
# from the one the release manifest names (NATIVE_BUILD).
set -eu
PREFIX=$1; URL=$2; SHA=$3; VER=$4; WANT_BUILD=${5:-}
mkdir -p "$PREFIX"
tmp="$PREFIX/.download.tar.gz"
curl -fsSL --retry 3 -o "$tmp" "$URL"
echo "$SHA  $tmp" | sha256sum -c -
rm -rf "$PREFIX/release.tmp"; mkdir -p "$PREFIX/release.tmp"
tar -xzf "$tmp" -C "$PREFIX/release.tmp"
rm -f "$tmp"
rm -rf "$PREFIX/release"; mv "$PREFIX/release.tmp" "$PREFIX/release"
bin="$PREFIX/release/bin/magnitude-inference"
[ -x "$bin" ] || { echo "release has no bin/magnitude-inference"; exit 1; }
native=$(LD_LIBRARY_PATH= "$bin" version --json | sed -n 's/.*"native_build":"\([^"]*\)".*/\1/p')
[ -n "$native" ] || { echo "magnitude-inference reported no native_build"; exit 1; }
if [ -n "$WANT_BUILD" ] && [ "$native" != "$WANT_BUILD" ]; then
  echo "magnitude-inference is build $native, the release manifest names $WANT_BUILD"; exit 1
fi
inst="$PREFIX/release/installation.json"
printf '{"schemaVersion":1,"nativeBuild":"%s"}\n' "$native" > "$inst"
echo "{\"engine\": \"magnitude\", \"version\": \"$VER\", \"sha256\": \"$SHA\", \"native_build\": \"$native\", \"bin\": \"$bin\", \"installation\": \"$inst\"}" > "$PREFIX/CODERAI_BUILD.json"
echo "MAGNITUDE_INSTALLED $PREFIX"
