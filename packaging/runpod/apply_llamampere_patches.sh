#!/usr/bin/env bash
# Apply coderai's carried llamAmpere patches (packaging/runpod/llamampere-patches/series) to a
# llamAmpere source tree: the fork's `src/` (the llama.cpp CMake root), git checkout or not.
#
#   packaging/runpod/apply_llamampere_patches.sh <tree>
#
# Every patch is checked with `git apply --check` against the tree as left by the patches before it;
# nothing is applied unless the whole series checks clean, and any failure exits non-zero. A tree
# that already has the series (it reverse-applies, last patch first) is left alone and reported; a tree
# that has a leading part of it (patched before later patches were added) gets only the rest.
set -euo pipefail

TREE="${1:?usage: $0 <llamAmpere src tree>}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PATCH_DIR="$HERE/llamampere-patches"
SERIES="$PATCH_DIR/series"

[[ -f "$TREE/CMakeLists.txt" && -d "$TREE/src" ]] || { echo "not a llamAmpere src tree: $TREE" >&2; exit 2; }
[[ -f "$SERIES" ]] || { echo "no series file: $SERIES" >&2; exit 2; }

mapfile -t PATCHES < <(sed -e 's/#.*//' -e 's/[[:space:]]*$//' "$SERIES" | grep -v '^$' || true)
[[ ${#PATCHES[@]} -gt 0 ]] || { echo "empty series: $SERIES" >&2; exit 2; }
for p in "${PATCHES[@]}"; do
    [[ -f "$PATCH_DIR/$p" ]] || { echo "series names a missing patch: $p" >&2; exit 2; }
done

# git apply resolves patch paths against the top of the enclosing work tree, and silently skips paths outside
# the cwd. A staged tree inside another repository (packaging/runpod/llamampere-src in coderai) must therefore
# never see that repository: stop the discovery at the tree's parent, so the tree is either its own repo root
# (a llamAmpere checkout) or no repo at all (cwd = root).
TREE="$(cd "$TREE" && pwd -P)"
export GIT_CEILING_DIRECTORIES="$(dirname "$TREE")"
cd "$TREE"

# check the whole series on a scratch copy of the touched files, in order, before touching the tree
SCRATCH="$(mktemp -d)"
trap 'rm -rf "$SCRATCH"' EXIT
mapfile -t FILES < <(for p in "${PATCHES[@]}"; do git apply --numstat "$PATCH_DIR/$p" | awk '{print $3}'; done | sort -u)
for f in "${FILES[@]}"; do
    if [[ -e "$f" ]]; then
        mkdir -p "$SCRATCH/$(dirname "$f")"
        cp -p "$f" "$SCRATCH/$f"
    fi
done
# already applied? Find the longest leading part of the series that reverse-applies, last patch of it first,
# on a copy of the touched files: all of it means nothing to do, a part of it (a tree patched by an older
# coderai, before patches were added to the series) means only the rest is applied.
have_prefix() {   # have_prefix K: patches 1..K reverse-apply on a scratch copy
    local k=$1 i f
    rm -rf "$SCRATCH/rev"; mkdir -p "$SCRATCH/rev"
    for f in "${FILES[@]}"; do
        if [[ -e "$f" ]]; then
            mkdir -p "$SCRATCH/rev/$(dirname "$f")"
            cp -p "$f" "$SCRATCH/rev/$f"
        fi
    done
    for (( i=k-1; i>=0; i-- )); do
        (cd "$SCRATCH/rev" && git apply --reverse --check "$PATCH_DIR/${PATCHES[$i]}" >/dev/null 2>&1 \
            && git apply --reverse "$PATCH_DIR/${PATCHES[$i]}" >/dev/null 2>&1) || return 1
    done
}
done_n=0
for (( k=${#PATCHES[@]}; k>0; k-- )); do
    if have_prefix "$k"; then done_n=$k; break; fi
done
rm -rf "$SCRATCH/rev"
if [[ $done_n == ${#PATCHES[@]} ]]; then
    echo "llamAmpere patches already applied to $TREE (${#PATCHES[@]} patches)"
    exit 0
fi
if [[ $done_n -gt 0 ]]; then
    echo "llamAmpere patches 1-$done_n already in $TREE; applying the remaining $(( ${#PATCHES[@]} - done_n ))"
fi
PATCHES=("${PATCHES[@]:$done_n}")

for p in "${PATCHES[@]}"; do
    if ! (cd "$SCRATCH" && git apply --check "$PATCH_DIR/$p" && git apply "$PATCH_DIR/$p"); then
        echo "patch does not apply: $p (tree $TREE)" >&2
        exit 1
    fi
done

for p in "${PATCHES[@]}"; do
    git apply --check "$PATCH_DIR/$p" || { echo "patch does not apply: $p (tree $TREE)" >&2; exit 1; }
    git apply "$PATCH_DIR/$p" || { echo "patch failed to apply: $p (tree $TREE); the tree is partly patched" >&2; exit 1; }
    echo "applied $p"
done
echo "llamAmpere patches applied to $TREE (${#PATCHES[@]} patches, $(( done_n + ${#PATCHES[@]} )) in the series)"
