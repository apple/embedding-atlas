#!/bin/bash
#
# Run the wasm-bindgen CLI at the exact version locked in Cargo.lock.
#
# The CLI must match the `wasm-bindgen` crate version. If a matching
# `wasm-bindgen` is already on PATH it is used; otherwise the matching
# version is installed (once) into target/tools/ under the repo root.
#
# Usage: scripts/wasm-bindgen.sh <wasm-bindgen args...>

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

VERSION="$(awk '/^name = "wasm-bindgen"$/ { getline; gsub(/version = |"/, ""); print; exit }' "$ROOT/Cargo.lock")"
if [ -z "$VERSION" ]; then
  echo "Error: could not find the wasm-bindgen version in $ROOT/Cargo.lock" >&2
  exit 1
fi

# Use a matching global install if there is one.
if command -v wasm-bindgen &> /dev/null && [ "$(wasm-bindgen --version)" = "wasm-bindgen $VERSION" ]; then
  exec wasm-bindgen "$@"
fi

TOOL_ROOT="$ROOT/target/tools/wasm-bindgen-cli-$VERSION"
BIN="$TOOL_ROOT/bin/wasm-bindgen"

if [ ! -x "$BIN" ]; then
  echo "Installing wasm-bindgen-cli $VERSION into $TOOL_ROOT ..." >&2
  cargo install wasm-bindgen-cli --version "$VERSION" --locked --root "$TOOL_ROOT"
fi

exec "$BIN" "$@"
