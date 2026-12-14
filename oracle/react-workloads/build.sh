#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
unset CARGO_INCREMENTAL
export MIRES_ROOT="$(cd ../.. && pwd)"
export PATH="$MIRES_ROOT/target/release:$PATH"
node_modules/.bin/tsc
node prepare.mjs
node_modules/.bin/rescript build
for lane in mires no-memo; do
  src=rust
  if [[ "$lane" == no-memo ]]; then src=build/bare; fi
  cargo mires build --manifest-path "$src/Cargo.toml" --lib --profile release-speed \
    --no-source-map --out-dir "$PWD/build/$lane"
  cargo rustc --manifest-path "$src/Cargo.toml" --locked --release --lib \
    --target-dir "$PWD/build/expanded-target" -- -Zunpretty=expanded > "build/$lane.expanded.rs"
done
