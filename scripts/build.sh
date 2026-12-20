#!/usr/bin/env bash
#
# Build the compiler and CLI together. Callers read the backend path from
# the first stdout line and the linker path from the second.

set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$script_dir/.." && pwd)

case "$(uname -s)" in
Darwin) dylib="$root/target/release/librustc_codegen_mires.dylib" ;;
*) dylib="$root/target/release/librustc_codegen_mires.so" ;;
esac

linker="$root/target/release/mires-link"
cli="$root/target/release/cargo-mires"

cd "$root"
cargo build --release -p rustc_codegen_mires -p mires-link -p cargo-mires "$@"

if [ ! -f "$dylib" ]; then
	echo "build.sh: cargo succeeded but $dylib is missing" >&2
	echo "build.sh: check that backend/Cargo.toml sets crate-type = [\"dylib\"]" >&2
	exit 1
fi

if [ ! -f "$linker" ]; then
	echo "build.sh: cargo succeeded but $linker is missing" >&2
	echo "build.sh: check that mires-link/Cargo.toml declares [[bin]] mires-link" >&2
	exit 1
fi

if [ ! -f "$cli" ]; then
	echo "build.sh: cargo succeeded but $cli is missing" >&2
	echo "build.sh: check that cargo-mires/Cargo.toml declares [[bin]] cargo-mires" >&2
	exit 1
fi

echo "$dylib"
echo "$linker"
