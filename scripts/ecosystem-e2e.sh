#!/usr/bin/env bash
# End-to-end verification of Wave 7A — Ecosystem Crate Compatibility:
#   1. Zero-config CSPRNG: `getrandom` 0.3 & 0.4 + `rand` 0.9 & 0.10 + `uuid` (v4, v7) +
#      `mires::random::fill_bytes` (including >65,536-byte WebCrypto chunking) + CSPRNG-seeded `HashMap`
#   2. `getrandom` 0.2 + `rand` 0.8 + `ahash`:
#      - default weak `__getrandom_custom` fallback with `getrandom = { version = "0.2", features = ["custom"] }`
#      - user override via `getrandom::register_custom_getrandom!(deterministic_rng)` winning cleanly
#        with deterministic output and zero duplicate-symbol errors
#   3. Time & URL: `chrono` (`default-features = false, features = ["clock", "std"]`, including
#      `Utc::now()`, RFC3339 parse/format, `%r` nested-static `T_FMT_AMPM`, arithmetic),
#      `time` 0.3 (`OffsetDateTime::now_utc()`, RFC3339 formatting), and `url` 2.5 (parse, join, query pairs)
#   4. `serde_json` + `regex` in `release-size` under `--panic-fmt minimal`, verifying outputs and
#      reporting measured raw & gzipped bundle sizes
#   5. `#![deny(warnings)]` crate without `getrandom` verifying zero spurious `unexpected_cfgs` warnings
#   6. Negative test: default `chrono = "0.4"` (with `wasmbind`) MUST NOT ICE rustc and MUST emit the
#      actionable `wasm-bindgen` diagnostic mentioning `default-features = false`.

set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$script_dir/.." && pwd)
cargo_mires="$root/target/release/cargo-mires"

if [ ! -x "$cargo_mires" ]; then
	echo "ecosystem-e2e.sh: missing $cargo_mires (run 'bash scripts/build.sh --locked' from the repository root)" >&2
	exit 1
fi

# Uses cached crates in ~/.cargo/registry when available; set CARGO_NET_OFFLINE=true
# explicitly to enforce offline resolution.
if [ -n "${CARGO_NET_OFFLINE:-}" ]; then
	export CARGO_NET_OFFLINE
fi

tmp=$(mktemp -d)
cleanup() {
	rm -rf "$tmp"
}
trap cleanup EXIT

ws="$tmp/eco-ws"
mkdir -p \
	"$ws/csprng-zero/src" \
	"$ws/gr02-default/src" \
	"$ws/gr02-override/src" \
	"$ws/time-url/src" \
	"$ws/json-regex/src" \
	"$ws/deny-warn/src" \
	"$ws/chrono-wbg-fail/src"

cat >"$ws/Cargo.toml" <<'EOF'
[workspace]
resolver = "2"
members = [
    "csprng-zero",
    "gr02-default",
    "gr02-override",
    "time-url",
    "json-regex",
    "deny-warn",
    "chrono-wbg-fail",
]
EOF

# ---------------------------------------------------------------------------
# 1. Zero-config CSPRNG: getrandom 0.3/0.4 + rand 0.9/0.10 + uuid v4/v7 + mires::random
# ---------------------------------------------------------------------------
cat >"$ws/csprng-zero/Cargo.toml" <<EOF
[package]
name = "csprng-zero"
version = "0.1.0"
edition = "2021"
publish = false

[dependencies]
mires = { path = "$root/mires" }
getrandom03 = { package = "getrandom", version = "0.3" }
getrandom04 = { package = "getrandom", version = "0.4" }
rand09 = { package = "rand", version = "0.9" }
rand10 = { package = "rand", version = "0.10" }
uuid = { version = "1", features = ["v4", "v7", "rng-getrandom"] }
EOF

cat >"$ws/csprng-zero/src/lib.rs" <<'EOF'
#![forbid(unsafe_code)]

use std::collections::HashMap;

use mires::prelude::*;

#[js_export(rename_all = "camelCase")]
pub fn mires_random_32() -> Result<Vec<u8>, JsError> {
    let mut buf = vec![0u8; 32];
    mires::random::fill_bytes(&mut buf)?;
    Ok(buf)
}

#[js_export(rename_all = "camelCase")]
pub fn mires_random_large(len: u32) -> Result<(u32, u32, u32), JsError> {
    let mut buf = vec![0u8; len as usize];
    mires::random::fill_bytes(&mut buf)?;
    let split = 65_536usize.min(buf.len());
    let head_nz = buf[..split].iter().filter(|&&b| b != 0).count() as u32;
    let tail_nz = buf[split..].iter().filter(|&&b| b != 0).count() as u32;
    Ok((buf.len() as u32, head_nz, tail_nz))
}

#[js_export(rename_all = "camelCase")]
pub fn getrandom03_32() -> Result<Vec<u8>, JsError> {
    let mut buf = [0u8; 32];
    getrandom03::fill(&mut buf).map_err(|e| JsError::new(format!("gr03: {e}")))?;
    Ok(buf.to_vec())
}

#[js_export(rename_all = "camelCase")]
pub fn getrandom04_32() -> Result<Vec<u8>, JsError> {
    let mut buf = [0u8; 32];
    getrandom04::fill(&mut buf).map_err(|e| JsError::new(format!("gr04: {e}")))?;
    Ok(buf.to_vec())
}

#[js_export(rename_all = "camelCase")]
pub fn rand09_sample() -> String {
    use rand09::{Rng as _, SeedableRng as _};
    let mut rng = rand09::rngs::SmallRng::from_os_rng();
    format!("{:016x}", rng.random::<u64>())
}

#[js_export(rename_all = "camelCase")]
pub fn rand10_sample() -> String {
    format!("{:016x}", rand10::random::<u64>())
}

#[js_export(rename_all = "camelCase")]
pub fn uuids_v4_v7() -> (String, String) {
    (
        uuid::Uuid::new_v4().to_string(),
        uuid::Uuid::now_v7().to_string(),
    )
}

#[js_export(rename_all = "camelCase")]
pub fn std_hashmap_check() -> i32 {
    let mut map = HashMap::new();
    map.insert("alpha", 10);
    map.insert("beta", 32);
    map.get("alpha").copied().unwrap_or(0) + map.get("beta").copied().unwrap_or(0)
}
EOF

# ---------------------------------------------------------------------------
# 2a. getrandom 0.2 + rand 0.8 + ahash (default weak fallback)
# ---------------------------------------------------------------------------
cat >"$ws/gr02-default/Cargo.toml" <<EOF
[package]
name = "gr02-default"
version = "0.1.0"
edition = "2021"
publish = false

[dependencies]
mires = { path = "$root/mires" }
getrandom = { version = "0.2", features = ["custom"] }
rand = { version = "0.8", features = ["small_rng"] }
ahash = "=0.8.12"
EOF

cat >"$ws/gr02-default/src/lib.rs" <<'EOF'
#![forbid(unsafe_code)]

use ahash::AHashMap;
use mires::prelude::*;
use rand::rngs::{OsRng, SmallRng};
use rand::{Rng, SeedableRng};

#[js_export(rename_all = "camelCase")]
pub fn gr02_sample() -> Result<Vec<u8>, JsError> {
    let mut buf = [0u8; 32];
    getrandom::getrandom(&mut buf).map_err(|e| JsError::new(format!("gr02: {e}")))?;
    Ok(buf.to_vec())
}

#[js_export(rename_all = "camelCase")]
pub fn rand08_sample() -> String {
    let mut os_rng = OsRng;
    let mut small = SmallRng::from_entropy();
    format!("{:016x}:{:016x}", os_rng.gen::<u64>(), small.gen::<u64>())
}

#[js_export(rename_all = "camelCase")]
pub fn ahash_map_sum() -> i32 {
    let mut map: AHashMap<String, i32> = AHashMap::new();
    map.insert(String::from("k1"), 19);
    map.insert(String::from("k2"), 23);
    map.values().copied().sum()
}
EOF

# ---------------------------------------------------------------------------
# 2b. getrandom 0.2 + rand 0.8 with explicit user override (must win cleanly!)
# ---------------------------------------------------------------------------
cat >"$ws/gr02-override/Cargo.toml" <<EOF
[package]
name = "gr02-override"
version = "0.1.0"
edition = "2021"
publish = false

[dependencies]
mires = { path = "$root/mires" }
getrandom = { version = "0.2", features = ["custom"] }
rand = { version = "0.8", features = ["small_rng"] }
EOF

cat >"$ws/gr02-override/src/lib.rs" <<'EOF'
use mires::prelude::*;
use rand::rngs::OsRng;
use rand::Rng;

fn deterministic_rng(buf: &mut [u8]) -> Result<(), getrandom::Error> {
    for (i, byte) in buf.iter_mut().enumerate() {
        *byte = ((i as u8).wrapping_mul(7)).wrapping_add(0x2A);
    }
    Ok(())
}

getrandom::register_custom_getrandom!(deterministic_rng);

#[js_export(rename_all = "camelCase")]
pub fn custom_bytes() -> Result<Vec<u8>, JsError> {
    let mut buf = [0u8; 8];
    getrandom::getrandom(&mut buf).map_err(|e| JsError::new(format!("gr02: {e}")))?;
    Ok(buf.to_vec())
}

#[js_export(rename_all = "camelCase")]
pub fn rand08_u32() -> u32 {
    OsRng.gen::<u32>()
}
EOF

# ---------------------------------------------------------------------------
# 3. Time & URL: chrono (no wasmbind), time 0.3, url 2.5
# ---------------------------------------------------------------------------
cat >"$ws/time-url/Cargo.toml" <<EOF
[package]
name = "time-url"
version = "0.1.0"
edition = "2021"
publish = false

[dependencies]
mires = { path = "$root/mires" }
chrono = { version = "0.4", default-features = false, features = ["clock", "std"] }
time = { version = "0.3", features = ["formatting", "parsing"] }
url = "2.5"
EOF

cat >"$ws/time-url/src/lib.rs" <<'EOF'
#![forbid(unsafe_code)]

use chrono::{DateTime, TimeDelta, Utc};
use mires::prelude::*;
use time::format_description::well_known::Rfc3339;
use time::OffsetDateTime;
use url::Url;

#[js_export(rename_all = "camelCase")]
pub fn chrono_demo() -> Result<(f64, String, String), JsError> {
    let now_secs = Utc::now().timestamp() as f64;
    let parsed = DateTime::parse_from_rfc3339("2026-06-15T12:34:56Z")
        .map_err(|e| JsError::new(e.to_string()))?;
    let shifted = parsed.with_timezone(&Utc) + TimeDelta::hours(2) + TimeDelta::minutes(5);
    let rfc = shifted.to_rfc3339();
    // Exercises chrono's `%r` strftime formatter backed by nested static `T_FMT_AMPM`.
    let ampm = shifted.format("%r %Y-%m-%d").to_string();
    Ok((now_secs, rfc, ampm))
}

#[js_export(rename_all = "camelCase")]
pub fn time_demo() -> Result<(f64, String), JsError> {
    let now = OffsetDateTime::now_utc();
    let ts = now.unix_timestamp() as f64;
    let formatted = now
        .format(&Rfc3339)
        .map_err(|e| JsError::new(e.to_string()))?;
    Ok((ts, formatted))
}

#[js_export(rename_all = "camelCase")]
pub fn url_demo(base: &str, rel: &str) -> Result<(String, String, Vec<(String, String)>), JsError> {
    let parsed = Url::parse(base).map_err(|e| JsError::new(e.to_string()))?;
    let joined = parsed.join(rel).map_err(|e| JsError::new(e.to_string()))?;
    let host = joined.host_str().unwrap_or("").to_owned();
    let pairs: Vec<(String, String)> = joined
        .query_pairs()
        .map(|(k, v)| (k.into_owned(), v.into_owned()))
        .collect();
    Ok((joined.to_string(), host, pairs))
}
EOF

# ---------------------------------------------------------------------------
# 4. serde_json + regex in release-size with --panic-fmt minimal
# ---------------------------------------------------------------------------
cat >"$ws/json-regex/Cargo.toml" <<EOF
[package]
name = "json-regex"
version = "0.1.0"
edition = "2021"
publish = false

[dependencies]
mires = { path = "$root/mires" }
serde = { version = "1", features = ["derive"] }
serde_json = "1"
regex = "1"
EOF

cat >"$ws/json-regex/src/lib.rs" <<'EOF'
#![forbid(unsafe_code)]

use mires::prelude::*;
use regex::Regex;
use serde::{Deserialize, Serialize};

#[derive(Debug, Serialize, Deserialize)]
struct Payload {
    user: String,
    emails: Vec<String>,
    score: i32,
}

#[js_export(rename_all = "camelCase")]
pub fn normalize_and_extract(raw_json: &str) -> Result<String, JsError> {
    let mut payload: Payload =
        serde_json::from_str(raw_json).map_err(|e| JsError::new(e.to_string()))?;
    let email_re =
        Regex::new(r"^[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}$").map_err(|e| JsError::new(e.to_string()))?;
    payload.emails.retain(|e| email_re.is_match(e));
    payload.score *= 2;
    serde_json::to_string(&payload).map_err(|e| JsError::new(e.to_string()))
}
EOF

# ---------------------------------------------------------------------------
# 5. #![deny(warnings)] crate without getrandom (must have zero unexpected_cfgs)
# ---------------------------------------------------------------------------
cat >"$ws/deny-warn/Cargo.toml" <<EOF
[package]
name = "deny-warn"
version = "0.1.0"
edition = "2021"
publish = false

[dependencies]
mires = { path = "$root/mires" }
EOF

cat >"$ws/deny-warn/src/lib.rs" <<'EOF'
#![deny(warnings)]
#![forbid(unsafe_code)]

use mires::prelude::*;

#[js_export]
pub fn add_clean(a: i32, b: i32) -> i32 {
    a + b
}
EOF

# ---------------------------------------------------------------------------
# 6. Negative test: default chrono = "0.4" (wasmbind enabled) -> clean link error, NO ICE
# ---------------------------------------------------------------------------
cat >"$ws/chrono-wbg-fail/Cargo.toml" <<'EOF'
[package]
name = "chrono-wbg-fail"
version = "0.1.0"
edition = "2021"
publish = false

[dependencies]
chrono = "0.4"
EOF

cat >"$ws/chrono-wbg-fail/src/lib.rs" <<'EOF'
#[no_mangle]
pub extern "C" fn now_ts() -> i64 {
    chrono::Utc::now().timestamp()
}
EOF

echo "==> 1. Building csprng-zero (zero-config getrandom 0.3/0.4 + rand 0.9/0.10 + uuid v4/v7 + mires::random)"
csprng_json=$("$cargo_mires" build \
	--manifest-path "$ws/Cargo.toml" \
	-p csprng-zero \
	--release \
	--message-format json \
	--out-dir "$tmp/out-csprng" \
	--target-dir "$tmp/target")

echo "==> 2a. Building gr02-default (getrandom 0.2 + rand 0.8 + ahash)"
gr02_def_json=$("$cargo_mires" build \
	--manifest-path "$ws/Cargo.toml" \
	-p gr02-default \
	--release \
	--message-format json \
	--out-dir "$tmp/out-gr02-def" \
	--target-dir "$tmp/target")

echo "==> 2b. Building gr02-override (getrandom 0.2 user register_custom_getrandom! override)"
gr02_ovr_json=$("$cargo_mires" build \
	--manifest-path "$ws/Cargo.toml" \
	-p gr02-override \
	--release \
	--message-format json \
	--out-dir "$tmp/out-gr02-ovr" \
	--target-dir "$tmp/target")

echo "==> 3. Building time-url (chrono no-wasmbind + time 0.3 + url 2.5)"
time_url_json=$("$cargo_mires" build \
	--manifest-path "$ws/Cargo.toml" \
	-p time-url \
	--release \
	--message-format json \
	--out-dir "$tmp/out-time-url" \
	--target-dir "$tmp/target")

echo "==> 4. Building json-regex (serde_json + regex, profile=release-size, --panic-fmt minimal)"
json_regex_json=$("$cargo_mires" build \
	--manifest-path "$ws/Cargo.toml" \
	-p json-regex \
	--profile release-size \
	--panic-fmt minimal \
	--message-format json \
	--out-dir "$tmp/out-json-regex" \
	--target-dir "$tmp/target")

echo "==> 5. Building deny-warn (#![deny(warnings)], no getrandom dependency)"
deny_warn_json=$("$cargo_mires" build \
	--manifest-path "$ws/Cargo.toml" \
	-p deny-warn \
	--message-format json \
	--out-dir "$tmp/out-deny-warn" \
	--target-dir "$tmp/target")

echo "==> 6. Executing all compiled ecosystem bundles in Node.js"
mkdir -p "$tmp/reports"
printf '%s' "$csprng_json" >"$tmp/reports/csprng.json"
printf '%s' "$gr02_def_json" >"$tmp/reports/gr02_def.json"
printf '%s' "$gr02_ovr_json" >"$tmp/reports/gr02_ovr.json"
printf '%s' "$time_url_json" >"$tmp/reports/time_url.json"
printf '%s' "$json_regex_json" >"$tmp/reports/json_regex.json"
printf '%s' "$deny_warn_json" >"$tmp/reports/deny_warn.json"
node --input-type=module - \
	"$tmp/reports/csprng.json" \
	"$tmp/reports/gr02_def.json" \
	"$tmp/reports/gr02_ovr.json" \
	"$tmp/reports/time_url.json" \
	"$tmp/reports/json_regex.json" \
	"$tmp/reports/deny_warn.json" <<'EOF'
import assert from "node:assert/strict";
import fs from "node:fs";
import zlib from "node:zlib";

function measure(label, programPath) {
  const raw = fs.readFileSync(programPath);
  const gz = zlib.gzipSync(raw, { level: 9 });
  console.log(
    `  [size] ${label}: ${(raw.length / 1024).toFixed(2)} KB raw (${raw.length} B) / ${(gz.length / 1024).toFixed(2)} KB gzip (${gz.length} B)`
  );
}

const readReport = (idx) => JSON.parse(fs.readFileSync(process.argv[idx], "utf8"));
const csprngReport = readReport(2);
const gr02DefReport = readReport(3);
const gr02OvrReport = readReport(4);
const timeUrlReport = readReport(5);
const jsonRegexReport = readReport(6);
const denyWarnReport = readReport(7);

measure("csprng-zero (release-speed)", csprngReport.program);
measure("gr02-default (release-speed)", gr02DefReport.program);
measure("gr02-override (release-speed)", gr02OvrReport.program);
measure("time-url (release-speed)", timeUrlReport.program);
measure("serde_json + regex (release-size, --panic-fmt minimal)", jsonRegexReport.program);
measure("deny-warn (dev)", denyWarnReport.program);

// 1. Zero-config CSPRNG
const csprng = await import(csprngReport.program);
for (const [name, fn] of [
  ["miresRandom32", csprng.miresRandom32],
  ["getrandom0332", csprng.getrandom0332],
  ["getrandom0432", csprng.getrandom0432],
]) {
  const a = Array.from(fn());
  const b = Array.from(fn());
  assert.equal(a.length, 32, `${name}: expected 32 bytes`);
  assert.ok(a.some((v) => v !== 0), `${name}: expected non-zero random bytes`);
  assert.notDeepEqual(a, b, `${name}: two consecutive calls must differ`);
}

// >65,536-byte fill exercising WebCrypto chunking
const [largeLen, headNz, tailNz] = csprng.miresRandomLarge(140000);
assert.equal(largeLen, 140000);
assert.ok(headNz > 60000, `expected random bytes in first 64 KiB, got ${headNz}`);
assert.ok(tailNz > 70000, `expected random bytes past 64 KiB chunk boundary, got ${tailNz}`);

// rand 0.9 & 0.10
assert.notEqual(csprng.rand09Sample(), csprng.rand09Sample(), "rand 0.9 samples must differ");
assert.notEqual(csprng.rand10Sample(), csprng.rand10Sample(), "rand 0.10 samples must differ");

// uuid v4 & v7 format validation
const uuidV4Re = /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/;
const uuidV7Re = /^[0-9a-f]{8}-[0-9a-f]{4}-7[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/;
const [v4a, v7a] = csprng.uuidsV4V7();
const [v4b, v7b] = csprng.uuidsV4V7();
assert.match(v4a, uuidV4Re, `invalid UUID v4: ${v4a}`);
assert.match(v4b, uuidV4Re, `invalid UUID v4: ${v4b}`);
assert.match(v7a, uuidV7Re, `invalid UUID v7: ${v7a}`);
assert.match(v7b, uuidV7Re, `invalid UUID v7: ${v7b}`);
assert.notEqual(v4a, v4b, "two UUID v4 values must differ");
assert.notEqual(v7a, v7b, "two UUID v7 values must differ");

// CSPRNG-seeded std::collections::HashMap
assert.equal(csprng.stdHashmapCheck(), 42);

// 2a. getrandom 0.2 + rand 0.8 + ahash default weak fallback
const gr02Def = await import(gr02DefReport.program);
const d1 = Array.from(gr02Def.gr02Sample());
const d2 = Array.from(gr02Def.gr02Sample());
assert.equal(d1.length, 32);
assert.ok(d1.some((v) => v !== 0), "gr02 default fallback must produce non-zero bytes");
assert.notDeepEqual(d1, d2, "gr02 default fallback must vary between calls");
assert.notEqual(gr02Def.rand08Sample(), gr02Def.rand08Sample(), "rand 0.8 must vary");
assert.equal(gr02Def.ahashMapSum(), 42);

// 2b. getrandom 0.2 user override wins cleanly with deterministic output
const gr02Ovr = await import(gr02OvrReport.program);
const expectedDet = Array.from({ length: 8 }, (_, i) => ((i * 7) + 0x2a) & 0xff);
assert.deepEqual(Array.from(gr02Ovr.customBytes()), expectedDet);
assert.deepEqual(Array.from(gr02Ovr.customBytes()), expectedDet);
assert.equal(typeof gr02Ovr.rand08U32(), "number");

// 3. Time & URL
const timeUrl = await import(timeUrlReport.program);
const [chronoNow, chronoRfc, chronoAmpm] = timeUrl.chronoDemo();
assert.ok(chronoNow > 1577836800, `chrono Utc::now() too small: ${chronoNow}`);
assert.equal(chronoRfc, "2026-06-15T14:39:56+00:00");
assert.equal(chronoAmpm, "02:39:56 PM 2026-06-15");

const [timeNow, timeRfc] = timeUrl.timeDemo();
assert.ok(timeNow > 1577836800, `time OffsetDateTime::now_utc() too small: ${timeNow}`);
assert.match(timeRfc, /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?Z$/);

const [joinedUrl, host, pairs] = timeUrl.urlDemo(
  "https://example.com/docs/guide.html",
  "../api/v1?lang=rust&target=js"
);
assert.equal(joinedUrl, "https://example.com/api/v1?lang=rust&target=js");
assert.equal(host, "example.com");
assert.deepEqual(pairs, [
  ["lang", "rust"],
  ["target", "js"],
]);

// 4. serde_json + regex
const jsonRegex = await import(jsonRegexReport.program);
const normalized = JSON.parse(
  jsonRegex.normalizeAndExtract(
    JSON.stringify({
      user: "ada",
      emails: ["ada@example.com", "not-an-email", "dev+mires@rust-lang.org"],
      score: 21,
    })
  )
);
assert.deepEqual(normalized, {
  user: "ada",
  emails: ["ada@example.com", "dev+mires@rust-lang.org"],
  score: 42,
});

// 5. deny-warn
const denyWarn = await import(denyWarnReport.program);
assert.equal(denyWarn.addClean(20, 22), 42);

console.log("ECOSYSTEM_E2E_NODE_OK");
EOF

echo "==> 7. Negative test: default chrono = \"0.4\" (with wasmbind) must fail cleanly without ICE"
set +e
chrono_wbg_out=$("$cargo_mires" build \
	--manifest-path "$ws/Cargo.toml" \
	-p chrono-wbg-fail \
	--out-dir "$tmp/out-chrono-wbg" \
	--target-dir "$tmp/target" 2>&1)
chrono_wbg_status=$?
set -e

if [ "$chrono_wbg_status" -eq 0 ]; then
	echo "ecosystem-e2e.sh: expected default chrono (wasmbind) build to fail cleanly" >&2
	exit 1
fi
if printf '%s\n' "$chrono_wbg_out" | grep -qiE "internal compiler error|panicked at"; then
	echo "ecosystem-e2e.sh: default chrono build ICE'd rustc instead of failing cleanly:" >&2
	printf '%s\n' "$chrono_wbg_out" >&2
	exit 1
fi
if ! printf '%s\n' "$chrono_wbg_out" | grep -q "wasm-bindgen"; then
	echo "ecosystem-e2e.sh: expected wasm-bindgen diagnostic, got:" >&2
	printf '%s\n' "$chrono_wbg_out" >&2
	exit 1
fi
if ! printf '%s\n' "$chrono_wbg_out" | grep -q "default-features = false"; then
	echo "ecosystem-e2e.sh: expected actionable 'default-features = false' guidance, got:" >&2
	printf '%s\n' "$chrono_wbg_out" >&2
	exit 1
fi

echo "ecosystem-e2e.sh: PASS"
