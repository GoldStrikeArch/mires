#![forbid(unsafe_code)]
#![deny(warnings)]

//! Comprehensive Mires JS ↔ Rust FFI differential fixture crate.
//!
//! Covers structs/enums/renaming, ES6 classes + Drop/`Symbol.dispose`, opaque handles,
//! `JsFn` callbacks + cross-boundary unwinding, numeric/string/collection marshaling,
//! and `async`/`Promise` interop with concurrent tasks and drop guards across `.await`.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use mires::prelude::*;
use mires::{HostHandle, JsUint8Array};

// ============================================================================
// Shared Drop Log & Module State Health Probe
// ============================================================================

thread_local! {
    static DROP_LOG: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
    static MODULE_STATE: Cell<i32> = const { Cell::new(0) };
    static TOKEN_VAULT: RefCell<Vec<TokenHandle>> = const { RefCell::new(Vec::new()) };
    static ASYNC_SEQ: Cell<u32> = const { Cell::new(0) };
}

fn push_drop(tag: &str) {
    DROP_LOG.with(|log| log.borrow_mut().push(tag.to_owned()));
}

struct DropGuard {
    tag: String,
}

impl DropGuard {
    fn new(tag: impl Into<String>) -> Self {
        Self { tag: tag.into() }
    }
}

impl Drop for DropGuard {
    fn drop(&mut self) {
        push_drop(&self.tag);
    }
}

/// Clears the global Rust Drop observation log.
#[js_export(rename_all = "camelCase")]
pub fn clear_drop_log() {
    DROP_LOG.with(|log| log.borrow_mut().clear());
}

/// Drains and returns all recorded Rust Drop events in exact execution order.
#[js_export(rename_all = "camelCase")]
pub fn take_drop_log() -> Vec<String> {
    DROP_LOG.with(|log| std::mem::take(&mut *log.borrow_mut()))
}

/// Resets the module-level state counter used to verify post-unwind health.
#[js_export(rename_all = "camelCase")]
pub fn reset_module_state() {
    MODULE_STATE.with(|c| c.set(0));
    ASYNC_SEQ.with(|c| c.set(0));
}

/// Increments module-level state and returns the updated counter.
#[js_export(rename_all = "camelCase")]
pub fn bump_module_state(delta: i32) -> i32 {
    MODULE_STATE.with(|c| {
        let next = c.get().wrapping_add(delta);
        c.set(next);
        next
    })
}

// ============================================================================
// 1. Structs, Enums, Renaming, Option, Result, Raw Exports
// ============================================================================

/// Fieldless enum represented as a TypeScript string literal union.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Priority {
    Low,
    Medium,
    High,
    Critical,
}

/// Integer-repr fieldless enum represented as its numeric discriminant.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HttpBucket {
    Ok = 2,
    Redirect = 3,
    ClientErr = 4,
    ServerErr = 5,
}

/// Nested camelCase struct with explicit field rename and optional field.
#[js_export(rename_all = "camelCase")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Address {
    pub street_name: String,
    pub postal_code: Option<String>,
    #[js_export(rename = "country")]
    pub country_iso: String,
}

/// Rich struct combining camelCase, JS reserved-word rename (`type`), nested structs,
/// fieldless enum, Option, Vec, and nested Result.
#[js_export(rename_all = "camelCase")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UserRecord {
    pub user_id: u32,
    pub display_name: String,
    #[js_export(rename = "type")]
    pub account_kind: String,
    pub priority: Priority,
    pub home_address: Address,
    pub backup_address: Option<Address>,
    pub tags: Vec<String>,
    pub score_result: Result<i32, String>,
}

/// Discriminated union enum with unit, tuple, renamed struct, and nested-struct variants.
#[js_export(rename_all = "camelCase")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WorkflowAction {
    Idle,
    TagCode(u32),
    RenameField {
        old_name: String,
        new_name: String,
        #[js_export(rename = "key")]
        field_key: String,
        note: Option<String>,
    },
    Nested(UserRecord),
}

/// Structured error payload returned inside `Result<T, ValidationError>`.
#[js_export(rename_all = "camelCase")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidationError {
    pub error_code: u32,
    pub detail_msg: String,
}

/// Transforms a `UserRecord` deterministically across JS ↔ Rust boundary.
#[js_export(rename_all = "camelCase")]
pub fn roundtrip_user(mut user: UserRecord) -> UserRecord {
    user.user_id = user.user_id.wrapping_add(1);
    user.display_name.push('!');
    user.priority = match user.priority {
        Priority::Low => Priority::Medium,
        Priority::Medium => Priority::High,
        Priority::High => Priority::Critical,
        Priority::Critical => Priority::Low,
    };
    user.home_address.country_iso = user.home_address.country_iso.to_uppercase();
    if let Some(ref mut backup) = user.backup_address {
        backup.street_name = format!("alt:{}", backup.street_name);
    }
    user.tags.push("verified".to_owned());
    user.score_result = match user.score_result {
        Ok(n) => Ok(n + 10),
        Err(e) => Err(format!("err:{e}")),
    };
    user
}

/// Processes a `WorkflowAction` and rotates an integer-repr `HttpBucket`.
#[js_export(rename_all = "camelCase")]
pub fn process_action(action: WorkflowAction, bucket: HttpBucket) -> (WorkflowAction, HttpBucket) {
    let next_action = match action {
        WorkflowAction::Idle => WorkflowAction::TagCode(1),
        WorkflowAction::TagCode(code) => WorkflowAction::TagCode(code.wrapping_mul(3)),
        WorkflowAction::RenameField {
            old_name,
            new_name,
            field_key,
            note,
        } => WorkflowAction::RenameField {
            old_name: format!("{old_name}->"),
            new_name: new_name.to_uppercase(),
            field_key,
            note: Some(note.unwrap_or_else(|| "default-note".to_owned())),
        },
        WorkflowAction::Nested(user) => WorkflowAction::Nested(roundtrip_user(user)),
    };
    let next_bucket = match bucket {
        HttpBucket::Ok => HttpBucket::Redirect,
        HttpBucket::Redirect => HttpBucket::ClientErr,
        HttpBucket::ClientErr => HttpBucket::ServerErr,
        HttpBucket::ServerErr => HttpBucket::Ok,
    };
    (next_action, next_bucket)
}

/// Checked integer division returning `Result<i32, String>`.
#[js_export(rename_all = "camelCase")]
pub fn checked_divide(a: i32, b: i32) -> Result<i32, String> {
    if b == 0 {
        return Err("division by zero".to_owned());
    }
    a.checked_div(b)
        .ok_or_else(|| "integer overflow".to_owned())
}

/// Validates a non-empty label returning `Result<String, JsError>`.
#[js_export(rename_all = "camelCase")]
pub fn checked_js_error(label: &str) -> Result<String, JsError> {
    let trimmed = label.trim();
    if trimmed.is_empty() {
        return Err(JsError::new("label must not be blank"));
    }
    Ok(format!("ok:{trimmed}"))
}

/// Returns a structured `ValidationError` on failure (exposed as JS `Error` with `cause`).
#[js_export(rename_all = "camelCase")]
pub fn checked_structured_error(code: u32, msg: &str) -> Result<u32, ValidationError> {
    if code >= 400 {
        return Err(ValidationError {
            error_code: code,
            detail_msg: format!("rejected:{msg}"),
        });
    }
    Ok(code * 2)
}

/// Exercises trailing optional parameters (`optNum?: number, optFlag?: boolean`).
#[js_export(rename_all = "camelCase")]
pub fn optional_tail_echo(required: &str, opt_num: Option<i32>, opt_flag: Option<bool>) -> String {
    format!(
        "{required}:{}:{}",
        opt_num.map_or_else(|| "none".to_owned(), |n| n.to_string()),
        opt_flag.map_or("none", |b| if b { "true" } else { "false" })
    )
}

/// Raw unmarshaled numeric export (`#[js_export(raw)]`).
#[js_export(raw, name = "rawAddU32")]
pub fn raw_add_u32(a: u32, b: u32) -> u32 {
    a.wrapping_add(b)
}

// ============================================================================
// 2. ES6 Classes (`#[js_export]` on `impl`), Drop, Symbol.dispose, skip, async
// ============================================================================

/// Stateful ledger exported as a camelCase ES6 class with observable `Drop`.
#[js_export]
pub struct Ledger {
    tag: String,
    total: i32,
    entries: Vec<String>,
}

impl Drop for Ledger {
    fn drop(&mut self) {
        push_drop(&format!("Ledger:{}", self.tag));
    }
}

#[js_export(rename_all = "camelCase")]
impl Ledger {
    /// Constructs a new `Ledger` with a tag and initial total.
    pub fn new(tag: String, initial_total: i32) -> Self {
        Self {
            tag,
            total: initial_total,
            entries: Vec::new(),
        }
    }

    /// Static factory constructing a zeroed `Ledger`.
    pub fn from_seed(tag: &str) -> Self {
        Self {
            tag: tag.to_owned(),
            total: 0,
            entries: vec!["seed".to_owned()],
        }
    }

    /// Static utility combining two totals.
    pub fn combine_totals(a: i32, b: i32) -> i32 {
        a.wrapping_add(b)
    }

    /// Borrows `&self` to produce a summary string.
    pub fn current_summary(&self) -> String {
        format!("{}:{}[{}]", self.tag, self.total, self.entries.join(","))
    }

    /// Mutably borrows `&mut self` to record an entry and return the updated total.
    pub fn record_entry(&mut self, label: &str, delta: i32) -> i32 {
        self.total = self.total.wrapping_add(delta);
        self.entries.push(format!("{label}={delta}"));
        self.total
    }

    /// Mutably borrows `&mut self` with a `HashMap<String, i32>` parameter.
    pub fn apply_weights(&mut self, weights: HashMap<String, i32>) -> i32 {
        let mut keys: Vec<String> = weights.keys().cloned().collect();
        keys.sort();
        for key in keys {
            let delta = weights[&key];
            self.total = self.total.wrapping_add(delta);
            self.entries.push(format!("w:{key}={delta}"));
        }
        self.total
    }

    /// Method with explicit `#[js_export(name = "customLabel")]` override.
    #[js_export(name = "customLabel")]
    pub fn renamed_label(&self) -> String {
        format!("custom({})", self.tag)
    }

    /// Rust-only method omitted from JavaScript and `.d.mts` via `#[js_export(skip)]`.
    #[js_export(skip)]
    pub fn internal_secret(&self) -> i32 {
        self.total.wrapping_mul(997)
    }

    /// Consumes `self`, returning the final report and running `Drop`.
    pub fn into_final_report(self) -> String {
        format!("final:{}:{}[{}]", self.tag, self.total, self.entries.len())
    }

    /// Static async method resolving a banner string.
    pub async fn fetch_banner(prefix: &str) -> String {
        #[cfg(mires)]
        {
            let _ = Promise::resolve(JsValue::erase(1_i32)).await;
        }
        format!("banner:{prefix}")
    }

    /// Consuming async method that runs `Drop` upon completion.
    pub async fn finish_async(self, suffix: &str) -> String {
        #[cfg(mires)]
        {
            let _ = Promise::resolve(JsValue::erase(2_i32)).await;
        }
        format!("async-final:{}:{}:{suffix}", self.tag, self.total)
    }
}

// ============================================================================
// 3. Opaque Types (`#[js_opaque]`) & `HostHandle`
// ============================================================================

/// Branded opaque handle #1 (unique symbol in `.d.mts`).
#[js_opaque]
#[derive(Clone, Copy)]
pub struct TokenHandle(pub HostHandle);

/// Branded opaque handle #2 (distinct unique symbol in `.d.mts`).
#[js_opaque]
#[derive(Clone, Copy)]
pub struct SessionHandle(pub HostHandle);

/// Explicitly typed opaque handle (`ts = "Record<string, unknown>"`).
#[js_opaque(ts = "Record<string, unknown>")]
#[derive(Clone, Copy)]
pub struct ElementHandle(pub HostHandle);

/// Struct storing multiple opaque handles including `Option` and `Vec`.
#[js_export(rename_all = "camelCase")]
pub struct HandleEnvelope {
    pub primary_token: TokenHandle,
    pub secondary_session: Option<SessionHandle>,
    pub element_ref: ElementHandle,
    pub extra_tokens: Vec<TokenHandle>,
}

/// Round-trips opaque handles through Rust while reversing `extra_tokens`, preserving `===`.
#[js_export(rename_all = "camelCase")]
pub fn roundtrip_envelope(mut env: HandleEnvelope) -> HandleEnvelope {
    env.extra_tokens.reverse();
    env
}

/// Stores an opaque `TokenHandle` in a Rust static vault and returns its slot index.
#[js_export(rename_all = "camelCase")]
pub fn vault_store_token(token: TokenHandle) -> usize {
    TOKEN_VAULT.with(|vault| {
        let mut v = vault.borrow_mut();
        let idx = v.len();
        v.push(token);
        idx
    })
}

/// Retrieves a previously stored `TokenHandle` from the Rust vault by index.
#[js_export(rename_all = "camelCase")]
pub fn vault_get_token(index: usize) -> Option<TokenHandle> {
    TOKEN_VAULT.with(|vault| vault.borrow().get(index).copied())
}

/// Clears the Rust opaque-handle vault.
#[js_export(rename_all = "camelCase")]
pub fn vault_clear() {
    TOKEN_VAULT.with(|vault| vault.borrow_mut().clear());
}

/// Identity pass-through for raw `HostHandle`.
#[js_export(rename_all = "camelCase")]
pub fn echo_host_handle(handle: HostHandle) -> HostHandle {
    handle
}

/// Identity pass-through for `JsValue`.
#[js_export(rename_all = "camelCase")]
pub fn echo_js_value(value: JsValue) -> JsValue {
    value
}

// ============================================================================
// 4. Typed Callbacks (`JsFn`) & Cross-Boundary Exception Unwinding
// ============================================================================

/// Summary returned after invoking multiple JS callbacks from Rust.
#[js_export(rename_all = "camelCase")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CallbackSummary {
    pub calls: u32,
    pub total: i32,
    pub last_tag: String,
}

/// Invokes zero-arg, 1-arg, optional 2-arg, and vector of `JsFn` callbacks from Rust.
#[js_export(rename_all = "camelCase")]
pub fn invoke_callbacks(
    seed: i32,
    zero_arg: JsFn<(), i32>,
    transform: JsFn<(i32,), i32>,
    optional_hook: Option<JsFn<(i32, JsString), i32>>,
    pipeline: Vec<JsFn<(i32,), i32>>,
) -> Result<CallbackSummary, String> {
    let mut calls = 0u32;
    let mut acc = seed.wrapping_add(zero_arg.call0());
    calls += 1;

    acc = transform.call1(acc);
    calls += 1;

    let mut last_tag = format!("after-transform:{acc}");
    if let Some(hook) = optional_hook {
        acc = hook.call2(acc, JsString::new(&last_tag));
        calls += 1;
        last_tag = format!("after-hook:{acc}");
    }

    for step in &pipeline {
        acc = step.call1(acc);
        calls += 1;
    }

    if acc < -100_000 {
        return Err(format!("accumulator underflow: {acc}"));
    }

    Ok(CallbackSummary {
        calls,
        total: acc,
        last_tag,
    })
}

/// Constructs a Rust closure exported to JS as a typed `JsFn<(i32,), i32>`.
#[js_export(rename_all = "camelCase")]
pub fn make_multiplier_fn(factor: i32) -> JsFn<(i32,), i32> {
    JsFn::new(move |x: i32| x.wrapping_mul(factor))
}

/// Passes an opaque handle into a JS callback and returns the callback's opaque handle.
#[js_export(rename_all = "camelCase")]
pub fn transform_opaque_via_callback(
    token: TokenHandle,
    cb: JsFn<(TokenHandle,), TokenHandle>,
) -> TokenHandle {
    cb.call1(token)
}

#[inline(never)]
fn unwind_frame_3(cb: JsFn<(i32,), i32>) -> i32 {
    let _g3 = DropGuard::new("frame-3");
    cb.call1(3)
}

#[inline(never)]
fn unwind_frame_2(cb: JsFn<(i32,), i32>) -> i32 {
    let _g2 = DropGuard::new("frame-2");
    unwind_frame_3(cb).wrapping_add(20)
}

/// Calls a JS callback across 3 nested Rust frames holding `DropGuard`s.
/// When `cb` throws, Rust unwinds all 3 guards in strict LIFO order (`frame-3`, `frame-2`, `frame-1`)
/// and propagates the JS exception cleanly back to JS.
#[js_export(rename_all = "camelCase")]
pub fn run_guarded_callback(cb: JsFn<(i32,), i32>) -> i32 {
    let _g1 = DropGuard::new("frame-1");
    unwind_frame_2(cb).wrapping_add(100)
}

/// Invokes a JS callback using `JsFn::try_call1`, catching synchronous JS throws in Rust.
#[js_export(rename_all = "camelCase")]
pub fn run_try_callback(cb: JsFn<(i32,), i32>, input: i32) -> Result<i32, String> {
    let _g = DropGuard::new("try-guard");
    match cb.try_call1(input) {
        Ok(val) => Ok(val.wrapping_add(1)),
        Err(thrown) => {
            let kind = if thrown.is_error() {
                "error"
            } else if thrown.is_string() {
                "string"
            } else if thrown.is_object() {
                "object"
            } else {
                "other"
            };
            Err(format!("caught-js-throw:{kind}"))
        }
    }
}

#[inline(never)]
fn panic_frame_3(msg: &str) -> i32 {
    let _g3 = DropGuard::new("panic-3");
    panic!("ffi-panic:{msg}");
}

#[inline(never)]
fn panic_frame_2(msg: &str) -> i32 {
    let _g2 = DropGuard::new("panic-2");
    panic_frame_3(msg).wrapping_add(1)
}

/// Deliberately panics across 3 nested Rust frames holding `DropGuard`s to verify
/// cross-boundary panic propagation, LIFO Drop cleanup, and post-panic usability.
#[js_export(rename_all = "camelCase")]
pub fn trigger_guarded_panic(msg: &str) -> i32 {
    let _g1 = DropGuard::new("panic-1");
    panic_frame_2(msg).wrapping_add(1)
}

// ============================================================================
// 5. Numeric, String, Collection & Edge-Case Marshal Parity
// ============================================================================

/// Struct bundling all JS-`number` Rust integer types and `char`.
#[js_export(rename_all = "camelCase")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SmallInts {
    pub v_i8: i8,
    pub v_u8: u8,
    pub v_i16: i16,
    pub v_u16: u16,
    pub v_i32: i32,
    pub v_u32: u32,
    pub ch: char,
}

/// Verifies exact round-trip and canonical Rust formatting of all <=32-bit ints & `char`.
#[js_export(rename_all = "camelCase")]
pub fn small_ints_parity(v: SmallInts) -> (SmallInts, String) {
    let digest = format!(
        "i8={}|u8={}|i16={}|u16={}|i32={}|u32={}|ch=U+{:04X}",
        v.v_i8, v.v_u8, v.v_i16, v.v_u16, v.v_i32, v.v_u32, v.ch as u32
    );
    (v, digest)
}

/// Struct bundling all JS-`bigint` Rust integer types (`i64`, `u64`, `i128`, `u128`).
#[js_export(rename_all = "camelCase")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BigInts {
    pub v_i64: i64,
    pub v_u64: u64,
    pub v_i128: i128,
    pub v_u128: u128,
}

/// Verifies exact round-trip and Rust formatting of 64-bit and 128-bit BigInt types.
#[js_export(rename_all = "camelCase")]
pub fn big_ints_parity(v: BigInts) -> (BigInts, String) {
    let digest = format!(
        "i64={}|u64={}|i128={}|u128={}",
        v.v_i64, v.v_u64, v.v_i128, v.v_u128
    );
    (v, digest)
}

/// Performs non-trivial 64/128-bit wrapping arithmetic across the BigInt boundary.
#[js_export(rename_all = "camelCase")]
pub fn big_int_arith(a: i128, b: u128) -> (i128, u128, i64, u64) {
    let r_i128 = a.wrapping_mul(3).wrapping_sub(1);
    let r_u128 = b.rotate_left(7) ^ 0xDEAD_BEEF_CAFE_BABE_1234_5678_9ABC_DEF0_u128;
    let r_i64 = (a as i64).wrapping_add(b as i64);
    let r_u64 = (b >> 64) as u64 ^ (b as u64);
    (r_i128, r_u128, r_i64, r_u64)
}

/// Bit-exact report of `f32` and `f64` marshaling (including `-0.0`, `NaN`, `±Infinity`, subnormals).
#[js_export(rename_all = "camelCase")]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FloatReport {
    pub f32_val: f32,
    pub f32_bits: u32,
    pub f64_val: f64,
    pub f64_bits: u64,
    pub f64_is_nan: bool,
    pub f64_is_infinite: bool,
    pub f64_is_sign_negative: bool,
}

/// Inspects and echoes `f32` and `f64` values with IEEE-754 bit patterns.
#[js_export(rename_all = "camelCase")]
pub fn float_parity(x32: f32, x64: f64) -> FloatReport {
    FloatReport {
        f32_val: x32,
        f32_bits: x32.to_bits(),
        f64_val: x64,
        f64_bits: x64.to_bits(),
        f64_is_nan: x64.is_nan(),
        f64_is_infinite: x64.is_infinite(),
        f64_is_sign_negative: x64.is_sign_negative(),
    }
}

/// Detailed UTF-8 / scalar report of a string crossed into Rust.
#[js_export(rename_all = "camelCase")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StringReport {
    pub echoed: String,
    pub byte_len: u32,
    pub char_count: u32,
    pub utf8_hex: String,
    pub reversed_chars: String,
}

fn build_string_report(s: &str) -> StringReport {
    let mut utf8_hex = String::with_capacity(s.len() * 2);
    for byte in s.as_bytes() {
        use std::fmt::Write as _;
        let _ = write!(utf8_hex, "{byte:02x}");
    }
    StringReport {
        echoed: s.to_owned(),
        byte_len: s.len() as u32,
        char_count: s.chars().count() as u32,
        utf8_hex,
        reversed_chars: s.chars().rev().collect(),
    }
}

/// Verifies owned `String` marshaling across UTF-8, emoji, ZWJ, NUL, and JS special keys.
#[js_export(rename_all = "camelCase")]
pub fn string_parity(s: String) -> StringReport {
    build_string_report(&s)
}

/// Verifies borrowed `&str` marshaling across UTF-8, emoji, ZWJ, NUL, and JS special keys.
#[js_export(rename_all = "camelCase")]
pub fn str_ref_parity(s: &str) -> StringReport {
    build_string_report(s)
}

/// Transforms a `Vec<u8>` (returns XOR'd bytes, original len, FNV-1a checksum).
#[js_export(rename_all = "camelCase")]
pub fn bytes_vec_parity(data: Vec<u8>) -> (Vec<u8>, u32, u32) {
    let mut hash: u32 = 2166136261;
    let mut transformed = Vec::with_capacity(data.len());
    for (i, b) in data.iter().copied().enumerate() {
        hash ^= u32::from(b);
        hash = hash.wrapping_mul(16777619);
        transformed.push(b ^ ((i as u8).wrapping_mul(31)));
    }
    (transformed, data.len() as u32, hash)
}

/// Reads a `&[u8]` slice and returns `(len, checksum)`.
#[js_export(rename_all = "camelCase")]
pub fn bytes_slice_parity(data: &[u8]) -> (u32, u32) {
    let mut hash: u32 = 2166136261;
    for &b in data {
        hash ^= u32::from(b);
        hash = hash.wrapping_mul(16777619);
    }
    (data.len() as u32, hash)
}

/// Copies a `JsUint8Array` into Rust `Vec<u8>`, transforms it, and returns a fresh `JsUint8Array`.
#[js_export(rename_all = "camelCase")]
pub fn js_uint8_array_transform(input: JsUint8Array) -> JsUint8Array {
    let mut bytes = input.to_vec();
    for (i, b) in bytes.iter_mut().enumerate() {
        *b = b.wrapping_add((i as u8).wrapping_mul(7));
    }
    JsUint8Array::from_slice(&bytes)
}

/// Nested `Vec<Vec<i32>>` round-trip and sum check (including empty & large vectors).
#[js_export(rename_all = "camelCase")]
pub fn vec_nested_parity(rows: Vec<Vec<i32>>) -> (Vec<Vec<i32>>, i64) {
    let mut total = 0i64;
    let out: Vec<Vec<i32>> = rows
        .into_iter()
        .map(|row| {
            row.into_iter()
                .map(|x| {
                    total += i64::from(x);
                    x.wrapping_mul(2)
                })
                .collect()
        })
        .collect();
    (out, total)
}

/// Fixed-size array `[i32; 4]` and mixed tuple `(i32, String, bool)` marshaling.
#[js_export(rename_all = "camelCase")]
pub fn array_and_tuple_parity(
    mut arr: [i32; 4],
    tup: (i32, String, bool),
) -> ([i32; 4], (bool, String, i32)) {
    arr.reverse();
    for x in &mut arr {
        *x = x.wrapping_add(1);
    }
    (arr, (!tup.2, format!("t:{}", tup.1), tup.0.wrapping_mul(3)))
}

/// Round-trips `HashMap<String, i32>`, inserting an extra entry and returning sorted keys + sum.
#[js_export(rename_all = "camelCase")]
pub fn hashmap_str_parity(
    mut map: HashMap<String, i32>,
    extra_key: String,
    extra_val: i32,
) -> (HashMap<String, i32>, Vec<String>, i64) {
    *map.entry(extra_key).or_insert(0) += extra_val;
    let mut keys: Vec<String> = map.keys().cloned().collect();
    keys.sort();
    let total: i64 = map.values().map(|&v| i64::from(v)).sum();
    (map, keys, total)
}

/// Round-trips `HashMap<i32, String>` (JS `Map<number, string>`) and returns sorted pairs.
#[js_export(rename_all = "camelCase")]
pub fn hashmap_i32_parity(map: HashMap<i32, String>) -> (HashMap<i32, String>, Vec<(i32, String)>) {
    let updated: HashMap<i32, String> = map
        .into_iter()
        .map(|(k, v)| (k.wrapping_mul(2), format!("{v}:{k}")))
        .collect();
    let mut pairs: Vec<(i32, String)> = updated.iter().map(|(&k, v)| (k, v.clone())).collect();
    pairs.sort_by_key(|(k, _)| *k);
    (updated, pairs)
}

/// Accepts `BTreeMap<String, i32>` and returns deterministically sorted entries + sum.
#[js_export(rename_all = "camelCase")]
pub fn btreemap_str_in_parity(map: BTreeMap<String, i32>) -> (Vec<(String, i32)>, i64) {
    let sum: i64 = map.values().map(|&v| i64::from(v)).sum();
    let entries: Vec<(String, i32)> = map.into_iter().collect();
    (entries, sum)
}

/// Accepts `BTreeMap<i32, String>` (JS `Map<number, string>`) and returns sorted entries.
#[js_export(rename_all = "camelCase")]
pub fn btreemap_i32_in_parity(map: BTreeMap<i32, String>) -> Vec<(i32, String)> {
    map.into_iter().collect()
}

/// Round-trips `BTreeMap<String, i32>` directly as a JS `Record<string, number>` (preserving `"__proto__"` safely).
#[js_export(rename_all = "camelCase")]
pub fn btreemap_str_return_parity(
    mut map: BTreeMap<String, i32>,
    extra_key: String,
    extra_val: i32,
) -> BTreeMap<String, i32> {
    *map.entry(extra_key).or_insert(0) += extra_val;
    map
}

/// Round-trips `BTreeMap<i32, String>` directly as a JS `Map<number, string>` inside `Result`.
#[js_export(rename_all = "camelCase")]
pub fn btreemap_i32_return_parity(
    map: BTreeMap<i32, String>,
) -> Result<BTreeMap<i32, String>, String> {
    if map.is_empty() {
        return Err("empty-btreemap".to_owned());
    }
    Ok(map
        .into_iter()
        .map(|(k, v)| (k + 10, format!("bt:{v}")))
        .collect())
}

// ============================================================================
// 6. Async / Promise Boundary & Concurrent Tasks
// ============================================================================

/// Result payload for async FFI tests.
#[js_export(rename_all = "camelCase")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AsyncReport {
    pub id: u32,
    pub label: String,
    pub value: i32,
}

/// Async export resolving `Ok(AsyncReport)` or rejecting with `Err(String)`.
#[js_export(rename_all = "camelCase")]
pub async fn async_compute(
    id: u32,
    label: &str,
    fail: Option<bool>,
) -> Result<AsyncReport, String> {
    #[cfg(mires)]
    {
        let _ = Promise::resolve(JsValue::erase(id)).await;
    }
    if fail == Some(true) {
        return Err(format!("async-err:{id}:{label}"));
    }
    Ok(AsyncReport {
        id,
        label: format!("async:{label}"),
        value: (id as i32).wrapping_mul(100),
    })
}

/// Async export returning `Promise<void>`.
#[js_export(rename_all = "camelCase")]
pub async fn async_void_ok(tag: &str) {
    let _guard = DropGuard::new(format!("void:{tag}"));
    #[cfg(mires)]
    {
        let _ = Promise::resolve(JsValue::erase(0_i32)).await;
    }
}

/// Awaits a caller-provided JS `Promise` while holding two nested `DropGuard`s across `.await`.
/// Verifies both guards run in strict LIFO order on resolution AND on rejection.
#[js_export(rename_all = "camelCase")]
pub async fn async_await_js_promise(tag: &str, promise: Promise) -> Result<i32, String> {
    let _outer = DropGuard::new(format!("async-outer:{tag}"));
    let _inner = DropGuard::new(format!("async-inner:{tag}"));
    let outcome = promise.await;
    match outcome {
        Ok(val) => {
            if let Ok(n) = val.try_read::<i32>() {
                Ok(n.wrapping_mul(2))
            } else {
                Err(format!("async-non-i32:{tag}"))
            }
        }
        Err(reason) => {
            if let Ok(msg) = reason.try_read::<&str>() {
                Err(format!("awaited-rejected:{tag}:{msg}"))
            } else if reason.is_error() {
                Err(format!("awaited-rejected:{tag}:Error"))
            } else {
                Err(format!("awaited-rejected:{tag}:other"))
            }
        }
    }
}

/// Concurrent async worker awaiting an out-of-order JS Promise without clobbering sibling tasks.
#[js_export(rename_all = "camelCase")]
pub async fn async_concurrent_worker(
    task_id: u32,
    delay_promise: Promise,
    seed: i32,
) -> Result<AsyncReport, String> {
    let _g = DropGuard::new(format!("worker:{task_id}"));
    let local_label = format!("task-{task_id}");
    let local_base = seed.wrapping_mul(10).wrapping_add(task_id as i32);
    let settled = delay_promise
        .await
        .map_err(|_| format!("worker-rejected:{task_id}"))?;
    let waited_val = settled
        .try_read::<i32>()
        .map_err(|_| format!("worker-bad-val:{task_id}"))?;
    let seq = ASYNC_SEQ.with(|c| {
        let next = c.get() + 1;
        c.set(next);
        next
    });
    Ok(AsyncReport {
        id: task_id,
        label: format!("{local_label}:seq={seq}"),
        value: local_base.wrapping_add(waited_val),
    })
}

/// Awaits a JS `Promise` while holding two `DropGuard`s and then triggers a Rust `panic!`.
/// Verifies the returned `Promise` rejects and both guards drop in strict LIFO order.
#[js_export(rename_all = "camelCase")]
pub async fn async_panic_after_await(tag: &str, promise: Promise) -> i32 {
    let _outer = DropGuard::new(format!("async-panic-outer:{tag}"));
    let _inner = DropGuard::new(format!("async-panic-inner:{tag}"));
    let _ = promise.await;
    panic!("async-ffi-panic:{tag}");
}

/// Awaits a JS `Promise` while holding two `DropGuard`s and then invokes a JS callback that throws.
/// Verifies the thrown JS value rejects the returned `Promise` and both guards drop in LIFO order.
#[js_export(rename_all = "camelCase")]
pub async fn async_callback_throw_after_await(
    tag: &str,
    promise: Promise,
    cb: JsFn<(i32,), i32>,
) -> i32 {
    let _outer = DropGuard::new(format!("async-cb-outer:{tag}"));
    let _inner = DropGuard::new(format!("async-cb-inner:{tag}"));
    let _ = promise.await;
    cb.call1(1)
}

/// Inserts a key/value entry into `HashMap<String, ValidationError>` and returns the map.
/// Used both for normal object-valued map parity and to probe `"__proto__"` key handling.
#[js_export(rename_all = "camelCase")]
pub fn hashmap_struct_parity(
    mut map: HashMap<String, ValidationError>,
    key: String,
    code: u32,
    detail: String,
) -> HashMap<String, ValidationError> {
    map.insert(
        key,
        ValidationError {
            error_code: code,
            detail_msg: detail,
        },
    );
    map
}

// ============================================================================
// 7. Recursive Box<T> ADTs, Drop Verification, and HashSet / BTreeSet Parity
// ============================================================================

/// Recursive expression AST backed by `Box<ExprTree>` (exercises arbitrary nesting beyond 16).
#[js_export(rename_all = "camelCase")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExprTree {
    Lit(i32),
    Var(String),
    Neg(Box<ExprTree>),
    Add(Box<ExprTree>, Box<ExprTree>),
    Let {
        name: String,
        val: Box<ExprTree>,
        body: Box<ExprTree>,
    },
}

fn eval_expr_env(expr: &ExprTree, env: &mut HashMap<String, i64>) -> i64 {
    match expr {
        ExprTree::Lit(n) => i64::from(*n),
        ExprTree::Var(name) => env.get(name).copied().unwrap_or(0),
        ExprTree::Neg(inner) => eval_expr_env(inner, env).wrapping_neg(),
        ExprTree::Add(lhs, rhs) => eval_expr_env(lhs, env).wrapping_add(eval_expr_env(rhs, env)),
        ExprTree::Let { name, val, body } => {
            let bound = eval_expr_env(val, env);
            let prev = env.insert(name.clone(), bound);
            let out = eval_expr_env(body, env);
            if let Some(old) = prev {
                env.insert(name.clone(), old);
            } else {
                env.remove(name);
            }
            out
        }
    }
}

/// Evaluates a recursive `ExprTree` of arbitrary depth and round-trips it back to JS.
#[js_export(rename_all = "camelCase")]
pub fn eval_and_roundtrip_expr(expr: ExprTree) -> (i64, ExprTree) {
    let mut env = HashMap::new();
    let result = eval_expr_env(&expr, &mut env);
    (result, expr)
}

/// Recursive tree struct combining `Option<Box<TreeNode>>` and `Vec<TreeNode>`.
#[js_export(rename_all = "camelCase")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TreeNode {
    pub label: String,
    pub next: Option<Box<TreeNode>>,
    pub children: Vec<TreeNode>,
}

fn transform_tree_node(mut node: TreeNode) -> (u32, TreeNode) {
    let mut count = 1u32;
    node.label = format!("v:{}", node.label);
    if let Some(next_box) = node.next.take() {
        let (sub_count, next_val) = transform_tree_node(*next_box);
        count += sub_count;
        node.next = Some(Box::new(next_val));
    }
    let mut new_children = Vec::with_capacity(node.children.len());
    for child in node.children {
        let (sub_count, child_val) = transform_tree_node(child);
        count += sub_count;
        new_children.push(child_val);
    }
    node.children = new_children;
    (count, node)
}

/// Walks a recursive `TreeNode` graph, counts all nodes, prefixes labels, and round-trips it.
#[js_export(rename_all = "camelCase")]
pub fn roundtrip_tree(node: TreeNode) -> (u32, TreeNode) {
    transform_tree_node(node)
}

/// Recursive boxed node with an observable `Drop` impl to verify JS-constructed `Box<T>` cleanup.
#[js_export(rename_all = "camelCase")]
pub struct TrackedNode {
    pub tag: String,
    pub child: Option<Box<TrackedNode>>,
}

impl Drop for TrackedNode {
    fn drop(&mut self) {
        push_drop(&format!("TrackedNode:{}", self.tag));
    }
}

/// Counts nodes in a JS-constructed `Box<TrackedNode>` chain and drops every boxed node on exit.
#[allow(clippy::boxed_local)]
#[js_export(rename_all = "camelCase")]
pub fn consume_tracked_box(node: Box<TrackedNode>) -> u32 {
    let mut count = 0u32;
    let mut cur: Option<&TrackedNode> = Some(&node);
    while let Some(n) = cur {
        count += 1;
        cur = n.child.as_deref();
    }
    count
}

/// Direct `Box<i32>`, `Box<String>`, and `Box<UserRecord>` round-trip (transparently unboxed in JS/TS).
#[allow(clippy::boxed_local)]
#[js_export(rename_all = "camelCase")]
pub fn box_primitives_and_record(
    n: Box<i32>,
    s: Box<String>,
    rec: Box<UserRecord>,
) -> (Box<i32>, Box<String>, Box<UserRecord>) {
    (
        Box::new((*n).wrapping_add(100)),
        Box::new(format!("{}:boxed", *s)),
        Box::new(roundtrip_user(*rec)),
    )
}

/// Round-trips `HashSet<String>` (JS `Set<string>`), inserting `extra`.
#[js_export(rename_all = "camelCase")]
pub fn hashset_str_parity(mut set: HashSet<String>, extra: String) -> HashSet<String> {
    set.insert(extra);
    set
}

/// Transforms `HashSet<i32>` (JS `Set<number>`).
#[js_export(rename_all = "camelCase")]
pub fn hashset_i32_parity(set: HashSet<i32>) -> HashSet<i32> {
    set.into_iter()
        .map(|x| x.wrapping_mul(2).wrapping_add(1))
        .collect()
}

/// Round-trips `BTreeSet<String>` inside `Result` (guaranteed sorted JS `Set<string>`, throws on empty).
#[js_export(rename_all = "camelCase")]
pub fn btreeset_str_parity(
    mut set: BTreeSet<String>,
    extra: String,
) -> Result<BTreeSet<String>, String> {
    if set.is_empty() {
        return Err("empty-btreeset".to_owned());
    }
    set.insert(extra);
    Ok(set)
}

/// Transforms `BTreeSet<i32>` directly as a sorted JS `Set<number>`.
#[js_export(rename_all = "camelCase")]
pub fn btreeset_i32_parity(set: BTreeSet<i32>) -> BTreeSet<i32> {
    set.into_iter().map(|x| x.wrapping_add(100)).collect()
}

/// Struct containing a nested `HashSet<String>` field (verifies native Rust->JS set marshaling inside ADTs).
#[js_export(rename_all = "camelCase")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TagBag {
    pub owner: String,
    pub tags: HashSet<String>,
}

/// Builds a `TagBag` containing `"core"`, `"__proto__"`, and all `extra_tags`.
#[js_export(rename_all = "camelCase")]
pub fn build_tag_bag(owner: String, extra_tags: Vec<String>) -> TagBag {
    let mut tags = HashSet::new();
    tags.insert("core".to_owned());
    tags.insert("__proto__".to_owned());
    for t in extra_tags {
        tags.insert(t);
    }
    TagBag { owner, tags }
}
