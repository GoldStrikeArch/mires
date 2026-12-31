//! Per-function optimization bisection controlled by `MIRES_BISECT`.
//!
//! Zero-overhead when unset: [`enabled`] checks a single process-sticky [`OnceLock`] and returns
//! `true` immediately when `MIRES_BISECT` is unset or disabled.
//!
//! ## Grammar
//!
//! Comma-separated rules with optional leading `v:` / `log:` verbose logging flag:
//!
//! - `<pass>:none` / `<pass>:off` -> disable `<pass>` for every function
//! - `<pass>:all` / `<pass>:on` -> enable `<pass>` for every function
//! - `<pass>:<0|1 bits>` -> enable `<pass>` iff the function's 64-bit hash matches the LSB-first
//!   bit pattern (character `i` matches `(hash >> i) & 1`, so appending `'0'` / `'1'` splits any
//!   bucket cleanly 50/50)
//! - `<pass>:!<0|1 bits>` -> negated LSB-first bit pattern match
//! - `<pass>:=<substr>` / `<pass>:!=<substr>` -> substring match / negated match on `fn_name`
//! - `all:<pattern>` (or bare `<pattern>` without a pass prefix) -> fallback rule when no
//!   pass-specific rule matches (note: use `all:0` rather than bare `0` in the environment because
//!   `EnvKnob` treats bare `"0"`/`"false"`/`"off"`/`"no"` as disabling `MIRES_BISECT`)
//!
//! When verbose logging (`v:` / `log:`) is active, each unique `(pass, fn_name)` decision matched
//! by a rule logs one deduplicated line to `stderr`:
//! `[bisect] pass=<pass> fn=<fn_name> enabled=<0|1> hash=<hex16>`.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Mutex, OnceLock};

use mires_object::jir::hash::Hasher128;

/// LSB-first bit-prefix pattern over the 64-bit function hash (`hash.lo`).
///
/// Pattern index `i` (0-based, left to right) matches bit `i` (`(hash >> i) & 1`), so extending
/// any pattern `p` to `p0` and `p1` partitions the matched functions cleanly into two halves.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct BitPattern {
    mask: u64,
    expected: u64,
}

impl BitPattern {
    fn parse(raw: &str) -> Option<Self> {
        if raw.is_empty() || raw.len() > 64 {
            return None;
        }
        let mut mask = 0u64;
        let mut expected = 0u64;
        for (bit_idx, byte) in raw.bytes().enumerate() {
            let bit = 1u64 << bit_idx;
            match byte {
                b'0' => mask |= bit,
                b'1' => {
                    mask |= bit;
                    expected |= bit;
                }
                _ => return None,
            }
        }
        Some(Self { mask, expected })
    }

    #[inline]
    const fn matches(self, hash: u64) -> bool {
        (hash & self.mask) == self.expected
    }
}

/// Match predicate for one pass or the `all:` fallback rule.
#[derive(Clone, Debug, Eq, PartialEq)]
enum BisectPattern {
    None,
    All,
    Bits(BitPattern),
    NotBits(BitPattern),
    Substr(String),
    NotSubstr(String),
}

impl BisectPattern {
    fn parse(raw: &str) -> Option<Self> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return None;
        }
        if trimmed.eq_ignore_ascii_case("none") || trimmed.eq_ignore_ascii_case("off") {
            return Some(Self::None);
        }
        if trimmed.eq_ignore_ascii_case("all") || trimmed.eq_ignore_ascii_case("on") {
            return Some(Self::All);
        }
        if let Some(substr) = trimmed.strip_prefix("!=") {
            return (!substr.is_empty()).then(|| Self::NotSubstr(substr.to_owned()));
        }
        if let Some(substr) = trimmed.strip_prefix('=') {
            return (!substr.is_empty()).then(|| Self::Substr(substr.to_owned()));
        }
        if let Some(bits) = trimmed.strip_prefix('!') {
            return BitPattern::parse(bits).map(Self::NotBits);
        }
        BitPattern::parse(trimmed).map(Self::Bits)
    }

    #[inline]
    fn evaluate(&self, hash: u64, fn_name: &str) -> bool {
        match self {
            Self::None => false,
            Self::All => true,
            Self::Bits(bits) => bits.matches(hash),
            Self::NotBits(bits) => !bits.matches(hash),
            Self::Substr(substr) => fn_name.contains(substr.as_str()),
            Self::NotSubstr(substr) => !fn_name.contains(substr.as_str()),
        }
    }
}

/// Parsed `MIRES_BISECT` rule specification.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct BisectSpec {
    verbose: bool,
    per_pass: BTreeMap<String, BisectPattern>,
    default_rule: Option<BisectPattern>,
}

fn normalize_pass_name(raw: &str) -> String {
    raw.trim().to_ascii_lowercase().replace('-', "_")
}

fn is_valid_pass_ident(raw: &str) -> bool {
    !raw.is_empty()
        && raw
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

impl BisectSpec {
    /// Parses a `MIRES_BISECT` specification string. Returns `None` when empty or containing no
    /// recognized directives.
    #[must_use]
    pub(crate) fn parse(raw: &str) -> Option<Self> {
        let mut rest = raw.trim();
        if rest.is_empty() {
            return None;
        }
        let mut spec = Self::default();
        while let Some(stripped) = rest
            .strip_prefix("v:")
            .or_else(|| rest.strip_prefix("V:"))
            .or_else(|| rest.strip_prefix("log:"))
            .or_else(|| rest.strip_prefix("LOG:"))
        {
            spec.verbose = true;
            rest = stripped.trim_start();
        }
        if rest.is_empty() {
            return spec.verbose.then_some(spec);
        }
        let mut parsed_any = spec.verbose;
        for raw_token in rest.split(',') {
            let mut token = raw_token.trim();
            if token.is_empty() {
                continue;
            }
            if token.eq_ignore_ascii_case("v") || token.eq_ignore_ascii_case("log") {
                spec.verbose = true;
                parsed_any = true;
                continue;
            }
            while let Some(stripped) = token
                .strip_prefix("v:")
                .or_else(|| token.strip_prefix("V:"))
                .or_else(|| token.strip_prefix("log:"))
                .or_else(|| token.strip_prefix("LOG:"))
            {
                spec.verbose = true;
                parsed_any = true;
                token = stripped.trim_start();
            }
            if token.is_empty() {
                continue;
            }
            let (pass_opt, pat_raw) = if token.starts_with('=') || token.starts_with('!') {
                (None, token)
            } else if let Some((lhs, rhs)) = token.split_once(':') {
                let lhs_trim = lhs.trim();
                if is_valid_pass_ident(lhs_trim) {
                    (Some(normalize_pass_name(lhs_trim)), rhs.trim())
                } else {
                    (None, token)
                }
            } else {
                (None, token)
            };
            let Some(pattern) = BisectPattern::parse(pat_raw) else {
                continue;
            };
            parsed_any = true;
            match pass_opt {
                Some(pass) if pass != "all" => {
                    spec.per_pass.insert(pass, pattern);
                }
                _ => {
                    spec.default_rule = Some(pattern);
                }
            }
        }
        parsed_any.then_some(spec)
    }

    fn explicit_rule_for(&self, pass: &str) -> Option<&BisectPattern> {
        if let Some(rule) = self.per_pass.get(pass) {
            return Some(rule);
        }
        if pass.contains('-') {
            let norm = normalize_pass_name(pass);
            if let Some(rule) = self.per_pass.get(&norm) {
                return Some(rule);
            }
        }
        None
    }

    fn rule_for(&self, pass: &str) -> Option<&BisectPattern> {
        self.explicit_rule_for(pass).or(self.default_rule.as_ref())
    }

    /// Evaluates `(enabled, matched_rule, hash)` for `(pass, fn_name)` without side effects.
    #[must_use]
    pub(crate) fn evaluate(&self, pass: &str, fn_name: &str) -> (bool, bool, u64) {
        let hash = fn_hash(fn_name);
        match self.rule_for(pass) {
            Some(rule) => (rule.evaluate(hash, fn_name), true, hash),
            None => (true, false, hash),
        }
    }

    /// Evaluates `(enabled, matched_explicit_rule, hash)` checking ONLY explicit pass rules
    /// (`per_pass`), ignoring `default_rule` (`all:` / bare patterns).
    #[must_use]
    pub(crate) fn evaluate_explicit(&self, pass: &str, fn_name: &str) -> (bool, bool, u64) {
        let hash = fn_hash(fn_name);
        match self.explicit_rule_for(pass) {
            Some(rule) => (rule.evaluate(hash, fn_name), true, hash),
            None => (true, false, hash),
        }
    }

    /// Returns whether this spec enables `pass` for `fn_name`.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn is_enabled(&self, pass: &str, fn_name: &str) -> bool {
        self.evaluate(pass, fn_name).0
    }

    /// Returns whether this spec explicitly enables `pass` for `fn_name`, ignoring `all:`.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn is_enabled_explicit(&self, pass: &str, fn_name: &str) -> bool {
        self.evaluate_explicit(pass, fn_name).0
    }
}

/// Deterministic 64-bit hash of a function name for bisection bucketing (`Hasher128::lo`).
#[must_use]
pub(crate) fn fn_hash(fn_name: &str) -> u64 {
    let mut hasher = Hasher128::new();
    hasher.write(b"mires.bisect.fn.v1\0");
    hasher.write(fn_name.as_bytes());
    hasher.finish().lo
}

fn spec_from_env() -> Option<&'static BisectSpec> {
    static SPEC: OnceLock<Option<BisectSpec>> = OnceLock::new();
    SPEC.get_or_init(|| {
        let raw = crate::env::read_knob(crate::env::EnvKnob::Bisect)?;
        if !crate::env::is_truthy_or_selector(&raw) {
            return None;
        }
        BisectSpec::parse(&raw)
    })
    .as_ref()
}

fn log_decision_once(pass: &str, fn_name: &str, enabled: bool, hash: u64) {
    static SEEN: OnceLock<Mutex<BTreeSet<(String, String)>>> = OnceLock::new();
    let seen = SEEN.get_or_init(|| Mutex::new(BTreeSet::new()));
    let inserted = {
        let mut guard = seen
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.insert((pass.to_owned(), fn_name.to_owned()))
    };
    if inserted {
        eprintln!(
            "[bisect] pass={pass} fn={fn_name} enabled={} hash={hash:016x}",
            u8::from(enabled)
        );
    }
}

/// Returns whether per-function optimization `pass` should run on `fn_name`.
///
/// Fast-paths to `true` via a single [`OnceLock`] check when `MIRES_BISECT` is unset.
#[inline]
#[must_use]
pub(crate) fn enabled(pass: &'static str, fn_name: &str) -> bool {
    let Some(spec) = spec_from_env() else {
        return true;
    };
    let (allow, matched_rule, hash) = spec.evaluate(pass, fn_name);
    if spec.verbose && (matched_rule || (spec.per_pass.is_empty() && spec.default_rule.is_none())) {
        log_decision_once(pass, fn_name, allow, hash);
    }
    allow
}

/// Returns whether opt-in pass `pass` (such as `"emi"`) should run on `fn_name`, consulting ONLY
/// explicit `pass:<rule>` directives in `MIRES_BISECT` and ignoring `all:` / bare fallback rules.
///
/// Keeping `all:none` orthogonal lets `MIRES_EMI_SEED=<seed> MIRES_BISECT=all:none` keep EMI
/// mutations enabled while disabling all optimizers, while `MIRES_BISECT=emi:<bits>` (or
/// `v:emi:<bits>`) bisects the exact mutated function directly.
#[inline]
#[must_use]
pub(crate) fn enabled_explicit(pass: &'static str, fn_name: &str) -> bool {
    let Some(spec) = spec_from_env() else {
        return true;
    };
    let (allow, matched_rule, hash) = spec.evaluate_explicit(pass, fn_name);
    if spec.verbose && matched_rule {
        log_decision_once(pass, fn_name, allow, hash);
    }
    allow
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fn_hash_is_deterministic_and_distinct() {
        let h1 = fn_hash("demo$foo$h1111");
        let h2 = fn_hash("demo$foo$h1111");
        let h3 = fn_hash("demo$bar$h2222");
        assert_eq!(h1, h2);
        assert_ne!(h1, h3);
    }

    #[test]
    fn bit_splitting_partitions_every_bucket_cleanly() {
        let names: Vec<String> = (0..512)
            .map(|i| format!("crate$mod$fn_{i:04}$h{i:08x}"))
            .collect();

        // Depth 1: `0` and `1` partition 100% of functions with ~50/50 split.
        let spec0 = BisectSpec::parse("inline:0").expect("parse 0");
        let spec1 = BisectSpec::parse("inline:1").expect("parse 1");
        let mut count0 = 0usize;
        let mut count1 = 0usize;
        for name in &names {
            let m0 = spec0.is_enabled("inline", name);
            let m1 = spec1.is_enabled("inline", name);
            assert_ne!(m0, m1, "0 and 1 must be exact complements for {name}");
            if m0 {
                count0 += 1;
            } else {
                count1 += 1;
            }
        }
        assert_eq!(count0 + count1, names.len());
        assert!(
            count0 > 200 && count1 > 200,
            "skewed split: {count0}/{count1}"
        );

        // Depth 2: appending `0` / `1` to `0` partitions the `0` bucket cleanly.
        let spec00 = BisectSpec::parse("inline:00").expect("parse 00");
        let spec01 = BisectSpec::parse("inline:01").expect("parse 01");
        for name in &names {
            let m0 = spec0.is_enabled("inline", name);
            let m00 = spec00.is_enabled("inline", name);
            let m01 = spec01.is_enabled("inline", name);
            if m0 {
                assert_ne!(m00, m01, "00 and 01 must partition bucket 0 for {name}");
            } else {
                assert!(!m00 && !m01, "outside bucket 0 must not match 00 or 01");
            }
        }
    }

    #[test]
    fn parses_all_rule_forms_negation_substring_and_precedence() {
        // Empty / invalid inputs yield None.
        assert_eq!(BisectSpec::parse(""), None);
        assert_eq!(BisectSpec::parse("   "), None);
        assert_eq!(BisectSpec::parse("inline:bogus"), None);

        // `none` / `off` vs `all` / `on`.
        let off = BisectSpec::parse("range:none,dce:off,pea:all,gvn:on").expect("parse");
        assert!(!off.is_enabled("range", "any_fn"));
        assert!(!off.is_enabled("dce", "any_fn"));
        assert!(off.is_enabled("pea", "any_fn"));
        assert!(off.is_enabled("gvn", "any_fn"));
        assert!(off.is_enabled("inline", "any_fn"));

        // Negated bit pattern `!bits` is exact complement of `bits`.
        let pos = BisectSpec::parse("licm:101").expect("parse");
        let neg = BisectSpec::parse("licm:!101").expect("parse");
        for i in 0..128 {
            let name = format!("f_{i}");
            assert_ne!(pos.is_enabled("licm", &name), neg.is_enabled("licm", &name));
        }

        // Substring match and negated substring match, including Rust `::` paths.
        let sub = BisectSpec::parse("v:inline:=foo::bar,range:!=hot_loop").expect("parse");
        assert!(sub.verbose);
        assert!(sub.is_enabled("inline", "crate::foo::bar$h1"));
        assert!(!sub.is_enabled("inline", "crate::baz$h2"));
        assert!(!sub.is_enabled("range", "my_hot_loop$h3"));
        assert!(sub.is_enabled("range", "cold_path$h4"));

        // Bare `=foo::bar` and `!=foo::bar` without a pass prefix apply to `all` without
        // splitting on `::`.
        let bare_sub = BisectSpec::parse("!=foo::bar").expect("parse bare !=");
        assert!(!bare_sub.is_enabled("dce", "pkg::foo::bar"));
        assert!(bare_sub.is_enabled("dce", "pkg::other"));

        let bare_eq = BisectSpec::parse("log:=foo::bar").expect("parse log:=foo::bar");
        assert!(bare_eq.verbose);
        assert!(bare_eq.is_enabled("post_opt", "pkg::foo::bar"));
        assert!(!bare_eq.is_enabled("post_opt", "pkg::other"));

        // Pass-specific rules take precedence over `all:` / bare fallback rules.
        let prec = BisectSpec::parse("all:none,inline:all,loop-opt:on").expect("parse prec");
        assert!(!prec.is_enabled("dce", "f"));
        assert!(!prec.is_enabled("range", "f"));
        assert!(prec.is_enabled("inline", "f"));
        assert!(prec.is_enabled("loop_opt", "f"));
        assert!(prec.is_enabled("loop-opt", "f"));

        // Bare bit pattern acts as fallback rule for all passes.
        let bare_bits = BisectSpec::parse("01").expect("parse bare bits");
        let explicit_bits = BisectSpec::parse("all:01").expect("parse explicit all bits");
        for i in 0..64 {
            let name = format!("fn_{i}");
            assert_eq!(
                bare_bits.is_enabled("pea", &name),
                explicit_bits.is_enabled("pea", &name)
            );
        }
    }

    #[test]
    fn bit_pattern_rejects_empty_invalid_and_over_64_bits() {
        assert_eq!(BitPattern::parse(""), None);
        assert_eq!(BitPattern::parse("012"), None);
        assert_eq!(BitPattern::parse(&"0".repeat(65)), None);
        let exact64 = BitPattern::parse(&"1".repeat(64)).expect("64 bits ok");
        assert!(exact64.matches(u64::MAX));
        assert!(!exact64.matches(u64::MAX - 1));
    }

    #[test]
    fn explicit_evaluation_ignores_all_default_rule_and_honors_explicit_emi_rules() {
        let all_none = BisectSpec::parse("all:none").expect("parse all:none");
        assert!(!all_none.is_enabled("gvn", "crate$foo"));
        assert!(all_none.is_enabled_explicit("emi", "crate$foo"));
        assert!(!all_none.evaluate_explicit("emi", "crate$foo").1);

        let emi_none = BisectSpec::parse("all:none,emi:none").expect("parse emi:none");
        assert!(!emi_none.is_enabled_explicit("emi", "crate$foo"));
        assert!(emi_none.evaluate_explicit("emi", "crate$foo").1);

        let emi_sub = BisectSpec::parse("all:none,v:emi:=target").expect("parse emi:=target");
        assert!(emi_sub.is_enabled_explicit("emi", "pkg$target$h1"));
        assert!(!emi_sub.is_enabled_explicit("emi", "pkg$other$h2"));

        let emi0 = BisectSpec::parse("emi:0").expect("parse emi:0");
        let emi1 = BisectSpec::parse("emi:1").expect("parse emi:1");
        for i in 0..64 {
            let name = format!("fn_{i}");
            assert_ne!(
                emi0.is_enabled_explicit("emi", &name),
                emi1.is_enabled_explicit("emi", &name)
            );
        }
    }
}
