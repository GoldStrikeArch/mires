//! Dedicated Rust-2021 / Rust-2024 syntax stress fixture for `syn` + `prettyplease`.
//!
//! Exercises deep macros, complex `where` clauses, HRTBs, GATs, `async fn`,
//! RPITIT, `use<...>` precise capturing, `let ... else`, inner/outer attributes,
//! `#[unsafe(...)]`, `unsafe extern`, exhaustive patterns, const generics,
//! raw/byte/C strings, numeric literals, raw identifiers, and Unicode identifiers.

#![allow(dead_code, unused_variables, non_camel_case_types, non_snake_case)]

use core::future::Future;
use core::marker::PhantomData;

/// Deep recursive TT-muncher and nested repetition macro.
macro_rules! build_table {
    (@acc [$($done:tt)*]) => {
        &[$($done)*]
    };
    (@acc [$($done:tt)*] ($key:ident => [$($val:expr),* $(,)?]); $($rest:tt)*) => {
        build_table!(
            @acc [$($done)* (stringify!($key), &[$($val),*]),]
            $($rest)*
        )
    };
    ($($key:ident => [$($val:expr),* $(,)?]);* $(;)?) => {
        build_table!(@acc [] $(($key => [$($val),*]);)*)
    };
}

macro_rules! nested_expr {
    ($x:expr) => { $x };
    ($x:expr, $($rest:expr),+ $(,)?) => {
        ($x).wrapping_add(nested_expr!($($rest),+))
    };
}

macro_rules! define_tagged_enums {
    (
        $(
            $(#[$meta:meta])*
            $vis:vis enum $name:ident<$($lt:lifetime,)* $($ty:ident),* $(; const $cn:ident : $cty:ty = $cdef:expr)?>
            where $($wh:tt)*
            {
                $(
                    $(#[$vmeta:meta])*
                    $variant:ident $( ( $($tuple_ty:ty),* $(,)? ) )? $( { $($field:ident : $fty:ty),* $(,)? } )?
                ),* $(,)?
            }
        )*
    ) => {
        $(
            $(#[$meta])*
            $vis enum $name<$($lt,)* $($ty,)* $(const $cn: $cty = $cdef)?>
            where $($wh)*
            {
                $(
                    $(#[$vmeta])*
                    $variant $( ( $($tuple_ty),* ) )? $( { $($field : $fty),* } )?,
                )*
            }
        )*
    };
}

define_tagged_enums! {
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub enum TaggedPacket<'a, T; const CAP: usize = 16>
    where
        T: Clone + 'a,
    {
        Empty,
        Borrowed(&'a [T]),
        Fixed {
            buf: [u8; CAP],
            tag: u16,
        },
    }
}

/// Generic Associated Types (GATs) + complex HRTB `where` clauses + RPITIT.
pub trait LendingPipeline<const LANES: usize = 4> {
    type Item<'a>
    where
        Self: 'a;

    type Window<'a, T, const W: usize>: AsRef<[T]>
    where
        Self: 'a,
        T: Clone + 'a;

    type Error;

    fn borrow_item<'a>(&'a self, index: usize) -> Option<Self::Item<'a>>;

    fn transform<'a, F, U>(&'a self, f: F) -> Result<U, Self::Error>
    where
        F: for<'b> Fn(&'b Self::Item<'a>) -> Option<U> + Send + Sync,
        U: Default + 'static;

    fn fetch_async<'a>(
        &'a self,
        key: &'a str,
    ) -> impl Future<Output = Result<usize, Self::Error>> + use<'a, Self, LANES>;
}

#[repr(C, align(16))]
#[derive(Clone, Debug)]
pub struct Matrix<T, const ROWS: usize, const COLS: usize = 4>
where
    T: Copy + Default,
{
    data: [[T; COLS]; ROWS],
    marker: PhantomData<fn() -> T>,
}

impl<T, const ROWS: usize, const COLS: usize> Matrix<T, ROWS, COLS>
where
    T: Copy + Default,
{
    pub const CELL_COUNT: usize = const { ROWS * COLS };

    pub const fn new(fill: T) -> Self {
        Self {
            data: [[fill; COLS]; ROWS],
            marker: PhantomData,
        }
    }

    pub fn fold_rows<F, Acc>(&self, init: Acc, mut f: F) -> Acc
    where
        F: for<'r> FnMut(Acc, &'r [T; COLS]) -> Acc,
    {
        let mut acc = init;
        for row in &self.data {
            acc = f(acc, row);
        }
        acc
    }
}

/// Rust 2024 `unsafe extern` block and `#[unsafe(...)]` attributes.
unsafe extern "C" {
    #[link_name = "mires_external_probe"]
    pub fn probe_version(major: u32, minor: u32) -> u32;
    pub fn raw_hook(ptr: *const u8, len: usize) -> isize;
}

#[unsafe(no_mangle)]
#[unsafe(export_name = "syn_selfhost_sentinel_symbol")]
pub extern "C-unwind" fn exported_sentinel(code: i32) -> i32 {
    code ^ 0x5A5A_1234
}

/// `async fn`, `async move`, `.await`, and `let ... else` control flow.
pub async fn async_orchestrator<'a, F, Fut>(
    input: &'a [Option<(u32, &'a str)>],
    runner: F,
) -> Result<u64, &'static str>
where
    F: Fn(&'a str) -> Fut + Send + 'a,
    Fut: Future<Output = Result<u64, &'static str>> + 'a,
{
    let mut total = 0u64;
    'outer: for slot in input {
        let Some((weight, label)) = slot else {
            continue 'outer;
        };
        let Ok(partial) = runner(label).await else {
            return Err("runner failed");
        };
        let extra = async move {
            let scaled = u64::from(*weight).wrapping_mul(partial);
            scaled ^ 0xCAFE_BABE_u64
        }
        .await;
        total = total.wrapping_add(extra);
    }
    Ok(total)
}

/// Exhaustive pattern matching: slice patterns, `@` bindings, ranges, or-patterns, guards.
pub fn classify_payload(bytes: &[u8], tag: char, pair: (i32, Option<i32>)) -> i64 {
    let slice_score = match bytes {
        [] => 0,
        [only] => i64::from(*only),
        [first @ 0x00..=0x7F, middle @ .., last @ (0xFE | 0xFF)] if !middle.is_empty() => {
            i64::from(*first) + (middle.len() as i64) * 10 + i64::from(*last)
        }
        [head, tail @ ..] => i64::from(*head) - tail.len() as i64,
    };

    let char_score = match tag {
        'a'..='z' | 'A'..='Z' => 1,
        '0'..='9' => 2,
        '\u{03B1}'..='\u{03C9}' => 3,
        '\u{1F980}' => 4,
        _ => -1,
    };

    let pair_score = match pair {
        (x @ -10..=10, Some(y @ (1 | 2 | 4 | 8))) => i64::from(x * y),
        (x, Some(y)) if x.checked_add(y).is_some() => i64::from(x + y),
        (x, None) => i64::from(x),
        _ => 0,
    };

    slice_score + char_score + pair_score
}

/// Raw strings, byte strings, C-strings, numeric literal suffixes, raw & Unicode identifiers.
pub fn literals_and_unicode() -> (u64, &'static str, &'static [u8], &'static core::ffi::CStr) {
    let αβγ_λ: u64 = 0xDEAD_BEEF_u64;
    let данные: u64 = 0b1010_0101_1100_0011u64;
    let 計算結果: u64 = 0o755_000_u64;
    let café_naïve: f64 = 1.25e-10_f64 + 3.141_592_653_589_793f64;

    let r#match = nested_expr!(αβγ_λ, данные, 計算結果, café_naïve as u64);
    let r#type = r###"raw "string" with ## hashes and \n escapes"###;
    let r#async = br#"raw byte string with "quotes" and \t literal"#;
    let c_lit = cr#"null-terminated "C" string literal"#;

    let _table = build_table! {
        alpha => [1u32, 2u32, 3u32];
        beta => [b'A' as u32, b'\x7F' as u32];
        gamma => [0xFF_u32];
    };

    (r#match, r#type, r#async, c_lit)
}

#[cfg_attr(
    debug_assertions,
    expect(clippy::too_many_arguments, reason = "syntax stress test")
)]
pub fn complex_closure_and_attrs<const N: usize>(
    seed: [u32; N],
) -> impl Fn(u32) -> [u32; N] + Clone {
    move |delta: u32| {
        let mut out = seed;
        let mut idx = 0usize;
        while idx < N {
            out[idx] = out[idx].wrapping_add(delta ^ (idx as u32));
            idx += 1;
        }
        out
    }
}
