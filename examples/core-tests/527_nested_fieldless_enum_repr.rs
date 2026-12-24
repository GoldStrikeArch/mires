//! Regression coverage for nested enums pairing fieldless enums (default, `#[repr(i8)]`, and
//! explicit/negative discriminants) with numeric, boolean, string, collection, option, boxed,
//! result, tuple, and struct variants (`enum_repr` Pass-A / Pass-B agreement).

#![no_std]
#![no_main]

extern crate alloc;

#[path = "prelude.rs"]
mod prelude;
use prelude::*;

use alloc::boxed::Box;
use alloc::rc::Rc;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::hint::black_box as bb;
use core::num::NonZeroU32;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Filter {
    All,
    Active,
    Done,
}

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(i8)]
enum SignedKind {
    Neg = -2,
    Zero = 0,
    Pos = 3,
    High = 7,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SparseDisc {
    A = 10,
    B = 25,
    C = 40,
}

#[derive(Clone, PartialEq)]
struct PairStruct {
    a: i32,
    b: Option<bool>,
}

#[derive(Clone, PartialEq)]
enum Action {
    Toggle(i32),
    Show(Filter),
}

#[derive(Clone, PartialEq)]
enum RichAction {
    Unit,
    Int(i32),
    Signed(SignedKind),
    Sparse(SparseDisc),
    Ord(Ordering),
    Flag(bool),
    Text(String),
    List(Vec<i32>),
    OptFilter(Option<Filter>),
    BoxedSigned(Box<SignedKind>),
    Res(Result<Filter, i32>),
    Pair(PairStruct),
    Bytes([u8; 2]),
    NonZero(NonZeroU32),
    Shared(Rc<str>),
    Nested(Box<Action>),
}

#[inline(never)]
fn mk_action(i: usize) -> Action {
    match i {
        0 => Action::Toggle(0),
        1 => Action::Toggle(1),
        2 => Action::Toggle(2),
        3 => Action::Show(Filter::All),
        4 => Action::Show(Filter::Active),
        _ => Action::Show(Filter::Done),
    }
}

#[inline(never)]
fn action_tag(a: &Action) -> i32 {
    match a {
        Action::Toggle(n) => 100 + *n,
        Action::Show(Filter::All) => 200,
        Action::Show(Filter::Active) => 201,
        Action::Show(Filter::Done) => 202,
    }
}

#[inline(never)]
fn mk_rich(i: usize) -> RichAction {
    match i {
        0 => RichAction::Unit,
        1 => RichAction::Int(-2),
        2 => RichAction::Int(0),
        3 => RichAction::Int(1),
        4 => RichAction::Int(3),
        5 => RichAction::Int(10),
        6 => RichAction::Signed(SignedKind::Neg),
        7 => RichAction::Signed(SignedKind::Zero),
        8 => RichAction::Signed(SignedKind::Pos),
        9 => RichAction::Signed(SignedKind::High),
        10 => RichAction::Sparse(SparseDisc::A),
        11 => RichAction::Sparse(SparseDisc::B),
        12 => RichAction::Sparse(SparseDisc::C),
        13 => RichAction::Ord(Ordering::Less),
        14 => RichAction::Ord(Ordering::Equal),
        15 => RichAction::Ord(Ordering::Greater),
        16 => RichAction::Flag(false),
        17 => RichAction::Flag(true),
        18 => RichAction::Text("Active".to_string()),
        19 => RichAction::List(vec![1, 2]),
        20 => RichAction::OptFilter(None),
        21 => RichAction::OptFilter(Some(Filter::Active)),
        22 => RichAction::BoxedSigned(Box::new(SignedKind::Pos)),
        23 => RichAction::Res(Ok(Filter::Done)),
        24 => RichAction::Res(Err(2)),
        25 => RichAction::Pair(PairStruct {
            a: 3,
            b: Some(true),
        }),
        26 => RichAction::Bytes([1, 2]),
        27 => RichAction::NonZero(NonZeroU32::new(7).unwrap()),
        28 => RichAction::Shared(Rc::from("Done")),
        29 => RichAction::Nested(Box::new(Action::Toggle(1))),
        _ => RichAction::Nested(Box::new(Action::Show(Filter::Active))),
    }
}

#[inline(never)]
fn rich_tag(r: &RichAction) -> i32 {
    match r {
        RichAction::Unit => 0,
        RichAction::Int(_) => 1,
        RichAction::Signed(_) => 2,
        RichAction::Sparse(_) => 3,
        RichAction::Ord(_) => 4,
        RichAction::Flag(_) => 5,
        RichAction::Text(_) => 6,
        RichAction::List(_) => 7,
        RichAction::OptFilter(_) => 8,
        RichAction::BoxedSigned(_) => 9,
        RichAction::Res(_) => 10,
        RichAction::Pair(_) => 11,
        RichAction::Bytes(_) => 12,
        RichAction::NonZero(_) => 13,
        RichAction::Shared(_) => 14,
        RichAction::Nested(inner) => {
            15 + if matches!(**inner, Action::Show(_)) {
                1
            } else {
                0
            }
        }
    }
}

#[no_mangle]
pub extern "C" fn rust_entry() {
    let actions: Vec<Action> = (0..6).map(|i| mk_action(bb(i))).collect();
    let mut act_ok = true;
    let expected_tags = [100, 101, 102, 200, 201, 202];
    for (i, a) in actions.iter().enumerate() {
        if action_tag(a) != expected_tags[i] {
            act_ok = false;
        }
    }
    for (i, a) in actions.iter().enumerate() {
        for (j, b) in actions.iter().enumerate() {
            if (a == b) != (i == j) {
                act_ok = false;
            }
        }
    }
    let opt_actions: Vec<Option<Action>> =
        actions.iter().cloned().map(Some).chain([None]).collect();
    for (i, oa) in opt_actions.iter().enumerate() {
        let got = match oa {
            Some(a) => action_tag(a),
            None => -1,
        };
        let want = if i < expected_tags.len() {
            expected_tags[i]
        } else {
            -1
        };
        if got != want {
            act_ok = false;
        }
    }
    print_bool(act_ok);

    let rich: Vec<RichAction> = (0..31).map(|i| mk_rich(bb(i))).collect();
    let mut rich_ok = true;
    let mut tag_sum: i32 = 0;
    for (i, r) in rich.iter().enumerate() {
        let t = rich_tag(r);
        tag_sum += t;
        for (j, s) in rich.iter().enumerate() {
            if i == j {
                if r != s {
                    rich_ok = false;
                }
            } else if r == s {
                rich_ok = false;
            }
        }
    }
    let mut cloned = rich.clone();
    cloned.reverse();
    let old = core::mem::replace(&mut cloned[0], mk_rich(bb(0)));
    if old != rich[rich.len() - 1] {
        rich_ok = false;
    }
    let opt_rich: Vec<Option<RichAction>> = cloned.into_iter().map(Some).chain([None]).collect();
    if opt_rich.len() != 32 || opt_rich[31].is_some() {
        rich_ok = false;
    }
    if opt_rich[0].as_ref().map(rich_tag) != Some(0) {
        rich_ok = false;
    }
    print_bool(rich_ok);
    print_i32(tag_sum);
}
