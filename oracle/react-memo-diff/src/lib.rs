//! React memo vs `no_memo` differential harness components.
//!
//! Compiled twice from the exact same source:
//!   - Default feature set: normal `#[component]` / `#[component(export)]` (auto-memoized)
//!   - `--features no-memo`: `#[component(no_memo)]` / `#[component(export, no_memo)]`
//!
//! Every scenario drives the same sequence of events against both builds in real React and
//! asserts byte-for-byte identical DOM snapshots after every step:
//!   1. `ReorderLab`: keyed + unkeyed list reorders (reverse, rotate, swap, splice, filter)
//!   2. `InteriorMutLab`: interior-mutable `Ref<Vec<String>>`, `Rc<RefCell<...>>`, and `Cell<i32>`
//!   3. `SignedZeroLab`: `-0.0 <-> +0.0` and `NaN` transitions across state and child props
//!   4. `PanicRetryLab`: mid-render panic caught by ErrorBoundary + state recovery retry
//!   5. `ExtStoreLab`: `use_sync_external_store` with external pushes + channel switching

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use mires::js_export;
use mires_react::prelude::*;

// ============================================================================
// 1. ReorderLab: keyed & unkeyed list reorders
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
struct RowItem {
    id: u32,
    tag: String,
    val: i32,
}

#[cfg_attr(feature = "no-memo", component(no_memo))]
#[cfg_attr(not(feature = "no-memo"), component)]
fn KeyedRow(id: u32, tag: String, val: i32, active: bool) -> Element {
    rsx! {
        <li data-id={id} class={if active { "active" } else { "idle" }}>
            <span>{tag}</span>
            <strong>{val}</strong>
        </li>
    }
}

#[cfg_attr(feature = "no-memo", component(export, no_memo))]
#[cfg_attr(not(feature = "no-memo"), component(export))]
pub fn ReorderLab() -> Element {
    let (items, set_items) = use_state(|| {
        vec![
            RowItem {
                id: 1,
                tag: "alpha".into(),
                val: 10,
            },
            RowItem {
                id: 2,
                tag: "beta".into(),
                val: 20,
            },
            RowItem {
                id: 3,
                tag: "gamma".into(),
                val: 30,
            },
            RowItem {
                id: 4,
                tag: "delta".into(),
                val: 40,
            },
            RowItem {
                id: 5,
                tag: "eps".into(),
                val: 50,
            },
        ]
    });
    let (active_id, set_active_id) = use_state(|| 2u32);
    let (only_even, set_only_even) = use_state(|| false);
    let (ticks, set_ticks) = use_state(|| 0u32);

    let active = active_id.get();
    let even_only = only_even.get();
    let tick = ticks.get();

    let keyed_rows: Vec<Element> = items.with(|list| {
        list.iter()
            .filter(|it| !even_only || it.id % 2 == 0)
            .map(|it| {
                rsx! {
                    <KeyedRow
                        key={it.id}
                        id={it.id}
                        tag={it.tag.clone()}
                        val={it.val}
                        active={it.id == active}
                    />
                }
            })
            .collect()
    });

    let summary = items.with(|list| {
        list.iter()
            .map(|it| format!("{}:{}", it.id, it.val))
            .collect::<Vec<_>>()
            .join(",")
    });

    rsx! {
        <section data-lab="reorder">
            <output data-out="tick">{tick}</output>
            <output data-out="summary">{summary}</output>
            <button data-act="reverse" on_click={move |_| set_items.update(|l| {
                let mut v = l.clone();
                v.reverse();
                v
            })}>"rev"</button>
            <button data-act="rotate" on_click={move |_| set_items.update(|l| {
                let mut v = l.clone();
                if !v.is_empty() { v.rotate_left(1); }
                v
            })}>"rot"</button>
            <button data-act="swap" on_click={move |_| set_items.update(|l| {
                let mut v = l.clone();
                if v.len() >= 2 {
                    let last = v.len() - 1;
                    v.swap(0, last);
                    v[0].val += 7;
                }
                v
            })}>"swap"</button>
            <button data-act="splice" on_click={move |_| set_items.update(|l| {
                let mut v = l.clone();
                if v.len() >= 3 {
                    v.remove(1);
                }
                let next_id = v.iter().map(|x| x.id).max().unwrap_or(0) + 1;
                v.insert(1, RowItem { id: next_id, tag: format!("new-{next_id}"), val: (next_id as i32) * 11 });
                v
            })}>"splice"</button>
            <button data-act="filter" on_click={move |_| set_only_even.update(|b| !*b)}>"filter"</button>
            <button data-act="active" on_click={move |_| set_active_id.update(|id| (id % 5) + 1)}>"active"</button>
            <button data-act="tick" on_click={move |_| set_ticks.update(|t| t + 1)}>"tick"</button>
            <ul>{keyed_rows}</ul>
        </section>
    }
}

// ============================================================================
// 2. InteriorMutLab: interior-mutable Ref + Rc<RefCell<...>> + Cell
// ============================================================================

#[derive(Clone)]
struct SharedBag {
    notes: Rc<RefCell<Vec<String>>>,
    counter: Rc<Cell<i32>>,
}

#[cfg_attr(feature = "no-memo", component(no_memo))]
#[cfg_attr(not(feature = "no-memo"), component)]
fn BagReader(bag: SharedBag, extra: String) -> Element {
    let joined = bag.notes.borrow().join("|");
    let count = bag.counter.get();
    rsx! {
        <div data-part="bag">
            <span data-out="notes">{joined}</span>
            <span data-out="cell">{count}</span>
            <span data-out="extra">{extra}</span>
        </div>
    }
}

#[cfg_attr(feature = "no-memo", component(no_memo))]
#[cfg_attr(not(feature = "no-memo"), component)]
fn RefReader(log_ref: Ref<Vec<String>>) -> Element {
    let text = log_ref.with_ref(|v| v.join(";"));
    rsx! {
        <span data-out="child-ref">{text}</span>
    }
}

#[cfg_attr(feature = "no-memo", component(export, no_memo))]
#[cfg_attr(not(feature = "no-memo"), component(export))]
pub fn InteriorMutLab() -> Element {
    let log_ref = use_ref(|| vec!["init".to_string()]);
    let (bag, _set_bag) = use_state(|| SharedBag {
        notes: Rc::new(RefCell::new(vec!["a".into()])),
        counter: Rc::new(Cell::new(1)),
    });
    let (rev, set_rev) = use_state(|| 0u32);
    let rev_val = rev.get();

    // Mutate ref and Rc<RefCell>/Cell in event handlers WITHOUT changing `bag`'s identity,
    // then trigger a re-render via `set_rev`. Memoization MUST NOT serve stale DOM!
    let bag_for_mut = bag.get();
    let bag_for_pop = bag.get();
    let bag_for_child = bag.get();

    let ref_snapshot = log_ref.with_ref(|v| v.join(","));

    rsx! {
        <section data-lab="interior-mut">
            <output data-out="rev">{rev_val}</output>
            <output data-out="ref">{ref_snapshot}</output>
            <button data-act="mut-all" on_click={move |_| {
                log_ref.with_mut(|v| v.push(format!("r{}", v.len())));
                let next = bag_for_mut.counter.get() + 5;
                bag_for_mut.counter.set(next);
                bag_for_mut.notes.borrow_mut().push(format!("n{next}"));
                set_rev.update(|n| n + 1);
            }}>"mut-all"</button>
            <button data-act="pop-note" on_click={move |_| {
                bag_for_pop.notes.borrow_mut().pop();
                bag_for_pop.counter.set(bag_for_pop.counter.get() - 2);
                set_rev.update(|n| n + 1);
            }}>"pop-note"</button>
            <button data-act="rev-only" on_click={move |_| {
                log_ref.with_mut(|v| {
                    if let Some(first) = v.first_mut() {
                        first.push('!');
                    }
                });
                set_rev.update(|n| n + 1);
            }}>"rev-only"</button>
            <RefReader log_ref={log_ref} />
            <BagReader bag={bag_for_child} extra={format!("e:{rev_val}")} />
        </section>
    }
}

// ============================================================================
// 3. SignedZeroLab: -0.0 <-> +0.0 and NaN transitions
// ============================================================================

#[derive(Clone, Copy, PartialEq)]
struct FloatPair {
    x: f64,
    y: f32,
}

#[cfg_attr(feature = "no-memo", component(no_memo))]
#[cfg_attr(not(feature = "no-memo"), component)]
fn FloatPairChip(pair: FloatPair) -> Element {
    let sx = if pair.x.is_sign_negative() {
        "nx"
    } else {
        "px"
    };
    let sy = if pair.y.is_sign_negative() {
        "ny"
    } else {
        "py"
    };
    rsx! {
        <span data-out="pair-sign">{format!("{sx}:{sy}")}</span>
    }
}

#[cfg_attr(feature = "no-memo", component(no_memo))]
#[cfg_attr(not(feature = "no-memo"), component)]
fn FloatChip(v64: f64, v32: f32, opt64: Option<f64>) -> Element {
    let neg64 = v64.is_sign_negative();
    let inv64_neg = (1.0_f64 / v64).is_sign_negative();
    let bits64 = format!(
        "{:016x}",
        if v64.is_nan() {
            0x7ff8_0000_0000_0000u64
        } else {
            v64.to_bits()
        }
    );
    let neg32 = v32.is_sign_negative();
    let bits32 = format!(
        "{:08x}",
        if v32.is_nan() {
            0x7fc0_0000u32
        } else {
            v32.to_bits()
        }
    );
    let opt_str = match opt64 {
        None => "none".to_string(),
        Some(x) => format!(
            "{}:{}",
            if x.is_sign_negative() { "n" } else { "p" },
            if x.is_nan() {
                0x7ff8_0000_0000_0000u64
            } else {
                x.to_bits()
            }
        ),
    };
    rsx! {
        <div data-part="chip">
            <span data-out="neg64">{if neg64 { "neg" } else { "pos" }}</span>
            <span data-out="inv64">{if inv64_neg { "-inf" } else { "+inf" }}</span>
            <span data-out="bits64">{bits64}</span>
            <span data-out="neg32">{if neg32 { "neg32" } else { "pos32" }}</span>
            <span data-out="bits32">{bits32}</span>
            <span data-out="opt64">{opt_str}</span>
        </div>
    }
}

#[cfg_attr(feature = "no-memo", component(export, no_memo))]
#[cfg_attr(not(feature = "no-memo"), component(export))]
pub fn SignedZeroLab() -> Element {
    let (v64, set_v64) = use_state(|| 0.0_f64);
    let (v32, set_v32) = use_state(|| 0.0_f32);
    let (opt64, set_opt64) = use_state(|| Some(0.0_f64));
    let cur64 = v64.get();
    let cur32 = v32.get();
    let cur_opt = opt64.get();

    // Direct inline sign check in parent + forwarded to child FloatChip!
    let direct_neg = cur64.is_sign_negative();
    let direct_recip_neg = (1.0_f64 / cur64).is_sign_negative();
    let direct_bits = format!(
        "{:016x}",
        if cur64.is_nan() {
            0x7ff8_0000_0000_0000u64
        } else {
            cur64.to_bits()
        }
    );

    rsx! {
        <section data-lab="signed-zero">
            <output data-out="parent-neg">{if direct_neg { "NEG" } else { "POS" }}</output>
            <output data-out="parent-recip">{if direct_recip_neg { "NINF" } else { "PINF" }}</output>
            <output data-out="parent-bits">{direct_bits}</output>
            <button data-act="neg-zero" on_click={move |_| {
                set_v64.set(-0.0_f64);
                set_v32.set(-0.0_f32);
                set_opt64.set(Some(-0.0_f64));
            }}>"-0"</button>
            <button data-act="pos-zero" on_click={move |_| {
                set_v64.set(0.0_f64);
                set_v32.set(0.0_f32);
                set_opt64.set(Some(0.0_f64));
            }}>"+0"</button>
            <button data-act="nan" on_click={move |_| {
                set_v64.set(f64::NAN);
                set_v32.set(f32::NAN);
                set_opt64.set(None);
            }}>"nan"</button>
            <button data-act="one" on_click={move |_| {
                set_v64.set(-1.5_f64);
                set_v32.set(2.25_f32);
                set_opt64.set(Some(-1.5_f64));
            }}>"one"</button>
            <FloatChip v64={cur64} v32={cur32} opt64={cur_opt} />
            <FloatPairChip pair={FloatPair { x: cur64, y: cur32 }} />
        </section>
    }
}

// ============================================================================
// 4. PanicRetryLab: mid-render panic + ErrorBoundary retry recovery
// ============================================================================

#[cfg_attr(feature = "no-memo", component(export, no_memo))]
#[cfg_attr(not(feature = "no-memo"), component(export))]
pub fn PanicRetryLab(should_panic: bool, value: i32, tag: String) -> Element {
    let (local_clicks, set_local_clicks) = use_state(|| 0i32);
    let clicks = local_clicks.get();
    let derived = format!("{tag}:{}:{}", value * 3, clicks);
    if should_panic {
        panic!("intentional mid-render panic for {tag}");
    }
    rsx! {
        <section data-lab="panic-retry">
            <output data-out="derived">{derived}</output>
            <output data-out="value">{value}</output>
            <button data-act="inc" on_click={move |_| set_local_clicks.update(|n| n + 1)}>"inc"</button>
        </section>
    }
}

// ============================================================================
// 5. ExtStoreLab: use_sync_external_store with external notifications & channel switch
// ============================================================================

struct ExtStore {
    values: [i32; 2],
    version: u32,
    listeners: Vec<(u64, Callback<()>)>,
    next_id: u64,
}

thread_local! {
    static EXT_STORE: RefCell<ExtStore> = const {
        RefCell::new(ExtStore {
            values: [10, 100],
            version: 0,
            listeners: Vec::new(),
            next_id: 1,
        })
    };
}

#[js_export(name = "reset_ext_store")]
pub fn reset_ext_store() {
    EXT_STORE.with(|s| {
        let mut st = s.borrow_mut();
        st.values = [10, 100];
        st.version = 0;
        st.listeners.clear();
        st.next_id = 1;
    });
}

#[js_export(name = "push_ext_store")]
pub fn push_ext_store(channel: u32, delta: i32) {
    let listeners: Vec<Callback<()>> = EXT_STORE.with(|s| {
        let mut st = s.borrow_mut();
        let idx = (channel as usize) & 1;
        st.values[idx] = st.values[idx].wrapping_add(delta);
        st.version = st.version.wrapping_add(1);
        st.listeners.iter().map(|(_, cb)| *cb).collect()
    });
    for cb in listeners {
        cb.emit(());
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct StoreSnap {
    channel: usize,
    value: i32,
    version: u32,
}

#[cfg_attr(feature = "no-memo", component(export, no_memo))]
#[cfg_attr(not(feature = "no-memo"), component(export))]
pub fn ExtStoreLab() -> Element {
    let (channel, set_channel) = use_state(|| 0usize);
    let (local_note, set_local_note) = use_state(|| 0u32);
    let ch = channel.get();
    let note = local_note.get();

    let snap = use_sync_external_store(
        move |on_change: Callback<()>| {
            let id = EXT_STORE.with(|s| {
                let mut st = s.borrow_mut();
                let id = st.next_id;
                st.next_id += 1;
                st.listeners.push((id, on_change));
                id
            });
            Some(Box::new(move || {
                EXT_STORE.with(|s| {
                    s.borrow_mut().listeners.retain(|(lid, _)| *lid != id);
                });
            }) as Box<dyn FnOnce()>)
        },
        move || {
            EXT_STORE.with(|s| {
                let st = s.borrow();
                StoreSnap {
                    channel: ch,
                    value: st.values[ch & 1],
                    version: st.version,
                }
            })
        },
        None::<fn() -> StoreSnap>,
    );

    let summary = snap.with(|s| format!("ch={} val={} ver={}", s.channel, s.value, s.version));

    rsx! {
        <section data-lab="ext-store">
            <output data-out="snap">{summary}</output>
            <output data-out="note">{note}</output>
            <button data-act="switch" on_click={move |_| set_channel.update(|c| 1 - *c)}>"switch"</button>
            <button data-act="note" on_click={move |_| set_local_note.update(|n| n + 1)}>"note"</button>
        </section>
    }
}
