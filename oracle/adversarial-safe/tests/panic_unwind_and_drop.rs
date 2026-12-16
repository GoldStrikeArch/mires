#![forbid(unsafe_code)]
#![cfg_attr(
    any(not(target_family = "wasm"), target_os = "wasi"),
    feature(panic_update_hook)
)]

//! Panic, Unwind, Drop, Synchronization Poisoning, Panic Hooks, Leakpocalypse,
//! and BufWriter Panic Safety Torture Suite.

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet, VecDeque};
use std::hint::black_box;
use std::io::{self, BufWriter, Write};
use std::marker::PhantomData;
use std::panic::{self, AssertUnwindSafe};
use std::rc::Rc;
use std::sync::{Mutex, MutexGuard, RwLock, RwLockReadGuard, RwLockWriteGuard, TryLockError};

use mires_oracle_adversarial_safe::{DropGuard, DropLog};

/// Runs `$body` directly in the SAME stack frame as 3 live RAII guards (no closure
/// indirection masking `#[rustc_nounwind]` missing-landing-pad bugs!) and asserts
/// strict LIFO drop order, exact count, and `thread::panicking()` state.
macro_rules! assert_lifo_unwind_drops {
    ($body:block) => {{
        let log = DropLog::new();
        assert!(
            !std::thread::panicking(),
            "must not be panicking before catch_unwind"
        );

        let res = panic::catch_unwind(AssertUnwindSafe(|| {
            let _g1 = DropGuard::with_panicking_tag(&log, "g1");
            {
                let _g2 = DropGuard::with_panicking_tag(&log, "g2");
                let _g3 = DropGuard::with_panicking_tag(&log, "g3");
                $body
            }
            #[allow(unreachable_code)]
            log.push("unreachable");
        }));

        assert!(res.is_err(), "expected panic to be caught by catch_unwind");
        assert!(
            !std::thread::panicking(),
            "must not still be panicking after catch_unwind returns"
        );
        assert_eq!(
            log.snapshot(),
            vec!["g3:unwind", "g2:unwind", "g1:unwind"],
            "RAII guards must run in exact LIFO order with panicking() == true"
        );
    }};
}

#[test]
fn unwind_drop_explicit_panic_static_and_formatted() {
    assert_lifo_unwind_drops!({
        panic!("explicit static boom");
    });
    assert_lifo_unwind_drops!({
        let n = black_box(42u32);
        panic!("explicit formatted boom: {n}");
    });
}

#[test]
fn unwind_drop_option_unwrap() {
    assert_lifo_unwind_drops!({
        let opt: Option<i32> = black_box(None);
        let _ = opt.unwrap();
    });
}

#[test]
fn unwind_drop_option_expect() {
    assert_lifo_unwind_drops!({
        let opt: Option<i32> = black_box(None);
        let _ = opt.expect("expected option value");
    });
}

#[test]
fn unwind_drop_result_unwrap() {
    assert_lifo_unwind_drops!({
        let res: Result<i32, &str> = black_box(Err("bad result"));
        let _ = res.unwrap();
    });
}

#[test]
fn unwind_drop_result_expect() {
    assert_lifo_unwind_drops!({
        let res: Result<i32, &str> = black_box(Err("bad result"));
        let _ = res.expect("result expectation failed");
    });
}

#[test]
fn unwind_drop_assert_false() {
    assert_lifo_unwind_drops!({
        assert!(black_box(false));
    });
}

#[test]
fn unwind_drop_assert_eq() {
    assert_lifo_unwind_drops!({
        assert_eq!(black_box(1u32), black_box(2u32));
    });
}

#[test]
fn unwind_drop_slice_oob() {
    assert_lifo_unwind_drops!({
        let v = black_box(vec![10u32, 20, 30]);
        let _ = black_box(v[black_box(99)]);
    });
}

#[test]
fn unwind_drop_str_non_char_boundary() {
    assert_lifo_unwind_drops!({
        // 'é' is 2 UTF-8 bytes (0xC3, 0xA9), so byte index 1 is mid-character.
        let s = black_box("éllo");
        let _ = black_box(&s[black_box(1)..]);
    });
}

#[test]
fn unwind_drop_div_and_rem_by_zero() {
    assert_lifo_unwind_drops!({
        let zero = black_box(0i32);
        let _ = black_box(1i32) / zero;
    });
    assert_lifo_unwind_drops!({
        let zero = black_box(0u64);
        let _ = black_box(17u64) % zero;
    });
}

#[test]
fn unwind_drop_vec_remove_oob() {
    assert_lifo_unwind_drops!({
        let mut v = black_box(vec![1u32, 2, 3]);
        let _ = v.remove(black_box(99));
    });
}

#[test]
fn unwind_drop_panic_any_and_resume_unwind_custom_payload() {
    #[derive(Debug, PartialEq, Eq)]
    struct CustomPayload {
        code: u32,
        tag: String,
    }

    let log = DropLog::new();
    let caught = panic::catch_unwind(AssertUnwindSafe(|| {
        let _g1 = DropGuard::with_panicking_tag(&log, "outer1");
        let inner = panic::catch_unwind(AssertUnwindSafe(|| {
            let _g2 = DropGuard::with_panicking_tag(&log, "inner1");
            panic::panic_any(CustomPayload {
                code: 0xDEAD_BEEF,
                tag: String::from("custom-any"),
            });
        }));
        let payload = inner.expect_err("inner panic_any must be caught");
        assert!(!std::thread::panicking());
        panic::resume_unwind(payload);
    }));

    let err = caught.expect_err("resume_unwind must propagate to outer catch_unwind");
    assert!(!std::thread::panicking());
    let custom = err
        .downcast_ref::<CustomPayload>()
        .expect("outer catch_unwind must preserve exact CustomPayload type");
    assert_eq!(
        custom,
        &CustomPayload {
            code: 0xDEAD_BEEF,
            tag: String::from("custom-any"),
        }
    );
    assert_eq!(log.snapshot(), vec!["inner1:unwind", "outer1:unwind"]);
}

#[test]
fn nested_catch_unwind_inside_drop_preserves_outer_payload() {
    struct NestedDropGuard {
        log: DropLog,
        name: &'static str,
        nested_msg: &'static str,
        depth: usize,
    }

    impl Drop for NestedDropGuard {
        fn drop(&mut self) {
            assert!(
                std::thread::panicking(),
                "NestedDropGuard::drop must observe panicking() == true"
            );
            self.log.push(format!("{}:enter", self.name));
            let log = self.log.clone();
            let msg = self.nested_msg;
            let depth = self.depth;
            let inner = panic::catch_unwind(AssertUnwindSafe(move || {
                let _inner_guard = DropGuard::with_panicking_tag(&log, format!("{msg}:guard"));
                if depth > 1 {
                    let _deeper = NestedDropGuard {
                        log: log.clone(),
                        name: "deep_drop",
                        nested_msg: "deep_inner",
                        depth: depth - 1,
                    };
                    panic!("{msg}");
                } else {
                    panic!("{msg}");
                }
            }));
            let err = inner.expect_err("nested catch_unwind inside Drop must catch inner panic");
            let caught_str = err
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| err.downcast_ref::<&'static str>().copied())
                .expect("inner payload must be string");
            assert_eq!(caught_str, self.nested_msg);
            assert!(
                std::thread::panicking(),
                "outer unwind must STILL report panicking() == true after inner catch_unwind"
            );
            self.log.push(format!("{}:exit", self.name));
        }
    }

    let log = DropLog::new();
    let outer = panic::catch_unwind(AssertUnwindSafe(|| {
        let _before = DropGuard::with_panicking_tag(&log, "before");
        let _nested = NestedDropGuard {
            log: log.clone(),
            name: "mid_drop",
            nested_msg: "inner",
            depth: 2,
        };
        let _after = DropGuard::with_panicking_tag(&log, "after");
        panic!("outer");
    }));

    let err = outer.expect_err("outer panic must be caught");
    assert!(!std::thread::panicking());
    let outer_msg = err
        .downcast_ref::<&'static str>()
        .copied()
        .or_else(|| err.downcast_ref::<String>().map(String::as_str))
        .expect("outer payload must remain &'static str or String");
    assert_eq!(
        outer_msg, "outer",
        "nested catch_unwind inside Drop must NOT clobber outer panic payload"
    );
    assert_eq!(
        log.snapshot(),
        vec![
            "after:unwind",
            "mid_drop:enter",
            "deep_drop:enter",
            "deep_inner:guard:unwind",
            "deep_drop:exit",
            "inner:guard:unwind",
            "mid_drop:exit",
            "before:unwind",
        ]
    );
}

#[test]
fn mutex_clean_lock_in_drop_during_unwind_does_not_poison() {
    let mutex = Mutex::new(10u32);
    struct CleanLockOnDrop<'a>(&'a Mutex<u32>);
    impl Drop for CleanLockOnDrop<'_> {
        fn drop(&mut self) {
            assert!(std::thread::panicking());
            let mut guard = self.0.lock().expect("lock during unwind drop must succeed");
            *guard += 32;
            // guard drops cleanly here without introducing a new panic
        }
    }

    let res = panic::catch_unwind(AssertUnwindSafe(|| {
        let _guard = CleanLockOnDrop(&mutex);
        panic!("outer unwind");
    }));
    assert!(res.is_err());
    assert!(
        !mutex.is_poisoned(),
        "clean lock+unlock inside Drop during unwind must NOT poison Mutex"
    );
    assert_eq!(*mutex.lock().expect("mutex must remain unpoisoned"), 42);
}

#[test]
fn mutex_panic_while_holding_lock_poisons_and_recovers() {
    let mutex = Mutex::new(vec![1u32, 2, 3]);

    {
        let _g = mutex.lock().unwrap();
        assert!(matches!(mutex.try_lock(), Err(TryLockError::WouldBlock)));
    }
    assert!(!mutex.is_poisoned());

    let res = panic::catch_unwind(AssertUnwindSafe(|| {
        let mut g = mutex.lock().unwrap();
        g.push(99);
        panic!("panic while holding mutex");
    }));
    assert!(res.is_err());
    assert!(
        mutex.is_poisoned(),
        "panic while holding MutexGuard MUST poison Mutex"
    );

    let poison_err = mutex
        .lock()
        .expect_err("locked poisoned mutex must return Err");
    assert_eq!(**poison_err.get_ref(), vec![1, 2, 3, 99]);
    {
        let mut recovered = poison_err.into_inner();
        recovered.push(100);
    }
    assert!(mutex.is_poisoned());
    assert!(matches!(mutex.try_lock(), Err(TryLockError::Poisoned(_))));

    mutex.clear_poison();
    assert!(!mutex.is_poisoned());
    assert_eq!(*mutex.lock().unwrap(), vec![1, 2, 3, 99, 100]);
}

#[test]
fn rwlock_drop_during_unwind_and_poisoning_semantics() {
    let rw = RwLock::new(100i32);

    // Multiple simultaneous readers allowed; writer blocked while read-locked.
    {
        let r1 = rw.read().unwrap();
        let r2 = rw.read().unwrap();
        assert_eq!(*r1, 100);
        assert_eq!(*r2, 100);
        assert!(matches!(rw.try_write(), Err(TryLockError::WouldBlock)));
    }

    // Panic while holding read lock MUST NOT poison RwLock.
    let res = panic::catch_unwind(AssertUnwindSafe(|| {
        let r = rw.read().unwrap();
        assert_eq!(*r, 100);
        panic!("panic under read guard");
    }));
    assert!(res.is_err());
    assert!(
        !rw.is_poisoned(),
        "panicking while holding RwLockReadGuard must NOT poison RwLock"
    );

    // Clean read + write inside Drop during unwind MUST NOT poison RwLock.
    struct CleanRwDrop<'a>(&'a RwLock<i32>);
    impl Drop for CleanRwDrop<'_> {
        fn drop(&mut self) {
            assert!(std::thread::panicking());
            let v = *self.0.read().unwrap();
            *self.0.write().unwrap() = v + 23;
        }
    }
    let res = panic::catch_unwind(AssertUnwindSafe(|| {
        let _d = CleanRwDrop(&rw);
        panic!("outer unwind with clean rwlock drop");
    }));
    assert!(res.is_err());
    assert!(
        !rw.is_poisoned(),
        "clean RwLock write+unlock inside Drop during unwind must NOT poison"
    );
    assert_eq!(*rw.read().unwrap(), 123);

    // Panic while holding write lock MUST poison RwLock.
    let res = panic::catch_unwind(AssertUnwindSafe(|| {
        let mut w = rw.write().unwrap();
        assert!(matches!(rw.try_read(), Err(TryLockError::WouldBlock)));
        assert!(matches!(rw.try_write(), Err(TryLockError::WouldBlock)));
        *w = 777;
        panic!("panic under write guard");
    }));
    assert!(res.is_err());
    assert!(
        rw.is_poisoned(),
        "panic under RwLockWriteGuard MUST poison RwLock"
    );
    assert_eq!(*rw.read().unwrap_err().into_inner(), 777);
    assert_eq!(*rw.write().unwrap_err().into_inner(), 777);

    rw.clear_poison();
    assert!(!rw.is_poisoned());
    assert_eq!(*rw.read().unwrap(), 777);
}

#[test]
fn sync_guards_not_send_and_sync_trait_verification() {
    // Safe autoref-based compile-time trait probe without any unsafe or unstable features.
    trait FallbackNotSend {
        fn is_send(&self) -> bool {
            false
        }
    }
    impl<T: ?Sized> FallbackNotSend for &T {}

    trait FallbackNotSync {
        fn is_sync(&self) -> bool {
            false
        }
    }
    impl<T: ?Sized> FallbackNotSync for &T {}

    struct Probe<T: ?Sized>(PhantomData<T>);
    impl<T: Send + ?Sized> Probe<T> {
        fn is_send(&self) -> bool {
            true
        }
    }
    impl<T: Sync + ?Sized> Probe<T> {
        fn is_sync(&self) -> bool {
            true
        }
    }

    macro_rules! check_send {
        ($ty:ty) => {
            (&Probe::<$ty>(PhantomData)).is_send()
        };
    }
    macro_rules! check_sync {
        ($ty:ty) => {
            (&Probe::<$ty>(PhantomData)).is_sync()
        };
    }

    assert!(check_send!(Mutex<i32>));
    assert!(check_sync!(Mutex<i32>));
    assert!(
        !check_send!(MutexGuard<'static, i32>),
        "MutexGuard must be !Send"
    );
    assert!(
        check_sync!(MutexGuard<'static, i32>),
        "MutexGuard<i32> must be Sync"
    );
    assert!(!check_send!(MutexGuard<'static, Cell<i32>>));
    assert!(!check_sync!(MutexGuard<'static, Cell<i32>>));

    assert!(check_send!(RwLock<i32>));
    assert!(check_sync!(RwLock<i32>));
    assert!(
        !check_send!(RwLockReadGuard<'static, i32>),
        "RwLockReadGuard must be !Send"
    );
    assert!(
        check_sync!(RwLockReadGuard<'static, i32>),
        "RwLockReadGuard<i32> must be Sync"
    );
    assert!(
        !check_send!(RwLockWriteGuard<'static, i32>),
        "RwLockWriteGuard must be !Send"
    );
    assert!(
        check_sync!(RwLockWriteGuard<'static, i32>),
        "RwLockWriteGuard<i32> must be Sync"
    );
    assert!(!check_sync!(RwLockReadGuard<'static, Cell<i32>>));
    assert!(!check_sync!(RwLockWriteGuard<'static, Cell<i32>>));
}

#[test]
fn panic_hook_set_take_and_update_capture_payload_and_location() {
    struct RestoreHook(Option<Box<dyn Fn(&panic::PanicHookInfo<'_>) + Send + Sync + 'static>>);
    impl Drop for RestoreHook {
        fn drop(&mut self) {
            // Never call `set_hook` while panicking (would cause a double-panic abort).
            if !std::thread::panicking() {
                if let Some(prev) = self.0.take() {
                    panic::set_hook(prev);
                }
            }
        }
    }

    // Serialize global hook mutation in case native tests run multi-threaded.
    static HOOK_LOCK: Mutex<()> = Mutex::new(());
    let _lock = HOOK_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut restore = RestoreHook(Some(panic::take_hook()));
    let my_tid = std::thread::current().id();

    #[derive(Debug, Clone, PartialEq, Eq)]
    struct HookEvent {
        stage: &'static str,
        payload_str: Option<String>,
        payload_u32: Option<u32>,
        has_location: bool,
        file_matches: bool,
        line_nonzero: bool,
    }

    let events: std::sync::Arc<Mutex<Vec<HookEvent>>> = std::sync::Arc::new(Mutex::new(Vec::new()));

    // 1) Install custom hook via `set_hook` (filter by current ThreadId for multi-threaded native safety).
    {
        let events = events.clone();
        panic::set_hook(Box::new(move |info| {
            if std::thread::current().id() != my_tid {
                return;
            }
            let loc = info.location();
            events.lock().unwrap().push(HookEvent {
                stage: "custom",
                payload_str: info.payload_as_str().map(String::from),
                payload_u32: info.payload().downcast_ref::<u32>().copied(),
                has_location: loc.is_some(),
                file_matches: loc.is_some_and(|l| l.file().ends_with("panic_unwind_and_drop.rs")),
                line_nonzero: loc.is_some_and(|l| l.line() > 0),
            });
        }));
    }

    let _ = panic::catch_unwind(|| panic!("hook-static-msg"));
    let _ = panic::catch_unwind(|| {
        let x = black_box(77u32);
        panic!("hook-fmt-{x}");
    });
    let _ = panic::catch_unwind(|| panic::panic_any(0xCAFEu32));

    // 2) Chain wrapper via `update_hook`.
    {
        let events = events.clone();
        panic::update_hook(move |prev, info| {
            if std::thread::current().id() != my_tid {
                prev(info);
                return;
            }
            let loc = info.location();
            events.lock().unwrap().push(HookEvent {
                stage: "wrapper",
                payload_str: info.payload_as_str().map(String::from),
                payload_u32: info.payload().downcast_ref::<u32>().copied(),
                has_location: loc.is_some(),
                file_matches: loc.is_some_and(|l| l.file().ends_with("panic_unwind_and_drop.rs")),
                line_nonzero: loc.is_some_and(|l| l.line() > 0),
            });
            prev(info);
        });
    }

    let _ = panic::catch_unwind(|| panic!("hook-chained"));

    // 3) `take_hook` removes custom chain and returns it.
    let taken = panic::take_hook();
    // Install a silent hook before testing that `taken` is no longer active.
    panic::set_hook(Box::new(|_| {}));
    let _ = panic::catch_unwind(|| panic!("after-take"));
    drop(taken);

    // Restore original hook explicitly BEFORE running assertions.
    if let Some(prev) = restore.0.take() {
        panic::set_hook(prev);
    }

    let captured = events.lock().unwrap().clone();
    assert_eq!(
        captured.len(),
        5,
        "expected 3 custom + 1 wrapper + 1 forwarded custom event"
    );

    assert_eq!(captured[0].stage, "custom");
    assert_eq!(captured[0].payload_str.as_deref(), Some("hook-static-msg"));
    assert_eq!(captured[0].payload_u32, None);
    assert!(captured[0].has_location && captured[0].file_matches && captured[0].line_nonzero);

    assert_eq!(captured[1].stage, "custom");
    assert_eq!(captured[1].payload_str.as_deref(), Some("hook-fmt-77"));
    assert!(captured[1].has_location && captured[1].file_matches && captured[1].line_nonzero);

    assert_eq!(captured[2].stage, "custom");
    assert_eq!(captured[2].payload_str, None);
    assert_eq!(captured[2].payload_u32, Some(0xCAFE));
    assert!(captured[2].has_location && captured[2].file_matches && captured[2].line_nonzero);

    assert_eq!(captured[3].stage, "wrapper");
    assert_eq!(captured[3].payload_str.as_deref(), Some("hook-chained"));
    assert_eq!(captured[4].stage, "custom");
    assert_eq!(captured[4].payload_str.as_deref(), Some("hook-chained"));
}

#[test]
fn leakpocalypse_hashmap_drain_forget_preserves_invariants() {
    let mut map: HashMap<String, Vec<u32>> = HashMap::new();
    for i in 0..64u32 {
        map.insert(format!("key-{i}"), vec![i, i * 2]);
    }
    assert_eq!(map.len(), 64);

    let mut drain = map.drain();
    let mut consumed = 0usize;
    for _ in 0..5 {
        if drain.next().is_some() {
            consumed += 1;
        }
    }
    assert_eq!(consumed, 5);
    core::mem::forget(drain);

    // Container must remain completely empty and sound after forgotten Drain.
    assert_eq!(map.len(), 0);
    assert!(map.is_empty());
    assert_eq!(map.iter().count(), 0);
    assert_eq!(map.get("key-0"), None);
    assert_eq!(map.get("key-63"), None);
    assert_eq!(map.remove("key-10"), None);

    map.clear();
    assert_eq!(map.len(), 0);

    for i in 0..48u32 {
        assert_eq!(map.insert(format!("key-{i}"), vec![i + 100]), None);
    }
    assert_eq!(map.len(), 48);
    assert_eq!(map.get("key-0"), Some(&vec![100]));
    assert_eq!(map.remove("key-7"), Some(vec![107]));
    assert_eq!(map.len(), 47);
    assert_eq!(map.iter().count(), 47);
}

#[test]
fn leakpocalypse_hashset_drain_forget_preserves_invariants() {
    let mut set: HashSet<String> = HashSet::new();
    for i in 0..40u32 {
        assert!(set.insert(format!("item-{i}")));
    }
    let mut drain = set.drain();
    assert!(drain.next().is_some());
    assert!(drain.next().is_some());
    core::mem::forget(drain);

    assert_eq!(set.len(), 0);
    assert!(set.is_empty());
    assert_eq!(set.iter().count(), 0);
    assert!(!set.contains("item-0"));
    assert!(!set.remove("item-1"));

    set.clear();
    for i in 0..25u32 {
        assert!(set.insert(format!("item-{i}")));
    }
    assert_eq!(set.len(), 25);
    assert!(set.contains("item-12"));
    assert!(set.remove("item-12"));
    assert_eq!(set.len(), 24);
}

#[test]
fn leakpocalypse_vec_drain_forget_preserves_invariants() {
    let mut v: Vec<String> = (0..30).map(|i| format!("v{i}")).collect();
    {
        let mut d = v.drain(5..20);
        assert_eq!(d.next().as_deref(), Some("v5"));
        assert_eq!(d.next().as_deref(), Some("v6"));
        core::mem::forget(d);
    }

    // Stdlib Leakpocalypse guarantee: prefix `0..5` stays intact and valid, length == 5.
    assert_eq!(v.len(), 5);
    assert_eq!(v, vec!["v0", "v1", "v2", "v3", "v4"]);

    v.push(String::from("fresh"));
    assert_eq!(v.len(), 6);
    assert_eq!(v[5], "fresh");

    // Also test forgetting a full-range drain `0..`.
    let mut full = v.drain(..);
    assert_eq!(full.next().as_deref(), Some("v0"));
    core::mem::forget(full);
    assert_eq!(v.len(), 0);
    assert!(v.is_empty());

    v.clear();
    v.extend((0..10).map(|i| format!("new{i}")));
    assert_eq!(v.len(), 10);
    assert_eq!(v[9], "new9");
}

#[test]
fn leakpocalypse_string_drain_forget_preserves_utf8_invariants() {
    let mut s = String::from("αβγδεζηθ");
    {
        // 'α' is 2 bytes; drain bytes 2..10 ("βγδε")
        let mut d = s.drain(2..10);
        assert_eq!(d.next(), Some('β'));
        core::mem::forget(d);
    }

    // `String::drain` only removes bytes on `Drop` (u8 is Copy, so forgetting leaves valid UTF-8 intact).
    assert!(core::str::from_utf8(s.as_bytes()).is_ok());
    assert_eq!(s, "αβγδεζηθ");
    s.push_str("Ω!");
    assert_eq!(s, "αβγδεζηθΩ!");

    let mut full = s.drain(..);
    assert_eq!(full.next(), Some('α'));
    core::mem::forget(full);
    assert!(core::str::from_utf8(s.as_bytes()).is_ok());

    s.clear();
    assert_eq!(s.len(), 0);
    s.push_str("reused-utf8-🦀");
    assert_eq!(s, "reused-utf8-🦀");
}

#[test]
fn leakpocalypse_vecdeque_drain_forget_preserves_ring_invariants() {
    let mut dq: VecDeque<String> = VecDeque::with_capacity(16);
    // Force a wrapped ring buffer (head != 0).
    for i in 0..14 {
        dq.push_back(format!("init-{i}"));
    }
    for _ in 0..9 {
        let _ = dq.pop_front();
    }
    for i in 14..28 {
        dq.push_back(format!("init-{i}"));
    }
    assert_eq!(dq.len(), 19);

    {
        let mut d = dq.drain(4..14);
        assert_eq!(d.next().as_deref(), Some("init-13"));
        assert_eq!(d.next().as_deref(), Some("init-14"));
        core::mem::forget(d);
    }

    // Stdlib VecDeque::drain truncates to prefix 0..4 before yielding so forgetting is sound.
    assert_eq!(dq.len(), 4);
    assert_eq!(
        dq.iter().map(String::as_str).collect::<Vec<_>>(),
        vec!["init-9", "init-10", "init-11", "init-12"]
    );

    dq.push_front(String::from("front"));
    dq.push_back(String::from("back"));
    assert_eq!(dq.len(), 6);
    assert_eq!(dq.front().map(String::as_str), Some("front"));
    assert_eq!(dq.back().map(String::as_str), Some("back"));

    let mut full = dq.drain(..);
    assert_eq!(full.next().as_deref(), Some("front"));
    core::mem::forget(full);
    assert_eq!(dq.len(), 0);
    assert!(dq.is_empty());

    dq.clear();
    for i in 0..10 {
        dq.push_back(format!("after-{i}"));
    }
    assert_eq!(dq.len(), 10);
    assert_eq!(dq.pop_front().as_deref(), Some("after-0"));
}

#[test]
fn bufwriter_partial_write_panic_does_not_duplicate_bytes_in_drop() {
    struct PartialThenPanicSink {
        written: Rc<RefCell<Vec<u8>>>,
        calls: Rc<RefCell<usize>>,
        panic_on_call: usize,
        max_per_write: usize,
    }

    impl Write for PartialThenPanicSink {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            let mut calls = self.calls.borrow_mut();
            *calls += 1;
            let call_num = *calls;
            drop(calls);

            if call_num == self.panic_on_call {
                panic!("sink write panicked on call {call_num}");
            }
            let take = buf.len().min(self.max_per_write);
            self.written.borrow_mut().extend_from_slice(&buf[..take]);
            Ok(take)
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    // Case 1: Panic during explicit `flush()` after partial write of 4 bytes.
    {
        let written = Rc::new(RefCell::new(Vec::new()));
        let calls = Rc::new(RefCell::new(0usize));
        let sink = PartialThenPanicSink {
            written: written.clone(),
            calls: calls.clone(),
            panic_on_call: 2,
            max_per_write: 4,
        };

        let res = panic::catch_unwind(AssertUnwindSafe(move || {
            let mut bw = BufWriter::with_capacity(16, sink);
            bw.write_all(b"0123456789AB").unwrap(); // buffered (12 <= 16)
            bw.flush().unwrap(); // call 1 writes "0123", call 2 panics; Drop runs during unwind!
        }));
        assert!(res.is_err());
        assert_eq!(
            *written.borrow(),
            b"0123",
            "BufWriter::drop must NOT re-flush or duplicate already-written bytes after panic"
        );
        assert_eq!(
            *calls.borrow(),
            2,
            "BufWriter::drop must NOT invoke inner write again after write panicked"
        );
    }

    // Case 2: Panic triggered implicitly by filling buffer past capacity.
    {
        let written = Rc::new(RefCell::new(Vec::new()));
        let calls = Rc::new(RefCell::new(0usize));
        let sink = PartialThenPanicSink {
            written: written.clone(),
            calls: calls.clone(),
            panic_on_call: 2,
            max_per_write: 5,
        };

        let res = panic::catch_unwind(AssertUnwindSafe(move || {
            let mut bw = BufWriter::with_capacity(8, sink);
            bw.write_all(b"ABCDEFGH").unwrap(); // fills 8-byte buffer
            bw.write_all(b"IJ").unwrap(); // flushes buffer: call 1 writes "ABCDE", call 2 panics
        }));
        assert!(res.is_err());
        assert_eq!(
            *written.borrow(),
            b"ABCDE",
            "implicit flush panic must not duplicate already-written bytes in Drop"
        );
        assert_eq!(*calls.borrow(), 2);
    }

    // Case 3: Non-panic `Interrupted` + `WouldBlock` error handling must preserve exact byte stream.
    #[derive(Debug)]
    struct FlakySink {
        written: Vec<u8>,
        step: usize,
    }
    impl Write for FlakySink {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.step += 1;
            match self.step {
                1 => Err(io::Error::new(io::ErrorKind::Interrupted, "retry")),
                2 => {
                    let n = buf.len().min(3);
                    self.written.extend_from_slice(&buf[..n]);
                    Ok(n)
                }
                3 => Err(io::Error::new(io::ErrorKind::WouldBlock, "later")),
                _ => {
                    self.written.extend_from_slice(buf);
                    Ok(buf.len())
                }
            }
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    let mut bw = BufWriter::with_capacity(
        16,
        FlakySink {
            written: Vec::new(),
            step: 0,
        },
    );
    bw.write_all(b"hello world").unwrap();
    let err = bw.flush().unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::WouldBlock);
    assert_eq!(bw.get_ref().written, b"hel");
    assert_eq!(bw.buffer(), b"lo world");
    bw.flush().unwrap();
    let sink = bw.into_inner().unwrap();
    assert_eq!(sink.written, b"hello world");
}
