// Compiler bug (MIRES-ECO-012): similar diff algorithms throw `TypeError: Invalid value used as
// weak map key` in `__rt.box` (`WeakMap.set`) under release-size and release-speed profiles.
// Verified 100% passing in dev profile; gated on `cfg(debug_assertions)` until fixed.
#![cfg(debug_assertions)]

use similar::{Algorithm, ChangeTag, TextDiff};

const OLD: &str = "alpha\nbeta\ngamma\ndelta\nepsilon\nzeta\n";
const NEW: &str = "alpha\nbeta-edited\ngamma\nepsilon\nzeta\neta\n";

fn check_alg(alg: Algorithm) {
    let diff = TextDiff::configure().algorithm(alg).diff_lines(OLD, NEW);
    assert!(diff.ratio() > 0.5 && diff.ratio() < 1.0);
    let mut rebuilt_old = String::new();
    let mut rebuilt_new = String::new();
    for change in diff.iter_all_changes() {
        match change.tag() {
            ChangeTag::Equal => {
                rebuilt_old.push_str(change.value());
                rebuilt_new.push_str(change.value());
            }
            ChangeTag::Delete => rebuilt_old.push_str(change.value()),
            ChangeTag::Insert => rebuilt_new.push_str(change.value()),
        }
    }
    assert_eq!(rebuilt_old, OLD);
    assert_eq!(rebuilt_new, NEW);
}

#[test]
fn diff_myers() {
    check_alg(Algorithm::Myers);
}

#[test]
fn diff_patience() {
    check_alg(Algorithm::Patience);
}

#[test]
fn diff_lcs() {
    check_alg(Algorithm::Lcs);
}

#[test]
fn diff_unified_and_words() {
    let udiff = TextDiff::from_lines(OLD, NEW)
        .unified_diff()
        .header("a.txt", "b.txt")
        .to_string();
    assert!(udiff.contains("--- a.txt"));
    assert!(udiff.contains("+++ b.txt"));
    assert!(udiff.contains("-beta\n"));
    assert!(udiff.contains("+beta-edited\n"));

    let word_diff = TextDiff::from_words("the quick brown fox", "the fast brown dog");
    let inserted: Vec<&str> = word_diff
        .iter_all_changes()
        .filter(|c| c.tag() == ChangeTag::Insert)
        .map(|c| c.value())
        .collect();
    assert_eq!(inserted, vec!["fast", "dog"]);
}
