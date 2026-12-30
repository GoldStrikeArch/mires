//! Zod's `handleIntersectionResults` and `mergeValues`.

use mires::JsValue;

use crate::host::{self, Text};
use crate::issue::{Details, Issue, PathKey, Payload};
use crate::ordered::OrderMap;

enum Side {
    Left,
    Right,
}

/// Which sides rejected a key. It counts as rejected only when both did.
#[derive(Default)]
struct Rejected {
    left: bool,
    right: bool,
}

struct KeyRejections {
    keys: OrderMap<Text, Rejected>,
    unrecognized: Option<(Issue, Vec<Text>)>,
    invalid: OrderMap<Text, Issue>,
}

impl KeyRejections {
    /// Takes the issue if it rejects keys, and gives it back otherwise.
    fn collect(&mut self, issue: Issue, side: &Side) -> Option<Issue> {
        let path = issue.path.as_deref().unwrap_or_default();
        let keys = match (&issue.details, path) {
            (Details::UnrecognizedKeys { keys }, []) => {
                let keys = keys.clone();
                self.unrecognized
                    .get_or_insert_with(|| (issue, keys.clone()));
                keys
            }
            (Details::InvalidKey { .. }, [key]) => {
                let key = match *key {
                    PathKey::Name(name) => name,
                    PathKey::Number(number) => host::number_text(number),
                };
                self.invalid.entry(key, || issue);
                vec![key]
            }
            _ => return Some(issue),
        };
        for key in keys {
            let rejected = self.keys.entry(key, Rejected::default);
            match side {
                Side::Left => rejected.left = true,
                Side::Right => rejected.right = true,
            }
        }
        None
    }
}

pub fn merge_intersection(mut result: Payload, left: Payload, right: Payload) -> Payload {
    let mut rejections = KeyRejections {
        keys: OrderMap::new(),
        unrecognized: None,
        invalid: OrderMap::new(),
    };
    for (issues, side) in [(left.issues, Side::Left), (right.issues, Side::Right)] {
        for issue in issues {
            result.issues.extend(rejections.collect(issue, &side));
        }
    }
    let both: Vec<_> = rejections
        .keys
        .iter()
        .filter(|(_, rejected)| rejected.left && rejected.right)
        .map(|(key, _)| key)
        .collect();
    if !both.is_empty() {
        let mut aggregated = Vec::new();
        if let Some((issue, known)) = rejections.unrecognized {
            aggregated.extend(both.iter().copied().filter(|key| known.contains(key)));
            if !aggregated.is_empty() {
                result.issues.push(Issue {
                    details: Details::UnrecognizedKeys {
                        keys: aggregated.clone(),
                    },
                    ..issue
                });
            }
        }
        for key in both {
            if !aggregated.contains(&key) {
                result.issues.extend(rejections.invalid.get(key).cloned());
            }
        }
    }
    match merge_values(left.value, right.value) {
        Ok(merged) => result.value = merged,
        Err(path) => assert!(
            result.is_aborted(0),
            "Unmergable intersection. Error path: {}",
            path_text(&path)
        ),
    }
    result
}

/// The merged value, or the path at which the two sides differ.
fn merge_values(a: JsValue, b: JsValue) -> Result<JsValue, Vec<PathKey>> {
    if a.strictly_equals(b) {
        return Ok(a);
    }
    if host::is_plain_object(a) && host::is_plain_object(b) {
        return merge_objects(a, b);
    }
    if !host::is_array(a) || !host::is_array(b) || host::length(a) != host::length(b) {
        return Err(Vec::new());
    }
    let merged = host::new_array(0);
    for (index, (a, b)) in host::elements(a).zip(host::elements(b)).enumerate() {
        host::push(
            merged,
            merge_values(a, b).map_err(|path| prefixed(PathKey::Number(index as f64), path))?,
        );
    }
    Ok(merged)
}

fn merge_objects(a: JsValue, b: JsValue) -> Result<JsValue, Vec<PathKey>> {
    let names = |object| {
        host::elements(host::keys(object))
            .map(host::text)
            .filter(|key| *key != "__proto__")
    };
    let b_keys: Vec<_> = names(b).collect();
    let shared: Vec<_> = names(a).filter(|key| b_keys.contains(key)).collect();
    let merged = host::new_object();
    for object in [a, b] {
        for key in names(object) {
            host::set(merged, key, host::get(object, key));
        }
    }
    for key in shared {
        let value = merge_values(host::get(a, key), host::get(b, key))
            .map_err(|path| prefixed(PathKey::Name(key), path))?;
        host::set(merged, key, value);
    }
    Ok(merged)
}

fn prefixed(key: PathKey, mut path: Vec<PathKey>) -> Vec<PathKey> {
    path.insert(0, key);
    path
}

fn path_text(path: &[PathKey]) -> Text {
    let array = host::new_array(0);
    for key in path {
        host::push(array, key.value());
    }
    host::stringify(array)
}
