//! Checked JavaScript property names and object-literal property keys.
//!
//! In JavaScript, writing `obj.__proto__ = value` or `obj["__proto__"] = value` invokes
//! `Object.prototype.__proto__`'s setter instead of creating or updating an own data property,
//! and an object literal `{ __proto__: value }` or `{ "__proto__": value }` sets the object's
//! `[[Prototype]]` instead of defining an own property (only `{ ["__proto__"]: value }` creates
//! an own data property).
//!
//! Splitting property spellings into [`PropName`] (guaranteed never to be `"__proto__"`) and
//! [`PropKey`] (`Plain(PropName)` vs `Proto`) makes accidental `__proto__` writes or uncomputed
//! object-literal keys unrepresentable by construction.

use std::borrow::Borrow;
use std::cmp::Ordering;
use std::fmt;
use std::hash::{Hash, Hasher};

/// The reserved prototype accessor property name in JavaScript.
pub const PROTO_KEY: &str = "__proto__";

/// A JavaScript property name guaranteed never to equal `"__proto__"`.
///
/// Any other UTF-8 string — including plain identifiers (`"buf"`, `"$b"`), reserved words
/// (`"class"`), strings with spaces or hyphens (`"data-testid"`), numeric strings (`"0"`), and
/// the empty string (`""`) — is a valid own property name in JavaScript and accepted by
/// [`PropName::try_new`] and [`PropName::from_str_checked`].
///
/// The inner `String` is private so `"__proto__"` cannot be forged bypassing checked construction:
///
/// ```compile_fail
/// use mires_jsast::jsast::PropName;
///
/// fn forge_proto() -> PropName {
///     PropName("__proto__".to_owned())
/// }
/// ```
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct PropName(String);

impl PropName {
    /// Constructs a [`PropName`] if `name` is not `"__proto__"`.
    #[must_use]
    pub fn try_new(name: impl Into<String>) -> Option<Self> {
        let name = name.into();
        if name == PROTO_KEY {
            None
        } else {
            Some(Self(name))
        }
    }

    /// Checks `name != "__proto__"` before allocating a [`PropName`].
    #[must_use]
    pub fn from_str_checked(name: &str) -> Option<Self> {
        if name == PROTO_KEY {
            None
        } else {
            Some(Self(name.to_owned()))
        }
    }

    /// Constructs a [`PropName`] from a compile-time-known non-`"__proto__"` key such as `"buf"`
    /// or `"$b"`.
    ///
    /// # Panics
    ///
    /// Panics if `name == "__proto__"`.
    #[track_caller]
    #[must_use]
    pub fn from_static(name: &'static str) -> Self {
        assert!(
            name != PROTO_KEY,
            "PropName::from_static called with forbidden key \"{PROTO_KEY}\""
        );
        Self(name.to_owned())
    }

    /// Borrows the underlying property name string.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Consumes this [`PropName`] and returns its inner [`String`].
    #[must_use]
    pub fn into_string(self) -> String {
        self.0
    }
}

impl fmt::Display for PropName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl AsRef<str> for PropName {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl Borrow<str> for PropName {
    fn borrow(&self) -> &str {
        &self.0
    }
}

impl PartialEq<str> for PropName {
    fn eq(&self, other: &str) -> bool {
        self.0 == other
    }
}

impl PartialEq<&str> for PropName {
    fn eq(&self, other: &&str) -> bool {
        self.0 == *other
    }
}

impl PartialEq<String> for PropName {
    fn eq(&self, other: &String) -> bool {
        self.0 == *other
    }
}

impl From<PropName> for String {
    fn from(name: PropName) -> Self {
        name.0
    }
}

/// An object-literal property key, separating ordinary own-property names from `"__proto__"`.
///
/// Object literals must print [`PropKey::Proto`] using computed property syntax (`["__proto__"]`)
/// so JavaScript defines an own data property rather than mutating `[[Prototype]]`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PropKey {
    /// Any property key other than `"__proto__"`.
    Plain(PropName),
    /// The `"__proto__"` key, which requires computed-property emission in object literals.
    Proto,
}

// `Ord`, `PartialOrd`, and `Hash` delegate to `as_str()` so they agree with `Borrow<str>` for
// `BTreeMap`/`BTreeSet` lookup by `&str`.
impl Ord for PropKey {
    fn cmp(&self, other: &Self) -> Ordering {
        self.as_str().cmp(other.as_str())
    }
}

impl PartialOrd for PropKey {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Hash for PropKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.as_str().hash(state);
    }
}

impl PropKey {
    /// Classifies any raw JavaScript property key string into [`PropKey::Proto`] or
    /// [`PropKey::Plain`].
    #[must_use]
    pub fn from_raw(raw: impl Into<String>) -> Self {
        match PropName::try_new(raw) {
            Some(name) => Self::Plain(name),
            None => Self::Proto,
        }
    }

    /// Borrows the property key's raw string spelling (`"__proto__"` for [`PropKey::Proto`]).
    #[must_use]
    pub fn as_str(&self) -> &str {
        match self {
            Self::Plain(name) => name.as_str(),
            Self::Proto => PROTO_KEY,
        }
    }

    /// Returns `true` if this key is [`PropKey::Proto`].
    #[must_use]
    pub const fn is_proto(&self) -> bool {
        matches!(self, Self::Proto)
    }

    /// Borrows the inner [`PropName`] when this key is [`PropKey::Plain`].
    #[must_use]
    pub const fn as_plain(&self) -> Option<&PropName> {
        match self {
            Self::Plain(name) => Some(name),
            Self::Proto => None,
        }
    }

    /// Consumes this [`PropKey`] and returns its string spelling.
    #[must_use]
    pub fn into_string(self) -> String {
        match self {
            Self::Plain(name) => name.into_string(),
            Self::Proto => PROTO_KEY.to_owned(),
        }
    }
}

impl fmt::Display for PropKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl AsRef<str> for PropKey {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl Borrow<str> for PropKey {
    fn borrow(&self) -> &str {
        self.as_str()
    }
}

impl PartialEq<str> for PropKey {
    fn eq(&self, other: &str) -> bool {
        self.as_str() == other
    }
}

impl PartialEq<&str> for PropKey {
    fn eq(&self, other: &&str) -> bool {
        self.as_str() == *other
    }
}

impl From<PropName> for PropKey {
    fn from(name: PropName) -> Self {
        Self::Plain(name)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use super::{PropKey, PropName, PROTO_KEY};

    #[test]
    fn prop_name_rejects_proto_and_accepts_all_other_js_property_names() {
        assert_eq!(PropName::try_new("__proto__"), None);
        assert_eq!(PropName::try_new(String::from("__proto__")), None);
        assert_eq!(PropName::from_str_checked("__proto__"), None);

        for valid in [
            "",
            "x",
            "$b",
            "_0",
            "0",
            "class",
            "default",
            "data-testid",
            "my field",
            "caf\u{e9}",
            "__proto",
            "__proto___",
            "__PROTO__",
        ] {
            let from_try = PropName::try_new(valid).expect("valid property name");
            let from_str = PropName::from_str_checked(valid).expect("valid property name");
            assert_eq!(from_try, from_str);
            assert_eq!(from_try.as_str(), valid);
            assert_eq!(from_try.as_ref(), valid);
            assert_eq!(from_try.to_string(), valid);
            assert_eq!(from_try, valid);
            assert_eq!(from_try, valid.to_owned());
            assert_eq!(from_try.into_string(), valid);
        }
    }

    #[test]
    fn prop_name_from_static_accepts_known_good_keys() {
        let buf = PropName::from_static("$b");
        assert_eq!(buf.as_str(), "$b");
        assert_eq!(PropName::from_static("").as_str(), "");
    }

    #[test]
    #[should_panic(expected = "__proto__")]
    fn prop_name_from_static_panics_on_proto() {
        let _ = PropName::from_static("__proto__");
    }

    #[test]
    fn prop_key_classifies_proto_and_plain_keys_totally() {
        let proto = PropKey::from_raw("__proto__");
        assert_eq!(proto, PropKey::Proto);
        assert!(proto.is_proto());
        assert_eq!(proto.as_plain(), None);
        assert_eq!(proto.as_str(), PROTO_KEY);
        assert_eq!(proto.as_ref(), PROTO_KEY);
        assert_eq!(proto.to_string(), PROTO_KEY);
        assert_eq!(proto, "__proto__");
        assert_eq!(proto.into_string(), "__proto__");

        for raw in ["", "a", "$o", "class", "data-testid", "0", "caf\u{e9}"] {
            let key = PropKey::from_raw(raw);
            assert!(!key.is_proto());
            let plain = key.as_plain().expect("plain property key");
            assert_eq!(plain.as_str(), raw);
            assert_eq!(key.as_str(), raw);
            assert_eq!(key.to_string(), raw);
            assert_eq!(key, raw);
            assert_eq!(PropKey::from(plain.clone()), key);
        }
    }

    #[test]
    fn prop_name_and_prop_key_support_deterministic_ordering_and_lookup() {
        let mut names = BTreeSet::new();
        names.insert(PropName::from_static("z"));
        names.insert(PropName::from_static("a"));
        names.insert(PropName::from_static(""));
        let ordered: Vec<&str> = names.iter().map(PropName::as_str).collect();
        assert_eq!(ordered, ["", "a", "z"]);
        assert!(names.contains("a"));
        assert!(!names.contains("__proto__"));

        let mut map = BTreeMap::new();
        map.insert(PropKey::from_raw("__proto__"), 1);
        map.insert(PropKey::from_raw("alpha"), 2);
        map.insert(PropKey::from_raw(""), 3);
        map.insert(PropKey::from_raw("Z"), 4);
        assert_eq!(map.get("__proto__"), Some(&1));
        assert_eq!(map.get("alpha"), Some(&2));
        assert_eq!(map.get(""), Some(&3));
        assert_eq!(map.get("Z"), Some(&4));
        let keys: Vec<&str> = map.keys().map(PropKey::as_str).collect();
        assert_eq!(keys, ["", "Z", "__proto__", "alpha"]);
    }
}
