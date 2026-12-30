//! Names a `\p{..}` escape accepts, by edition.

use std::sync::LazyLock;

use crate::unicode_tables;
use crate::words::WordSet;

/// The names that each edition added.
type Editions = Vec<(u32, WordSet)>;

static GENERAL_CATEGORIES: LazyLock<WordSet> =
    LazyLock::new(|| word_set(unicode_tables::GENERAL_CATEGORIES));
static PROPERTIES_OF_STRINGS: LazyLock<WordSet> =
    LazyLock::new(|| word_set(unicode_tables::PROPERTIES_OF_STRINGS));
static BINARY_PROPERTIES: LazyLock<Editions> =
    LazyLock::new(|| editions(unicode_tables::BINARY_PROPERTIES));
static SCRIPTS: LazyLock<Editions> = LazyLock::new(|| editions(unicode_tables::SCRIPTS));

fn word_set(words: &[&'static str]) -> WordSet {
    words.iter().copied().collect()
}

fn editions(added: &[(u32, &[&'static str])]) -> Editions {
    added
        .iter()
        .map(|&(ecma_version, names)| (ecma_version, word_set(names)))
        .collect()
}

/// Whether an edition up to `ecma_version` added the name.
fn is_known(name: &str, editions: &Editions, ecma_version: u32) -> bool {
    editions
        .iter()
        .any(|(added_in, names)| *added_in <= ecma_version && names.contains(name))
}

pub fn is_binary_property(name: &str, ecma_version: u32) -> bool {
    is_known(name, &BINARY_PROPERTIES, ecma_version) || GENERAL_CATEGORIES.contains(name)
}

pub fn is_property_of_strings(name: &str, ecma_version: u32) -> bool {
    ecma_version >= 14 && PROPERTIES_OF_STRINGS.contains(name)
}

/// Whether `value` belongs to the property `name`, or `None` if there is no such property.
pub fn is_property_value(name: &str, value: &str, ecma_version: u32) -> Option<bool> {
    match name {
        "General_Category" | "gc" => Some(GENERAL_CATEGORIES.contains(value)),
        "Script" | "sc" | "Script_Extensions" | "scx" => {
            Some(is_known(value, &SCRIPTS, ecma_version))
        }
        _ => None,
    }
}
