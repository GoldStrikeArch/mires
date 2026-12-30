// Names a `\p{..}` escape accepts, by edition.

import 'unicode_tables.dart';

Set<String> _words(String text) => text.split(' ').toSet();

Map<int, Set<String>> _editions(Map<int, String> added) =>
    added.map((ecmaVersion, names) => MapEntry(ecmaVersion, _words(names)));

final _generalCategories = _words(generalCategories);
final _binary = _editions(binaryProperties);
final _ofStrings = _words(propertiesOfStrings);
final _scripts = _editions(scripts);

/// Whether an edition up to [ecmaVersion] added the name.
bool _contains(Map<int, Set<String>> added, String name, int ecmaVersion) =>
    added.entries.any((entry) => entry.key <= ecmaVersion && entry.value.contains(name));

bool isBinaryProperty(String name, int ecmaVersion) =>
    _contains(_binary, name, ecmaVersion) || _generalCategories.contains(name);

bool isPropertyOfStrings(String name, int ecmaVersion) => ecmaVersion >= 14 && _ofStrings.contains(name);

/// Whether [value] belongs to the property [name], or null if there is no such property.
bool? isPropertyValue(String name, String value, int ecmaVersion) => switch (name) {
  'General_Category' || 'gc' => _generalCategories.contains(value),
  'Script' || 'sc' || 'Script_Extensions' || 'scx' => _contains(_scripts, value, ecmaVersion),
  _ => null,
};
