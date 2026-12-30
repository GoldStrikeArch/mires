// Words that cannot name a variable although they are no keywords of the edition.

class ReservedWords {
  ReservedWords(int ecmaVersion, {required bool inModule})
    : _sloppy = {
        // acorn allows reserved words in ES3 unless it is told otherwise.
        if (ecmaVersion == 5) ...{'class', 'enum', 'extends', 'super', 'const', 'export', 'import'},
        if (ecmaVersion >= 6) 'enum',
        if (inModule && ecmaVersion >= 5) 'await',
      };

  final Set<String> _sloppy;

  late final _strict = {
    ..._sloppy,
    ...{'implements', 'interface', 'let', 'package', 'private', 'protected', 'public', 'static', 'yield'},
  };

  late final _strictBind = {..._strict, 'eval', 'arguments'};

  bool contains(String name, {required bool strict}) => (strict ? _strict : _sloppy).contains(name);

  /// Whether strict mode forbids binding or assigning to the name.
  bool forbidsStrictBinding(String name) => _strictBind.contains(name);
}
