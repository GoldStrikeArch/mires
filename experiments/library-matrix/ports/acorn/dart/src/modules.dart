// Import and export declarations.

import 'ast.dart';
import 'classes.dart';
import 'declarations.dart';
import 'expressions.dart';
import 'functions.dart';
import 'parser.dart';
import 'patterns.dart';
import 'scopes.dart';
import 'statements.dart';
import 'subscripts.dart';
import 'tokenizer.dart';
import 'tokens.dart';

final _loneSurrogate = RegExp(r'[\uD800-\uDFFF]', unicode: true);

/// The name of an `import` or `export` specifier, or of an attribute.
String _specifierName(Node node) => switch (node) {
  Identifier(:final name) => name,
  Literal(value: StringValue(:final value)) => value,
  _ => throw StateError('a specifier is an identifier or a string'),
};

extension Modules on Parser {
  // Exports

  Node parseExport(int start, Position? startLoc, Set<String> exports) {
    next();
    if (eat(Token.star)) return _parseExportAllDeclaration(start, startLoc, exports);
    if (eat(Token.default_)) {
      _checkExport(exports, 'default', lastTokStart);
      return finishNode(ExportDefaultDeclaration(_parseExportDefaultDeclaration()), start, startLoc);
    }
    if (_shouldParseExportStatement) {
      final declaration = parseStatement(StatementContext.block);
      switch (declaration) {
        case VariableDeclaration(:final declarations):
          for (final VariableDeclarator(:id) in declarations) {
            _checkPatternExport(exports, id);
          }
        case FunctionDeclaration(:final id?) || ClassDeclaration(:final id?):
          _checkExport(exports, id.name, id.start);
        default:
      }
      return finishNode(ExportNamedDeclaration(declaration, const [], null, const []), start, startLoc);
    }
    final specifiers = _parseBracedList(() => _parseExportSpecifier(exports));
    Node? source;
    var attributes = const <Node>[];
    if (eatContextual('from')) {
      source = _parseModuleSource();
      if (ecmaVersion >= 16) attributes = _parseWithClause();
    } else {
      for (final ExportSpecifier(:local) in specifiers) {
        if (local is! Identifier) {
          raise(local.start, 'A string literal cannot be used as an exported binding without `from`.');
        }
        checkUnreserved(local);
        checkLocalExport(local);
      }
    }
    semicolon();
    return finishNode(ExportNamedDeclaration(null, specifiers, source, attributes), start, startLoc);
  }

  Node _parseExportAllDeclaration(int start, Position? startLoc, Set<String> exports) {
    Node? exported;
    if (ecmaVersion >= 11 && eatContextual('as')) {
      exported = _parseModuleExportName();
      _checkExport(exports, _specifierName(exported), lastTokStart);
    }
    expectContextual('from');
    final source = _parseModuleSource();
    final attributes = ecmaVersion >= 16 ? _parseWithClause() : const <Node>[];
    semicolon();
    return finishNode(ExportAllDeclaration(exported, source, attributes), start, startLoc);
  }

  Node _parseModuleSource() => type == Token.string ? parseLiteral() : unexpected();

  bool get _shouldParseExportStatement =>
      type == Token.var_ ||
      type == Token.const_ ||
      type == Token.class_ ||
      type == Token.function_ ||
      isLet() ||
      isAsyncFunction;

  Node _parseExportDefaultDeclaration() {
    final start = this.start;
    final startLoc = this.startLoc;
    final isAsync = isAsyncFunction;
    if (type == Token.function_ || isAsync) {
      next();
      if (isAsync) next();
      return parseFunction(start, startLoc, FunctionKind.exportDefault, isAsync: isAsync);
    }
    if (type == Token.class_) return parseClassDeclaration(start, startLoc, nullableId: true);
    final declaration = parseMaybeAssign();
    semicolon();
    return declaration;
  }

  void _checkExport(Set<String> exports, String name, int pos) {
    if (!exports.add(name)) raise(pos, "Duplicate export '$name'");
  }

  void _checkPatternExport(Set<String> exports, Node? pattern) {
    switch (pattern) {
      case Identifier(:final name, :final start):
        _checkExport(exports, name, start);
      case ObjectPattern(:final properties):
        for (final property in properties) {
          _checkPatternExport(exports, property);
        }
      case ArrayPattern(:final elements):
        for (final element in elements) {
          _checkPatternExport(exports, element);
        }
      case Property(value: final target) ||
          AssignmentPattern(left: final target) ||
          RestElement(argument: final target):
        _checkPatternExport(exports, target);
      default:
    }
  }

  ExportSpecifier _parseExportSpecifier(Set<String> exports) {
    final start = this.start;
    final startLoc = this.startLoc;
    final local = _parseModuleExportName();
    final exported = eatContextual('as') ? _parseModuleExportName() : local;
    _checkExport(exports, _specifierName(exported), exported.start);
    return finishNode(ExportSpecifier(local, exported), start, startLoc);
  }

  /// Parses `{ item, item }` with an optional trailing comma.
  List<T> _parseBracedList<T extends Node>(T Function() parseItem) {
    final nodes = <T>[];
    expect(Token.braceL);
    while (!eat(Token.braceR)) {
      if (nodes.isNotEmpty) {
        expect(Token.comma);
        if (afterTrailingComma(Token.braceR)) break;
      }
      nodes.add(parseItem());
    }
    return nodes;
  }

  // Imports

  Node parseImport(int start, Position? startLoc) {
    next();
    var specifiers = const <Node>[];
    if (type != Token.string) {
      specifiers = _parseImportSpecifiers();
      expectContextual('from');
    }
    final source = _parseModuleSource();
    final attributes = ecmaVersion >= 16 ? _parseWithClause() : const <Node>[];
    semicolon();
    return finishNode(ImportDeclaration(specifiers, source, attributes), start, startLoc);
  }

  List<Node> _parseImportSpecifiers() {
    final nodes = <Node>[];
    if (type == Token.name_) {
      nodes.add(_parseImportDefaultSpecifier());
      if (!eat(Token.comma)) return nodes;
    }
    if (type == Token.star) return nodes..add(_parseImportNamespaceSpecifier());
    return nodes..addAll(_parseBracedList(_parseImportSpecifier));
  }

  Node _parseImportDefaultSpecifier() {
    final start = this.start;
    final startLoc = this.startLoc;
    final local = parseIdent(liberal: false);
    checkLValSimple(local, Binding.lexical);
    return finishNode(ImportDefaultSpecifier(local), start, startLoc);
  }

  Node _parseImportNamespaceSpecifier() {
    final start = this.start;
    final startLoc = this.startLoc;
    next();
    expectContextual('as');
    final local = parseIdent(liberal: false);
    checkLValSimple(local, Binding.lexical);
    return finishNode(ImportNamespaceSpecifier(local), start, startLoc);
  }

  Node _parseImportSpecifier() {
    final start = this.start;
    final startLoc = this.startLoc;
    final imported = _parseModuleExportName();
    var local = imported;
    if (eatContextual('as')) {
      local = parseIdent(liberal: false);
    } else {
      checkUnreserved(imported);
    }
    checkLValSimple(local, Binding.lexical);
    return finishNode(ImportSpecifier(imported, local), start, startLoc);
  }

  /// Parses `with { type: "json" }`, if it is there.
  List<Node> _parseWithClause() {
    if (!eat(Token.with_)) return const [];
    final attributeKeys = <String>{};
    return _parseBracedList(() {
      final attribute = _parseImportAttribute();
      final name = _specifierName(attribute.key);
      if (!attributeKeys.add(name)) raise(attribute.key.start, "Duplicate attribute key '$name'");
      return attribute;
    });
  }

  ImportAttribute _parseImportAttribute() {
    final start = this.start;
    final startLoc = this.startLoc;
    final key = type == Token.string ? parseLiteral() : parseIdent();
    expect(Token.colon);
    final value = _parseModuleSource();
    return finishNode(ImportAttribute(key, value), start, startLoc);
  }

  Node _parseModuleExportName() {
    if (ecmaVersion < 13 || type != Token.string) return parseIdent();
    final literal = parseLiteral();
    if (_loneSurrogate.hasMatch(_specifierName(literal))) {
      raise(literal.start, 'An export name cannot include a lone surrogate.');
    }
    return literal;
  }
}
