// Scopes: the names they declare, and what the scope around the current position permits.

import 'ast.dart';
import 'parser.dart';

const scopeTop = 1;
const scopeFunction = 2;
const scopeAsync = 4;
const scopeGenerator = 8;
const scopeArrow = 16;
const scopeSimpleCatch = 32;
const scopeSuper = 64;
const scopeDirectSuper = 128;
const scopeClassStaticBlock = 256;
const scopeClassFieldInit = 512;
const scopeSwitch = 1024;
const _scopeVar = scopeTop | scopeFunction | scopeClassStaticBlock;

int functionFlags({required bool isAsync, bool isGenerator = false}) =>
    scopeFunction | (isAsync ? scopeAsync : 0) | (isGenerator ? scopeGenerator : 0);

/// How a name is bound. [outside] is a function's name as seen inside the function, which declares
/// nothing.
enum Binding { var_, lexical, function, simpleCatch, outside }

class Scope {
  Scope(this._flags);

  final int _flags;
  final variables = <String>[];
  final lexical = <String>[];
  final functions = <String>[];

  bool has(int flags) => _flags & flags != 0;
}

/// A getter and a setter may share a private name if both or neither are static.
enum PrivateElement { getter, setter, staticGetter, staticSetter, other }

/// The private names a class body declares, and those it uses.
class PrivateNames {
  final declared = <String, PrivateElement>{};
  final used = <PrivateIdentifier>[];
}

extension Scopes on Parser {
  void enterScope(int flags) => scopeStack.add(Scope(flags));

  void exitScope() => scopeStack.removeLast();

  Scope get currentScope => scopeStack.last;

  /// The scope `var` declarations and `await` belong to.
  Scope get _currentVarScope => scopeStack.lastWhere((scope) => scope.has(_scopeVar | scopeClassFieldInit));

  /// The scope `this` and `super` refer to.
  Scope get _currentThisScope =>
      scopeStack.lastWhere((scope) => scope.has(_scopeVar | scopeClassFieldInit) && !scope.has(scopeArrow));

  bool get inFunction => _currentVarScope.has(scopeFunction);

  bool get inGenerator => _currentVarScope.has(scopeGenerator);

  bool get inAsync => _currentVarScope.has(scopeAsync);

  bool get inClassStaticBlock => _currentVarScope.has(scopeClassStaticBlock);

  bool get inClassFieldInit => !_currentThisScope.has(_scopeVar);

  bool get canAwait {
    for (final scope in scopeStack.reversed) {
      if (scope.has(scopeClassStaticBlock | scopeClassFieldInit)) return false;
      if (scope.has(scopeFunction)) return scope.has(scopeAsync);
    }
    return inModule && ecmaVersion >= 13;
  }

  bool get allowSuper => _currentThisScope.has(scopeSuper);

  bool get allowDirectSuper => _currentThisScope.has(scopeDirectSuper);

  bool get allowNewDotTarget => scopeStack.any(
    (scope) =>
        scope.has(scopeClassStaticBlock | scopeClassFieldInit) || scope.has(scopeFunction) && !scope.has(scopeArrow),
  );

  bool get allowUsing => !currentScope.has(scopeSwitch) && (inModule || !currentScope.has(scopeTop));

  bool _treatFunctionsAsVarInScope(Scope scope) => scope.has(scopeFunction) || !inModule && scope.has(scopeTop);

  /// How a strict, async or generator function declaration binds its name.
  Binding get strictFunctionBinding => _treatFunctionsAsVarInScope(currentScope) ? Binding.var_ : Binding.lexical;

  void declareName(String name, Binding binding, int pos) {
    final bool redeclared;
    switch (binding) {
      case Binding.lexical:
        redeclared = _declareLexical(name);
      case Binding.simpleCatch:
        currentScope.lexical.add(name);
        redeclared = false;
      case Binding.function:
        redeclared = _declareFunction(name);
      case Binding.var_:
        redeclared = _declareVar(name);
      case Binding.outside:
        redeclared = false;
    }
    if (redeclared) raise(pos, "Identifier '$name' has already been declared");
  }

  bool _declareLexical(String name) {
    final scope = currentScope;
    final redeclared = scope.lexical.contains(name) || scope.functions.contains(name) || scope.variables.contains(name);
    scope.lexical.add(name);
    if (inModule && scope.has(scopeTop)) undefinedExports.remove(name);
    return redeclared;
  }

  bool _declareFunction(String name) {
    final scope = currentScope;
    final redeclared =
        scope.lexical.contains(name) || !_treatFunctionsAsVarInScope(scope) && scope.variables.contains(name);
    scope.functions.add(name);
    return redeclared;
  }

  /// Declares the name in every scope up to the function's.
  bool _declareVar(String name) {
    for (final scope in scopeStack.reversed) {
      final isCatchParam = scope.has(scopeSimpleCatch) && scope.lexical[0] == name;
      if (scope.lexical.contains(name) && !isCatchParam ||
          !_treatFunctionsAsVarInScope(scope) && scope.functions.contains(name)) {
        return true;
      }
      scope.variables.add(name);
      if (inModule && scope.has(scopeTop)) undefinedExports.remove(name);
      if (scope.has(_scopeVar)) break;
    }
    return false;
  }

  /// Notes an export of a name that the module has not declared so far.
  void checkLocalExport(Identifier id) {
    final top = scopeStack.first;
    if (!top.lexical.contains(id.name) && !top.variables.contains(id.name)) undefinedExports[id.name] = id.start;
  }
}
