// Scopes: the names they declare, and what the scope around the current position permits.

package acorn

import scala.collection.mutable
import scala.collection.mutable.ArrayBuffer

/** How a name is bound. Outside is a function's name as seen inside the function, which declares nothing. */
enum Binding:
  case Var, Lexical, Function, SimpleCatch, Outside

final class Scope(private val flags: Int):
  val variables: ArrayBuffer[String] = ArrayBuffer.empty
  val lexical: ArrayBuffer[String] = ArrayBuffer.empty
  val functions: ArrayBuffer[String] = ArrayBuffer.empty

  def has(flags: Int): Boolean = (this.flags & flags) != 0

object Scope:
  final val Top = 1
  final val Function = 2
  final val Async = 4
  final val Generator = 8
  final val Arrow = 16
  final val SimpleCatch = 32
  final val Super = 64
  final val DirectSuper = 128
  final val ClassStaticBlock = 256
  final val ClassFieldInit = 512
  final val Switch = 1024
  final val Var = Top | Function | ClassStaticBlock

  def functionFlags(isAsync: Boolean, isGenerator: Boolean): Int =
    Function | (if isAsync then Async else 0) | (if isGenerator then Generator else 0)

/** A getter and a setter may share a private name if both or neither are static. */
enum PrivateElement:
  case Getter(isStatic: Boolean)
  case Setter(isStatic: Boolean)
  case Other

/** The private names a class body declares, and those it uses. */
final class PrivateNames:
  val declared: mutable.Map[String, PrivateElement] = mutable.HashMap.empty
  val used: ArrayBuffer[PrivateIdentifier] = ArrayBuffer.empty

trait Scopes:
  self: Parser =>

  import options.{ecmaVersion, inModule}

  def enterScope(flags: Int): Unit = scopeStack += Scope(flags)

  def exitScope(): Unit = scopeStack.dropRightInPlace(1)

  def currentScope: Scope = scopeStack(scopeStack.length - 1)

  /** The scope `var` declarations and `await` belong to. */
  private def currentVarScope: Scope =
    var i = scopeStack.length - 1
    while !scopeStack(i).has(Scope.Var | Scope.ClassFieldInit) do i -= 1
    scopeStack(i)

  /** The scope `this` and `super` refer to. */
  private def currentThisScope: Scope =
    var i = scopeStack.length - 1
    while !scopeStack(i).has(Scope.Var | Scope.ClassFieldInit) || scopeStack(i).has(Scope.Arrow) do i -= 1
    scopeStack(i)

  def inFunction: Boolean = currentVarScope.has(Scope.Function)

  def inGenerator: Boolean = currentVarScope.has(Scope.Generator)

  def inAsync: Boolean = currentVarScope.has(Scope.Async)

  def inClassStaticBlock: Boolean = currentVarScope.has(Scope.ClassStaticBlock)

  def inClassFieldInit: Boolean = !currentThisScope.has(Scope.Var)

  def canAwait: Boolean =
    scopeStack.reverseIterator.find(_.has(Scope.ClassStaticBlock | Scope.ClassFieldInit | Scope.Function)) match
      case None => inModule && ecmaVersion >= 13
      case Some(scope) => !scope.has(Scope.ClassStaticBlock | Scope.ClassFieldInit) && scope.has(Scope.Async)

  def allowSuper: Boolean = currentThisScope.has(Scope.Super)

  def allowDirectSuper: Boolean = currentThisScope.has(Scope.DirectSuper)

  def allowNewDotTarget: Boolean = scopeStack.exists { scope =>
    scope.has(Scope.ClassStaticBlock | Scope.ClassFieldInit) || scope.has(Scope.Function) && !scope.has(Scope.Arrow)
  }

  def allowUsing: Boolean = !currentScope.has(Scope.Switch) && (inModule || !currentScope.has(Scope.Top))

  private def treatFunctionsAsVarInScope(scope: Scope): Boolean = scope.has(Scope.Function) || !inModule && scope.has(Scope.Top)

  /** How a strict, async or generator function declaration binds its name. */
  def strictFunctionBinding: Binding = if treatFunctionsAsVarInScope(currentScope) then Binding.Var else Binding.Lexical

  def declareName(name: String, binding: Binding, pos: Int): Unit =
    val redeclared = binding match
      case Binding.Lexical => declareLexical(name)
      case Binding.SimpleCatch =>
        currentScope.lexical += name
        false
      case Binding.Function => declareFunction(name)
      case Binding.Var => declareVar(name)
      case Binding.Outside => false
    if redeclared then raise(pos, s"Identifier '$name' has already been declared")

  private def declareLexical(name: String): Boolean =
    val scope = currentScope
    val redeclared = scope.lexical.contains(name) || scope.functions.contains(name) || scope.variables.contains(name)
    scope.lexical += name
    if inModule && scope.has(Scope.Top) then undefinedExports -= name
    redeclared

  private def declareFunction(name: String): Boolean =
    val scope = currentScope
    val redeclared = scope.lexical.contains(name) || !treatFunctionsAsVarInScope(scope) && scope.variables.contains(name)
    scope.functions += name
    redeclared

  /** Declares the name in every scope up to the function's. */
  private def declareVar(name: String): Boolean =
    var i = scopeStack.length - 1
    var redeclared = false
    while !redeclared && i >= 0 do
      val scope = scopeStack(i)
      val isCatchParam = scope.has(Scope.SimpleCatch) && scope.lexical(0) == name
      redeclared = scope.lexical.contains(name) && !isCatchParam
        || !treatFunctionsAsVarInScope(scope) && scope.functions.contains(name)
      if !redeclared then
        scope.variables += name
        if inModule && scope.has(Scope.Top) then undefinedExports -= name
        i = if scope.has(Scope.Var) then -1 else i - 1
    redeclared

  /** Notes an export of a name that the module has not declared so far. */
  def checkLocalExport(id: Identifier): Unit =
    val top = scopeStack(0)
    if !top.lexical.contains(id.name) && !top.variables.contains(id.name) then undefinedExports(id.name) = id.start
