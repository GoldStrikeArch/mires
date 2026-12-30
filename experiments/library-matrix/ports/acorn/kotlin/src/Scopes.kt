// Scopes: the names they declare, and what the scope around the current position permits.

package acorn

const val SCOPE_TOP = 1
const val SCOPE_FUNCTION = 2
const val SCOPE_ASYNC = 4
const val SCOPE_GENERATOR = 8
const val SCOPE_ARROW = 16
const val SCOPE_SIMPLE_CATCH = 32
const val SCOPE_SUPER = 64
const val SCOPE_DIRECT_SUPER = 128
const val SCOPE_CLASS_STATIC_BLOCK = 256
const val SCOPE_CLASS_FIELD_INIT = 512
const val SCOPE_SWITCH = 1024
private const val SCOPE_VAR = SCOPE_TOP or SCOPE_FUNCTION or SCOPE_CLASS_STATIC_BLOCK

fun functionFlags(isAsync: Boolean, isGenerator: Boolean): Int =
    SCOPE_FUNCTION or (if (isAsync) SCOPE_ASYNC else 0) or (if (isGenerator) SCOPE_GENERATOR else 0)

/** How a name is bound. OUTSIDE is a function's name as seen inside the function, which declares nothing. */
enum class Binding { VAR, LEXICAL, FUNCTION, SIMPLE_CATCH, OUTSIDE }

class Scope(private val flags: Int) {
    val variables = mutableListOf<String>()
    val lexical = mutableListOf<String>()
    val functions = mutableListOf<String>()

    fun has(flags: Int): Boolean = this.flags and flags != 0
}

/** A getter and a setter may share a private name if both or neither are static. */
enum class PrivateElement { GET, SET, STATIC_GET, STATIC_SET, OTHER }

/** The private names a class body declares, and those it uses. */
class PrivateNames {
    val declared = mutableMapOf<String, PrivateElement>()
    val used = mutableListOf<PrivateIdentifier>()
}

fun Parser.enterScope(flags: Int) {
    scopeStack.add(Scope(flags))
}

fun Parser.exitScope() {
    scopeStack.removeAt(scopeStack.size - 1)
}

fun Parser.currentScope(): Scope = scopeStack[scopeStack.size - 1]

/** The scope `var` declarations and `await` belong to. */
private fun Parser.currentVarScope(): Scope {
    var i = scopeStack.size - 1
    while (!scopeStack[i].has(SCOPE_VAR or SCOPE_CLASS_FIELD_INIT)) i--
    return scopeStack[i]
}

/** The scope `this` and `super` refer to. */
private fun Parser.currentThisScope(): Scope {
    var i = scopeStack.size - 1
    while (!scopeStack[i].has(SCOPE_VAR or SCOPE_CLASS_FIELD_INIT) || scopeStack[i].has(SCOPE_ARROW)) i--
    return scopeStack[i]
}

val Parser.inFunction: Boolean get() = currentVarScope().has(SCOPE_FUNCTION)

val Parser.inGenerator: Boolean get() = currentVarScope().has(SCOPE_GENERATOR)

val Parser.inAsync: Boolean get() = currentVarScope().has(SCOPE_ASYNC)

val Parser.inClassStaticBlock: Boolean get() = currentVarScope().has(SCOPE_CLASS_STATIC_BLOCK)

val Parser.inClassFieldInit: Boolean get() = !currentThisScope().has(SCOPE_VAR)

val Parser.canAwait: Boolean
    get() {
        for (i in scopeStack.size - 1 downTo 0) {
            val scope = scopeStack[i]
            if (scope.has(SCOPE_CLASS_STATIC_BLOCK or SCOPE_CLASS_FIELD_INIT)) return false
            if (scope.has(SCOPE_FUNCTION)) return scope.has(SCOPE_ASYNC)
        }
        return inModule && ecmaVersion >= 13
    }

val Parser.allowSuper: Boolean get() = currentThisScope().has(SCOPE_SUPER)

val Parser.allowDirectSuper: Boolean get() = currentThisScope().has(SCOPE_DIRECT_SUPER)

val Parser.allowNewDotTarget: Boolean
    get() = scopeStack.any {
        it.has(SCOPE_CLASS_STATIC_BLOCK or SCOPE_CLASS_FIELD_INIT) || it.has(SCOPE_FUNCTION) && !it.has(SCOPE_ARROW)
    }

val Parser.allowUsing: Boolean
    get() = !currentScope().has(SCOPE_SWITCH) && (inModule || !currentScope().has(SCOPE_TOP))

private fun Parser.treatFunctionsAsVarInScope(scope: Scope): Boolean =
    scope.has(SCOPE_FUNCTION) || !inModule && scope.has(SCOPE_TOP)

/** How a strict, async or generator function declaration binds its name. */
fun Parser.strictFunctionBinding(): Binding = if (treatFunctionsAsVarInScope(currentScope())) Binding.VAR else Binding.LEXICAL

fun Parser.declareName(name: String, binding: Binding, pos: Int) {
    val redeclared = when (binding) {
        Binding.LEXICAL -> declareLexical(name)
        Binding.SIMPLE_CATCH -> {
            currentScope().lexical.add(name)
            false
        }
        Binding.FUNCTION -> declareFunction(name)
        Binding.VAR -> declareVar(name)
        Binding.OUTSIDE -> false
    }
    if (redeclared) raise(pos, "Identifier '$name' has already been declared")
}

private fun Parser.declareLexical(name: String): Boolean {
    val scope = currentScope()
    val redeclared = name in scope.lexical || name in scope.functions || name in scope.variables
    scope.lexical.add(name)
    if (inModule && scope.has(SCOPE_TOP)) undefinedExports.remove(name)
    return redeclared
}

private fun Parser.declareFunction(name: String): Boolean {
    val scope = currentScope()
    val redeclared = name in scope.lexical || !treatFunctionsAsVarInScope(scope) && name in scope.variables
    scope.functions.add(name)
    return redeclared
}

/** Declares the name in every scope up to the function's. */
private fun Parser.declareVar(name: String): Boolean {
    for (i in scopeStack.size - 1 downTo 0) {
        val scope = scopeStack[i]
        val isCatchParam = scope.has(SCOPE_SIMPLE_CATCH) && scope.lexical[0] == name
        if (name in scope.lexical && !isCatchParam || !treatFunctionsAsVarInScope(scope) && name in scope.functions) return true
        scope.variables.add(name)
        if (inModule && scope.has(SCOPE_TOP)) undefinedExports.remove(name)
        if (scope.has(SCOPE_VAR)) break
    }
    return false
}

/** Notes an export of a name that the module has not declared so far. */
fun Parser.checkLocalExport(id: Identifier) {
    val top = scopeStack[0]
    if (id.name !in top.lexical && id.name !in top.variables) undefinedExports[id.name] = id.start
}
