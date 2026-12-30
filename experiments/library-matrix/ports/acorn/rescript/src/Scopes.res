// The scope stack: declarations, and what the scope around the current position permits.

open State

let enter = (p, flags) => p.scopeStack->Array.push(Scope.create(flags))
let exit = p => p.scopeStack->Array.pop->ignore
let current = p => last(p.scopeStack)

// The innermost scope that satisfies `test`. The top scope satisfies all of them.
let innermost = (p, test) => {
  let rec search = i => {
    let scope = p.scopeStack->Array.getUnsafe(i)
    test(scope) ? scope : search(i - 1)
  }

  search(Array.length(p.scopeStack) - 1)
}

let boundsVar = scope => Scope.has(scope, Scope.var ||| Scope.classFieldInit)

// The scope `var` declarations and `await` belong to.
let currentVar = p => innermost(p, boundsVar)

// The scope `this` and `super` refer to.
let currentThis = p => innermost(p, scope => boundsVar(scope) && !Scope.has(scope, Scope.arrow))

let inFunction = p => Scope.has(currentVar(p), Scope.func)
let inGenerator = p => Scope.has(currentVar(p), Scope.generator)
let inAsync = p => Scope.has(currentVar(p), Scope.async)
let inClassStaticBlock = p => Scope.has(currentVar(p), Scope.classStaticBlock)
let inClassFieldInit = p => !Scope.has(currentThis(p), Scope.var)

let canAwait = p => {
  let rec search = i =>
    if i < 0 {
      p.inModule && p.ecmaVersion >= 13
    } else {
      let scope = p.scopeStack->Array.getUnsafe(i)
      if Scope.has(scope, Scope.classStaticBlock ||| Scope.classFieldInit) {
        false
      } else if Scope.has(scope, Scope.func) {
        Scope.has(scope, Scope.async)
      } else {
        search(i - 1)
      }
    }

  search(Array.length(p.scopeStack) - 1)
}

let allowSuper = p => Scope.has(currentThis(p), Scope.super)
let allowDirectSuper = p => Scope.has(currentThis(p), Scope.directSuper)

let allowNewDotTarget = p =>
  p.scopeStack->Array.some(scope =>
    Scope.has(scope, Scope.classStaticBlock ||| Scope.classFieldInit) ||
    (Scope.has(scope, Scope.func) && !Scope.has(scope, Scope.arrow))
  )

let allowUsing = p => {
  let scope = current(p)
  !Scope.has(scope, Scope.switchBody) && (p.inModule || !Scope.has(scope, Scope.top))
}

let treatFunctionsAsVar = (p, scope) =>
  Scope.has(scope, Scope.func) || (!p.inModule && Scope.has(scope, Scope.top))

// How a strict, async or generator function declaration binds its name.
let strictFunctionBinding = p => treatFunctionsAsVar(p, current(p)) ? Scope.Var : Scope.Lexical

let forgetUndefinedExport = (p, scope, name) =>
  if p.inModule && Scope.has(scope, Scope.top) {
    p.undefinedExports->Map.delete(name)->ignore
  }

// The functions below return whether the name was declared before.

let declareLexical = (p, name) => {
  let scope = current(p)
  let redeclared =
    Scope.declares(scope.lexical, name) ||
    Scope.declares(scope.functions, name) ||
    Scope.declares(scope.variables, name)

  scope.lexical->Array.push(name)
  forgetUndefinedExport(p, scope, name)
  redeclared
}

let declareFunction = (p, name) => {
  let scope = current(p)
  let redeclared =
    Scope.declares(scope.lexical, name) ||
    (!treatFunctionsAsVar(p, scope) && Scope.declares(scope.variables, name))

  scope.functions->Array.push(name)
  redeclared
}

// Declares the name in every scope up to the function's.
let declareVar = (p, name) => {
  let rec declare = i => {
    let scope = p.scopeStack->Array.getUnsafe(i)
    let isCatchParam =
      Scope.has(scope, Scope.simpleCatch) && scope.lexical->Array.getUnsafe(0) == name

    if (
      (Scope.declares(scope.lexical, name) && !isCatchParam) ||
        (!treatFunctionsAsVar(p, scope) && Scope.declares(scope.functions, name))
    ) {
      true
    } else {
      scope.variables->Array.push(name)
      forgetUndefinedExport(p, scope, name)
      Scope.has(scope, Scope.var) ? false : declare(i - 1)
    }
  }

  declare(Array.length(p.scopeStack) - 1)
}

let declare = (p, name, binding: Scope.binding, pos) => {
  let redeclared = switch binding {
  | Lexical => declareLexical(p, name)
  | SimpleCatch =>
    current(p).lexical->Array.push(name)
    false
  | Function => declareFunction(p, name)
  | Var => declareVar(p, name)
  | Outside => false
  }

  if redeclared {
    raiseAt(p, pos, "Identifier '" ++ name ++ "' has already been declared")
  }
}

// Notes an export of a name that the module has not declared so far.
let checkLocalExport = (p, name, pos) => {
  let top = p.scopeStack->Array.getUnsafe(0)
  if !(Scope.declares(top.lexical, name) || Scope.declares(top.variables, name)) {
    p.undefinedExports->Map.set(name, pos)
  }
}
