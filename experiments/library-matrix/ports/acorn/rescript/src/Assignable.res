// Converting expressions to patterns, and checking what patterns assign to.

open State

// Conversion

// Turns an expression into the pattern it spells. `isBinding` rules out member expressions.
let rec toAssignable = (~errors=?, p, ~isBinding, node: Ast.node) => {
  let raiseHere = message => raiseAt(p, node.span.start, message)
  let checkErrors = () =>
    errors->Option.forEach(errors => checkPatternErrors(p, errors, ~isAssign=true))
  if p.ecmaVersion < 6 {
    checkErrors()
    node
  } else {
    switch node.desc {
    | Identifier(name) =>
      if Scopes.inAsync(p) && name == "await" {
        raiseHere("Cannot use 'await' as identifier inside an async function")
      }
      node
    | ObjectPattern(_) | ArrayPattern(_) | AssignmentPattern(_) | RestElement(_) => node
    | ObjectExpression(properties) =>
      checkErrors()
      {
        ...node,
        desc: ObjectPattern(
          properties->Array.map(property => toAssignableProperty(p, ~isBinding, property)),
        ),
      }
    | Property({kind, key, value} as property) =>
      if kind != "init" {
        raiseAt(p, key.span.start, "Object pattern can't contain getter or setter")
      }
      {...node, desc: Property({...property, value: toAssignable(p, ~isBinding, value)})}
    | ArrayExpression(elements) =>
      checkErrors()
      let patterns =
        elements->Array.map(element =>
          element->Option.map(element => toAssignable(p, ~isBinding, element))
        )
      checkRestBinding(p, ~isBinding, patterns->Array.last->Option.flatMap(last => last))
      {...node, desc: ArrayPattern(patterns)}
    | SpreadElement(argument) =>
      let argument = toAssignable(p, ~isBinding, argument)
      switch argument.desc {
      | AssignmentPattern(_) =>
        raiseAt(p, argument.span.start, "Rest elements cannot have a default value")
      | _ => ()
      }
      {...node, desc: RestElement(argument)}
    | AssignmentExpression({operator, left, right}) =>
      if operator != "=" {
        raiseAt(p, left.span.stop, "Only '=' operator can be used for specifying default value.")
      }
      {...node, desc: AssignmentPattern({left: toAssignable(p, ~isBinding, left), right})}
    | ChainExpression(_) => raiseHere("Optional chaining cannot appear in left-hand side")
    | MemberExpression(_) if !isBinding => node
    | _ => raiseHere("Assigning to rvalue")
    }
  }
}

and toAssignableProperty = (p, ~isBinding, node: Ast.node) => {
  let property = toAssignable(p, ~isBinding, node)
  switch property.desc {
  | RestElement({desc: ArrayPattern(_) | ObjectPattern(_), span}) => unexpectedAt(p, span.start)
  | _ => ()
  }
  property
}

// ES2015 allows only a name after the dots of a rest binding.
and checkRestBinding = (p, ~isBinding, last) =>
  switch last {
  | Some({desc: RestElement({desc, span})}) if p.ecmaVersion == 6 && isBinding =>
    switch desc {
    | Identifier(_) => ()
    | _ => unexpectedAt(p, span.start)
    }
  | _ => ()
  }

// Converts the parameters of an arrow function.
let toAssignableParams = (p, params) => {
  let patterns = params->Array.map(param => toAssignable(p, ~isBinding=true, param))
  checkRestBinding(p, ~isBinding=true, patterns->Array.last)
  patterns
}

// Checks

// Checks one target of a binding, or of an assignment without `binding`. `names` holds the names of a
// parameter list so far, if duplicates are an error.
let checkLvalSimple = (~binding=?, ~names=?, p, node: Ast.node) => {
  let raiseHere = message => raiseAt(p, node.span.start, message)
  switch (node.desc, binding) {
  | (Identifier(name), _) =>
    if p.strict && p.reservedWords.strictBind->Set.has(name) {
      raiseHere(
        (Option.isSome(binding) ? "Binding " : "Assigning to ") ++ name ++ " in strict mode",
      )
    }
    switch binding {
    | None => ()
    | Some(binding) =>
      if binding == Scope.Lexical && name == "let" {
        raiseHere("let is disallowed as a lexically bound name")
      }
      names->Option.forEach(names => {
        if names->Set.has(name) {
          raiseHere("Argument name clash")
        }
        names->Set.add(name)
      })
      Scopes.declare(p, name, binding, node.span.start)
    }
  | (ChainExpression(_), _) => raiseHere("Optional chaining cannot appear in left-hand side")
  | (MemberExpression(_), None) => ()
  | (MemberExpression(_), Some(_)) => raiseHere("Binding member expression")
  | (_, None) => raiseHere("Assigning to rvalue")
  | (_, Some(_)) => raiseHere("Binding rvalue")
  }
}

let rec checkLvalPattern = (~binding=?, ~names=?, p, node: Ast.node) =>
  switch node.desc {
  | ObjectPattern(properties) =>
    properties->Array.forEach(property => checkLvalInnerPattern(~binding?, ~names?, p, property))
  | ArrayPattern(elements) =>
    elements->Array.forEach(element =>
      element->Option.forEach(element => checkLvalInnerPattern(~binding?, ~names?, p, element))
    )
  | _ => checkLvalSimple(~binding?, ~names?, p, node)
  }

and checkLvalInnerPattern = (~binding=?, ~names=?, p, node: Ast.node) =>
  switch node.desc {
  | Property({value}) => checkLvalInnerPattern(~binding?, ~names?, p, value)
  | AssignmentPattern({left: target}) | RestElement(target) =>
    checkLvalPattern(~binding?, ~names?, p, target)
  | _ => checkLvalPattern(~binding?, ~names?, p, node)
  }
