// Class declarations and expressions, and private names.

package acorn

import scala.collection.mutable.ArrayBuffer

trait Classes:
  self: Parser =>

  import options.ecmaVersion

  def parseClassDeclaration(start: Int, startLoc: Option[Position], nullableId: Boolean): ClassDeclaration =
    next()
    val oldStrict = strict
    strict = true
    val id = parseClassId(Binding.Lexical)
    if id.isEmpty && !nullableId then unexpected()
    val (superClass, body) = parseClassTail(oldStrict)
    finishNode(ClassDeclaration(id, superClass, body), start, startLoc)

  def parseClassExpression(start: Int, startLoc: Option[Position]): ClassExpression =
    next()
    val oldStrict = strict
    strict = true
    val id = parseClassId(Binding.Outside)
    val (superClass, body) = parseClassTail(oldStrict)
    finishNode(ClassExpression(id, superClass, body), start, startLoc)

  private def parseClassId(binding: Binding): Option[Identifier] = Option.when(token == Token.Name) {
    val id = parseIdent(liberal = false)
    checkLValSimple(id, Some(binding))
    id
  }

  /** Parses the superclass and body of a class. */
  private def parseClassTail(oldStrict: Boolean): (Option[Node], ClassBody) =
    val superClass = Option.when(eat(Token.Extends))(parseExprSubscripts(None, ForInit.No))
    privateNameStack += PrivateNames()
    val (start, startLoc) = (this.start, this.startLoc)
    val members = ArrayBuffer.empty[Node]
    var hadConstructor = false
    expect(Token.BraceL)
    while token != Token.BraceR do
      for element <- parseClassElement(superClass.isDefined) do
        members += element
        element match
          case MethodDefinition("constructor", _, _, _, _) =>
            if hadConstructor then raise(element.start, "Duplicate constructor in the same class")
            hadConstructor = true
          case _ => declarePrivateName(element)
    strict = oldStrict
    next()
    val body = finishNode(ClassBody(members), start, startLoc)
    exitClassBody()
    (superClass, body)

  private def parseClassElement(constructorAllowsSuper: Boolean): Option[Node] =
    if eat(Token.Semi) then None
    else
      val (start, startLoc) = (this.start, this.startLoc)
      // A modifier that no name follows is the name itself.
      if !eatContextual("static") then Some(parseClassMember(start, startLoc, isStatic = false, constructorAllowsSuper))
      else if ecmaVersion >= 13 && eat(Token.BraceL) then Some(parseClassStaticBlock(start, startLoc))
      else if isClassElementNameStart || token == Token.Star then
        Some(parseClassMember(start, startLoc, isStatic = true, constructorAllowsSuper))
      else Some(parseMemberTail(start, startLoc, modifierAsKey("static"), Modifiers(isStatic = false), constructorAllowsSuper))

  /** What precedes the name of a class member. `kind` is `method`, `get` or `set`. */
  private final case class Modifiers(
      isStatic: Boolean,
      isAsync: Boolean = false,
      isGenerator: Boolean = false,
      kind: String = "method",
  )

  /** Parses a member after `static`. */
  private def parseClassMember(start: Int, startLoc: Option[Position], isStatic: Boolean, constructorAllowsSuper: Boolean): Node =
    def finish(key: PropertyKey, modifiers: Modifiers) = parseMemberTail(start, startLoc, key, modifiers, constructorAllowsSuper)
    val sawAsync = ecmaVersion >= 8 && eatContextual("async")
    val isAsync = sawAsync && (isClassElementNameStart || token == Token.Star) && !canInsertSemicolon
    if sawAsync && !isAsync then finish(modifierAsKey("async"), Modifiers(isStatic))
    else if (ecmaVersion >= 9 || !isAsync) && eat(Token.Star) then
      finish(parseClassElementName(), Modifiers(isStatic, isAsync, isGenerator = true))
    else if isAsync then finish(parseClassElementName(), Modifiers(isStatic, isAsync))
    else
      val accessor = value
      if !eatContextual("get") && !eatContextual("set") then finish(parseClassElementName(), Modifiers(isStatic))
      else if isClassElementNameStart then finish(parseClassElementName(), Modifiers(isStatic, kind = accessor))
      else finish(modifierAsKey(accessor), Modifiers(isStatic))

  /** Makes a name of the token just read. */
  private def modifierAsKey(name: String): PropertyKey =
    PropertyKey(finishNode(Identifier(name), lastTokStart, lastTokStartLoc), computed = false)

  private def isClassElementNameStart: Boolean = token match
    case Token.Name | Token.PrivateId | Token.Num | Token.String | Token.BracketL => true
    case _ => token.keyword.isDefined

  private def parseClassElementName(): PropertyKey =
    if token != Token.PrivateId then parsePropertyName()
    else
      if value == "constructor" then raise(start, "Classes can't have an element named '#constructor'")
      PropertyKey(parsePrivateIdent(), computed = false)

  /** Parses a member after its name. */
  private def parseMemberTail(
      start: Int,
      startLoc: Option[Position],
      name: PropertyKey,
      modifiers: Modifiers,
      constructorAllowsSuper: Boolean,
  ): Node =
    val isMethod = modifiers.kind != "method" || modifiers.isGenerator || modifiers.isAsync
    if ecmaVersion < 13 || token == Token.ParenL || isMethod then
      parseClassMethod(start, startLoc, name, modifiers, constructorAllowsSuper)
    else parseClassField(start, startLoc, name, modifiers.isStatic)

  private def parseClassMethod(
      start: Int,
      startLoc: Option[Position],
      name: PropertyKey,
      modifiers: Modifiers,
      constructorAllowsSuper: Boolean,
  ): Node =
    val Modifiers(isStatic, isAsync, isGenerator, kind) = modifiers
    val keyStart = name.key.start
    val isConstructor = !isStatic && name.isNamed("constructor")
    if isConstructor then
      if kind != "method" then raise(keyStart, "Constructor can't have get/set modifier")
      if isGenerator then raise(keyStart, "Constructor can't be a generator")
      if isAsync then raise(keyStart, "Constructor can't be an async method")
    else if isStatic && name.isNamed("prototype") then
      raise(keyStart, "Classes may not have a static property named prototype")
    val value = parseMethod(isGenerator, isAsync, isConstructor && constructorAllowsSuper)
    checkAccessorParams(kind, value)
    val method = MethodDefinition(if isConstructor then "constructor" else kind, isStatic, name.computed, name.key, value)
    finishNode(method, start, startLoc)

  /** Checks the parameters of a getter or setter. */
  def checkAccessorParams(kind: String, value: FunctionExpression): Unit =
    val params = value.params
    if kind == "get" && params.nonEmpty then raise(value.start, "getter should have no params")
    if kind == "set" then
      if params.length != 1 then raise(value.start, "setter should have exactly one param")
      if params(0).isInstanceOf[RestElement] then raise(params(0).start, "Setter cannot use rest params")

  private def parseClassField(start: Int, startLoc: Option[Position], name: PropertyKey, isStatic: Boolean): Node =
    if name.isNamed("constructor") then raise(name.key.start, "Classes can't have a field named 'constructor'")
    if isStatic && name.isNamed("prototype") then raise(name.key.start, "Classes can't have a static field named 'prototype'")
    val value = Option.when(eat(Token.Eq)) {
      enterScope(Scope.ClassFieldInit | Scope.Super)
      val value = parseMaybeAssign()
      exitScope()
      value
    }
    semicolon()
    finishNode(PropertyDefinition(isStatic, name.computed, name.key, value), start, startLoc)

  // Private names

  private def declarePrivateName(element: Node): Unit =
    import PrivateElement.*
    element match
      case MethodDefinition("get", isStatic, _, key: PrivateIdentifier, _) => declarePrivateName(key, Getter(isStatic))
      case MethodDefinition("set", isStatic, _, key: PrivateIdentifier, _) => declarePrivateName(key, Setter(isStatic))
      case MethodDefinition(_, _, _, key: PrivateIdentifier, _) => declarePrivateName(key, Other)
      case PropertyDefinition(_, _, key: PrivateIdentifier, _) => declarePrivateName(key, Other)
      case _ =>

  private def declarePrivateName(key: PrivateIdentifier, element: PrivateElement): Unit =
    import PrivateElement.*
    val declared = privateNameStack.last.declared
    declared(key.name) = (declared.get(key.name), element) match
      case (None, _) => element
      case (Some(Getter(first)), Setter(second)) if first == second => Other
      case (Some(Setter(first)), Getter(second)) if first == second => Other
      case _ => raise(key.start, s"Identifier '#${key.name}' has already been declared")

  private def raiseUndeclared(id: PrivateIdentifier): Nothing =
    raise(id.start, s"Private field '#${id.name}' must be declared in an enclosing class")

  /** Passes the names this class did not declare on to the class around it. */
  private def exitClassBody(): Unit =
    val names = privateNameStack.remove(privateNameStack.length - 1)
    for id <- names.used if !names.declared.contains(id.name) do
      privateNameStack.lastOption match
        case Some(parent) => parent.used += id
        case None => raiseUndeclared(id)

  def parsePrivateIdent(): PrivateIdentifier =
    val (start, startLoc) = (this.start, this.startLoc)
    if token != Token.PrivateId then unexpected()
    val name = value
    next()
    val id = finishNode(PrivateIdentifier(name), start, startLoc)
    privateNameStack.lastOption.getOrElse(raiseUndeclared(id)).used += id
    id
