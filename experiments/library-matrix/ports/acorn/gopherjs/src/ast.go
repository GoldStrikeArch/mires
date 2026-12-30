// The ESTree node types.

package main

type position struct{ line, column int }

type sourceLocation struct{ start, end *position }

// A span is where a node or comment is in the source, in byte offsets. The location and the range are
// there if the options ask for them.
type span struct {
	start, end int
	loc        *sourceLocation
	hasRange   bool
}

// A node keeps its place apart from what it is, so that the parser reads places without calling a method
// of an interface: GopherJS compiles every function that may do so into a resumable one.
type node struct {
	span
	data nodeData
}

type nodeData interface {
	nodeType() nodeType
	// fields reports the fields of the node in the order of the contract.
	fields(s sink)
}

// A sink takes the fields that nodes report. A nil node is reported as null.
type sink interface {
	text(name, text string)
	optionalText(name string, text *string)
	flag(name string, value bool)
	child(name string, child *node)
	list(name string, nodes []*node)
	literal(value literalValue)
}

type literalValue interface{ isLiteralValue() }

type (
	nullValue   struct{}
	boolValue   bool
	numberValue float64
	stringValue string
	// A bigIntValue holds the decimal digits.
	bigIntValue string
	regExpValue struct {
		pattern, flags string
		// valid tells if the host's RegExp accepts the literal too.
		valid bool
	}
)

func (nullValue) isLiteralValue()    {}
func (boolValue) isLiteralValue()    {}
func (numberValue) isLiteralValue()  {}
func (stringValue) isLiteralValue()  {}
func (bigIntValue) isLiteralValue()  {}
func (*regExpValue) isLiteralValue() {}

type comment struct {
	span
	block bool
	text  string
}

// A nodeType is the ordinal of a node type in the digest.
type nodeType int

const (
	arrayExpressionType nodeType = iota
	arrayPatternType
	arrowFunctionExpressionType
	assignmentExpressionType
	assignmentPatternType
	awaitExpressionType
	binaryExpressionType
	blockStatementType
	breakStatementType
	callExpressionType
	catchClauseType
	chainExpressionType
	classBodyType
	classDeclarationType
	classExpressionType
	conditionalExpressionType
	continueStatementType
	debuggerStatementType
	doWhileStatementType
	emptyStatementType
	exportAllDeclarationType
	exportDefaultDeclarationType
	exportNamedDeclarationType
	exportSpecifierType
	expressionStatementType
	forInStatementType
	forOfStatementType
	forStatementType
	functionDeclarationType
	functionExpressionType
	identifierType
	ifStatementType
	importAttributeType
	importDeclarationType
	importDefaultSpecifierType
	importExpressionType
	importNamespaceSpecifierType
	importSpecifierType
	labeledStatementType
	literalType
	logicalExpressionType
	memberExpressionType
	metaPropertyType
	methodDefinitionType
	newExpressionType
	objectExpressionType
	objectPatternType
	privateIdentifierType
	programType
	propertyType
	propertyDefinitionType
	restElementType
	returnStatementType
	sequenceExpressionType
	spreadElementType
	staticBlockType
	superType
	switchCaseType
	switchStatementType
	taggedTemplateExpressionType
	templateElementType
	templateLiteralType
	thisExpressionType
	throwStatementType
	tryStatementType
	unaryExpressionType
	updateExpressionType
	variableDeclarationType
	variableDeclaratorType
	whileStatementType
	withStatementType
	yieldExpressionType
)

// typeNames holds the names of the node types in the order of their ordinals.
var typeNames = [...]string{
	"ArrayExpression",
	"ArrayPattern",
	"ArrowFunctionExpression",
	"AssignmentExpression",
	"AssignmentPattern",
	"AwaitExpression",
	"BinaryExpression",
	"BlockStatement",
	"BreakStatement",
	"CallExpression",
	"CatchClause",
	"ChainExpression",
	"ClassBody",
	"ClassDeclaration",
	"ClassExpression",
	"ConditionalExpression",
	"ContinueStatement",
	"DebuggerStatement",
	"DoWhileStatement",
	"EmptyStatement",
	"ExportAllDeclaration",
	"ExportDefaultDeclaration",
	"ExportNamedDeclaration",
	"ExportSpecifier",
	"ExpressionStatement",
	"ForInStatement",
	"ForOfStatement",
	"ForStatement",
	"FunctionDeclaration",
	"FunctionExpression",
	"Identifier",
	"IfStatement",
	"ImportAttribute",
	"ImportDeclaration",
	"ImportDefaultSpecifier",
	"ImportExpression",
	"ImportNamespaceSpecifier",
	"ImportSpecifier",
	"LabeledStatement",
	"Literal",
	"LogicalExpression",
	"MemberExpression",
	"MetaProperty",
	"MethodDefinition",
	"NewExpression",
	"ObjectExpression",
	"ObjectPattern",
	"PrivateIdentifier",
	"Program",
	"Property",
	"PropertyDefinition",
	"RestElement",
	"ReturnStatement",
	"SequenceExpression",
	"SpreadElement",
	"StaticBlock",
	"Super",
	"SwitchCase",
	"SwitchStatement",
	"TaggedTemplateExpression",
	"TemplateElement",
	"TemplateLiteral",
	"ThisExpression",
	"ThrowStatement",
	"TryStatement",
	"UnaryExpression",
	"UpdateExpression",
	"VariableDeclaration",
	"VariableDeclarator",
	"WhileStatement",
	"WithStatement",
	"YieldExpression",
}

// Statements

type program struct {
	sourceType string
	body       []*node
}

func (*program) nodeType() nodeType { return programType }

func (n *program) fields(s sink) {
	s.text("sourceType", n.sourceType)
	s.list("body", n.body)
}

type blockStatement struct {
	body []*node
}

func (*blockStatement) nodeType() nodeType { return blockStatementType }

func (n *blockStatement) fields(s sink) {
	s.list("body", n.body)
}

type staticBlock struct {
	body []*node
}

func (*staticBlock) nodeType() nodeType { return staticBlockType }

func (n *staticBlock) fields(s sink) {
	s.list("body", n.body)
}

type emptyStatement struct{}

func (*emptyStatement) nodeType() nodeType { return emptyStatementType }

func (*emptyStatement) fields(sink) {}

type debuggerStatement struct{}

func (*debuggerStatement) nodeType() nodeType { return debuggerStatementType }

func (*debuggerStatement) fields(sink) {}

type expressionStatement struct {
	expression *node
	directive  *string
}

func (*expressionStatement) nodeType() nodeType { return expressionStatementType }

func (n *expressionStatement) fields(s sink) {
	s.child("expression", n.expression)
	s.optionalText("directive", n.directive)
}

type ifStatement struct {
	test       *node
	consequent *node
	alternate  *node
}

func (*ifStatement) nodeType() nodeType { return ifStatementType }

func (n *ifStatement) fields(s sink) {
	s.child("test", n.test)
	s.child("consequent", n.consequent)
	s.child("alternate", n.alternate)
}

type labeledStatement struct {
	label *node
	body  *node
}

func (*labeledStatement) nodeType() nodeType { return labeledStatementType }

func (n *labeledStatement) fields(s sink) {
	s.child("label", n.label)
	s.child("body", n.body)
}

type breakStatement struct {
	label *node
}

func (*breakStatement) nodeType() nodeType { return breakStatementType }

func (n *breakStatement) fields(s sink) {
	s.child("label", n.label)
}

type continueStatement struct {
	label *node
}

func (*continueStatement) nodeType() nodeType { return continueStatementType }

func (n *continueStatement) fields(s sink) {
	s.child("label", n.label)
}

type withStatement struct {
	target *node
	body   *node
}

func (*withStatement) nodeType() nodeType { return withStatementType }

func (n *withStatement) fields(s sink) {
	s.child("object", n.target)
	s.child("body", n.body)
}

type switchStatement struct {
	discriminant *node
	cases        []*node
}

func (*switchStatement) nodeType() nodeType { return switchStatementType }

func (n *switchStatement) fields(s sink) {
	s.child("discriminant", n.discriminant)
	s.list("cases", n.cases)
}

type switchCase struct {
	test       *node
	consequent []*node
}

func (*switchCase) nodeType() nodeType { return switchCaseType }

func (n *switchCase) fields(s sink) {
	s.child("test", n.test)
	s.list("consequent", n.consequent)
}

type returnStatement struct {
	argument *node
}

func (*returnStatement) nodeType() nodeType { return returnStatementType }

func (n *returnStatement) fields(s sink) {
	s.child("argument", n.argument)
}

type throwStatement struct {
	argument *node
}

func (*throwStatement) nodeType() nodeType { return throwStatementType }

func (n *throwStatement) fields(s sink) {
	s.child("argument", n.argument)
}

type tryStatement struct {
	block     *node
	handler   *node
	finalizer *node
}

func (*tryStatement) nodeType() nodeType { return tryStatementType }

func (n *tryStatement) fields(s sink) {
	s.child("block", n.block)
	s.child("handler", n.handler)
	s.child("finalizer", n.finalizer)
}

type catchClause struct {
	param *node
	body  *node
}

func (*catchClause) nodeType() nodeType { return catchClauseType }

func (n *catchClause) fields(s sink) {
	s.child("param", n.param)
	s.child("body", n.body)
}

type whileStatement struct {
	test *node
	body *node
}

func (*whileStatement) nodeType() nodeType { return whileStatementType }

func (n *whileStatement) fields(s sink) {
	s.child("test", n.test)
	s.child("body", n.body)
}

type doWhileStatement struct {
	body *node
	test *node
}

func (*doWhileStatement) nodeType() nodeType { return doWhileStatementType }

func (n *doWhileStatement) fields(s sink) {
	s.child("body", n.body)
	s.child("test", n.test)
}

type forStatement struct {
	init   *node
	test   *node
	update *node
	body   *node
}

func (*forStatement) nodeType() nodeType { return forStatementType }

func (n *forStatement) fields(s sink) {
	s.child("init", n.init)
	s.child("test", n.test)
	s.child("update", n.update)
	s.child("body", n.body)
}

type forInStatement struct {
	left  *node
	right *node
	body  *node
}

func (*forInStatement) nodeType() nodeType { return forInStatementType }

func (n *forInStatement) fields(s sink) {
	s.child("left", n.left)
	s.child("right", n.right)
	s.child("body", n.body)
}

type forOfStatement struct {
	isAwait bool
	left    *node
	right   *node
	body    *node
}

func (*forOfStatement) nodeType() nodeType { return forOfStatementType }

func (n *forOfStatement) fields(s sink) {
	s.flag("await", n.isAwait)
	s.child("left", n.left)
	s.child("right", n.right)
	s.child("body", n.body)
}

type variableDeclaration struct {
	kind         string
	declarations []*node
}

func (*variableDeclaration) nodeType() nodeType { return variableDeclarationType }

func (n *variableDeclaration) fields(s sink) {
	s.text("kind", n.kind)
	s.list("declarations", n.declarations)
}

type variableDeclarator struct {
	id   *node
	init *node
}

func (*variableDeclarator) nodeType() nodeType { return variableDeclaratorType }

func (n *variableDeclarator) fields(s sink) {
	s.child("id", n.id)
	s.child("init", n.init)
}

// Functions and classes

// A function holds what every kind of function has.
type function struct {
	// id is nil for a function without a name.
	id         *node
	generator  bool
	async      bool
	expression bool
	params     []*node
	body       *node
}

func (n *function) fields(s sink) {
	s.child("id", n.id)
	s.flag("generator", n.generator)
	s.flag("async", n.async)
	s.flag("expression", n.expression)
	s.list("params", n.params)
	s.child("body", n.body)
}

type functionDeclaration struct{ function }

func (*functionDeclaration) nodeType() nodeType { return functionDeclarationType }

type functionExpression struct{ function }

func (*functionExpression) nodeType() nodeType { return functionExpressionType }

type arrowFunctionExpression struct{ function }

func (*arrowFunctionExpression) nodeType() nodeType { return arrowFunctionExpressionType }

type classDeclaration struct {
	id         *node
	superClass *node
	body       *node
}

func (*classDeclaration) nodeType() nodeType { return classDeclarationType }

func (n *classDeclaration) fields(s sink) {
	s.child("id", n.id)
	s.child("superClass", n.superClass)
	s.child("body", n.body)
}

type classExpression struct {
	id         *node
	superClass *node
	body       *node
}

func (*classExpression) nodeType() nodeType { return classExpressionType }

func (n *classExpression) fields(s sink) {
	s.child("id", n.id)
	s.child("superClass", n.superClass)
	s.child("body", n.body)
}

type classBody struct {
	body []*node
}

func (*classBody) nodeType() nodeType { return classBodyType }

func (n *classBody) fields(s sink) {
	s.list("body", n.body)
}

type methodDefinition struct {
	kind     string
	isStatic bool
	computed bool
	key      *node
	value    *node
}

func (*methodDefinition) nodeType() nodeType { return methodDefinitionType }

func (n *methodDefinition) fields(s sink) {
	s.text("kind", n.kind)
	s.flag("static", n.isStatic)
	s.flag("computed", n.computed)
	s.child("key", n.key)
	s.child("value", n.value)
}

type propertyDefinition struct {
	isStatic bool
	computed bool
	key      *node
	value    *node
}

func (*propertyDefinition) nodeType() nodeType { return propertyDefinitionType }

func (n *propertyDefinition) fields(s sink) {
	s.flag("static", n.isStatic)
	s.flag("computed", n.computed)
	s.child("key", n.key)
	s.child("value", n.value)
}

// Modules

type importDeclaration struct {
	specifiers []*node
	source     *node
	attributes []*node
}

func (*importDeclaration) nodeType() nodeType { return importDeclarationType }

func (n *importDeclaration) fields(s sink) {
	s.list("specifiers", n.specifiers)
	s.child("source", n.source)
	s.list("attributes", n.attributes)
}

type importSpecifier struct {
	imported *node
	local    *node
}

func (*importSpecifier) nodeType() nodeType { return importSpecifierType }

func (n *importSpecifier) fields(s sink) {
	s.child("imported", n.imported)
	s.child("local", n.local)
}

type importDefaultSpecifier struct {
	local *node
}

func (*importDefaultSpecifier) nodeType() nodeType { return importDefaultSpecifierType }

func (n *importDefaultSpecifier) fields(s sink) {
	s.child("local", n.local)
}

type importNamespaceSpecifier struct {
	local *node
}

func (*importNamespaceSpecifier) nodeType() nodeType { return importNamespaceSpecifierType }

func (n *importNamespaceSpecifier) fields(s sink) {
	s.child("local", n.local)
}

type importAttribute struct {
	key   *node
	value *node
}

func (*importAttribute) nodeType() nodeType { return importAttributeType }

func (n *importAttribute) fields(s sink) {
	s.child("key", n.key)
	s.child("value", n.value)
}

type exportNamedDeclaration struct {
	declaration *node
	specifiers  []*node
	source      *node
	attributes  []*node
}

func (*exportNamedDeclaration) nodeType() nodeType { return exportNamedDeclarationType }

func (n *exportNamedDeclaration) fields(s sink) {
	s.child("declaration", n.declaration)
	s.list("specifiers", n.specifiers)
	s.child("source", n.source)
	s.list("attributes", n.attributes)
}

type exportSpecifier struct {
	local    *node
	exported *node
}

func (*exportSpecifier) nodeType() nodeType { return exportSpecifierType }

func (n *exportSpecifier) fields(s sink) {
	s.child("local", n.local)
	s.child("exported", n.exported)
}

type exportDefaultDeclaration struct {
	declaration *node
}

func (*exportDefaultDeclaration) nodeType() nodeType { return exportDefaultDeclarationType }

func (n *exportDefaultDeclaration) fields(s sink) {
	s.child("declaration", n.declaration)
}

type exportAllDeclaration struct {
	exported   *node
	source     *node
	attributes []*node
}

func (*exportAllDeclaration) nodeType() nodeType { return exportAllDeclarationType }

func (n *exportAllDeclaration) fields(s sink) {
	s.child("exported", n.exported)
	s.child("source", n.source)
	s.list("attributes", n.attributes)
}

// Expressions

type identifier struct {
	name string
}

func (*identifier) nodeType() nodeType { return identifierType }

func (n *identifier) fields(s sink) {
	s.text("name", n.name)
}

type privateIdentifier struct {
	name string
}

func (*privateIdentifier) nodeType() nodeType { return privateIdentifierType }

func (n *privateIdentifier) fields(s sink) {
	s.text("name", n.name)
}

type literal struct {
	value literalValue
	raw   string
}

func (*literal) nodeType() nodeType { return literalType }

func (n *literal) fields(s sink) {
	s.literal(n.value)
	s.text("raw", n.raw)
}

type thisExpression struct{}

func (*thisExpression) nodeType() nodeType { return thisExpressionType }

func (*thisExpression) fields(sink) {}

type super struct{}

func (*super) nodeType() nodeType { return superType }

func (*super) fields(sink) {}

type arrayExpression struct {
	elements []*node
}

func (*arrayExpression) nodeType() nodeType { return arrayExpressionType }

func (n *arrayExpression) fields(s sink) {
	s.list("elements", n.elements)
}

type objectExpression struct {
	properties []*node
}

func (*objectExpression) nodeType() nodeType { return objectExpressionType }

func (n *objectExpression) fields(s sink) {
	s.list("properties", n.properties)
}

type property struct {
	kind      string
	method    bool
	shorthand bool
	computed  bool
	key       *node
	value     *node
}

func (*property) nodeType() nodeType { return propertyType }

func (n *property) fields(s sink) {
	s.text("kind", n.kind)
	s.flag("method", n.method)
	s.flag("shorthand", n.shorthand)
	s.flag("computed", n.computed)
	s.child("key", n.key)
	s.child("value", n.value)
}

type templateLiteral struct {
	quasis      []*node
	expressions []*node
}

func (*templateLiteral) nodeType() nodeType { return templateLiteralType }

func (n *templateLiteral) fields(s sink) {
	s.list("quasis", n.quasis)
	s.list("expressions", n.expressions)
}

type templateElement struct {
	raw    string
	cooked *string
	tail   bool
}

func (*templateElement) nodeType() nodeType { return templateElementType }

func (n *templateElement) fields(s sink) {
	s.text("raw", n.raw)
	s.optionalText("cooked", n.cooked)
	s.flag("tail", n.tail)
}

type taggedTemplateExpression struct {
	tag   *node
	quasi *node
}

func (*taggedTemplateExpression) nodeType() nodeType { return taggedTemplateExpressionType }

func (n *taggedTemplateExpression) fields(s sink) {
	s.child("tag", n.tag)
	s.child("quasi", n.quasi)
}

type memberExpression struct {
	target   *node
	property *node
	computed bool
	optional bool
}

func (*memberExpression) nodeType() nodeType { return memberExpressionType }

func (n *memberExpression) fields(s sink) {
	s.child("object", n.target)
	s.child("property", n.property)
	s.flag("computed", n.computed)
	s.flag("optional", n.optional)
}

type callExpression struct {
	callee    *node
	arguments []*node
	optional  bool
}

func (*callExpression) nodeType() nodeType { return callExpressionType }

func (n *callExpression) fields(s sink) {
	s.child("callee", n.callee)
	s.list("arguments", n.arguments)
	s.flag("optional", n.optional)
}

type newExpression struct {
	callee    *node
	arguments []*node
}

func (*newExpression) nodeType() nodeType { return newExpressionType }

func (n *newExpression) fields(s sink) {
	s.child("callee", n.callee)
	s.list("arguments", n.arguments)
}

type chainExpression struct {
	expression *node
}

func (*chainExpression) nodeType() nodeType { return chainExpressionType }

func (n *chainExpression) fields(s sink) {
	s.child("expression", n.expression)
}

type unaryExpression struct {
	operator string
	argument *node
}

func (*unaryExpression) nodeType() nodeType { return unaryExpressionType }

func (n *unaryExpression) fields(s sink) {
	s.text("operator", n.operator)
	s.flag("prefix", true)
	s.child("argument", n.argument)
}

type updateExpression struct {
	operator string
	prefix   bool
	argument *node
}

func (*updateExpression) nodeType() nodeType { return updateExpressionType }

func (n *updateExpression) fields(s sink) {
	s.text("operator", n.operator)
	s.flag("prefix", n.prefix)
	s.child("argument", n.argument)
}

type binaryExpression struct {
	operator string
	left     *node
	right    *node
}

func (*binaryExpression) nodeType() nodeType { return binaryExpressionType }

func (n *binaryExpression) fields(s sink) {
	s.text("operator", n.operator)
	s.child("left", n.left)
	s.child("right", n.right)
}

type logicalExpression struct {
	operator string
	left     *node
	right    *node
}

func (*logicalExpression) nodeType() nodeType { return logicalExpressionType }

func (n *logicalExpression) fields(s sink) {
	s.text("operator", n.operator)
	s.child("left", n.left)
	s.child("right", n.right)
}

type assignmentExpression struct {
	operator string
	left     *node
	right    *node
}

func (*assignmentExpression) nodeType() nodeType { return assignmentExpressionType }

func (n *assignmentExpression) fields(s sink) {
	s.text("operator", n.operator)
	s.child("left", n.left)
	s.child("right", n.right)
}

type conditionalExpression struct {
	test       *node
	consequent *node
	alternate  *node
}

func (*conditionalExpression) nodeType() nodeType { return conditionalExpressionType }

func (n *conditionalExpression) fields(s sink) {
	s.child("test", n.test)
	s.child("consequent", n.consequent)
	s.child("alternate", n.alternate)
}

type sequenceExpression struct {
	expressions []*node
}

func (*sequenceExpression) nodeType() nodeType { return sequenceExpressionType }

func (n *sequenceExpression) fields(s sink) {
	s.list("expressions", n.expressions)
}

type spreadElement struct {
	argument *node
}

func (*spreadElement) nodeType() nodeType { return spreadElementType }

func (n *spreadElement) fields(s sink) {
	s.child("argument", n.argument)
}

type yieldExpression struct {
	delegate bool
	argument *node
}

func (*yieldExpression) nodeType() nodeType { return yieldExpressionType }

func (n *yieldExpression) fields(s sink) {
	s.flag("delegate", n.delegate)
	s.child("argument", n.argument)
}

type awaitExpression struct {
	argument *node
}

func (*awaitExpression) nodeType() nodeType { return awaitExpressionType }

func (n *awaitExpression) fields(s sink) {
	s.child("argument", n.argument)
}

type importExpression struct {
	source  *node
	options *node
}

func (*importExpression) nodeType() nodeType { return importExpressionType }

func (n *importExpression) fields(s sink) {
	s.child("source", n.source)
	s.child("options", n.options)
}

type metaProperty struct {
	meta     *node
	property *node
}

func (*metaProperty) nodeType() nodeType { return metaPropertyType }

func (n *metaProperty) fields(s sink) {
	s.child("meta", n.meta)
	s.child("property", n.property)
}

// Patterns

type arrayPattern struct {
	elements []*node
}

func (*arrayPattern) nodeType() nodeType { return arrayPatternType }

func (n *arrayPattern) fields(s sink) {
	s.list("elements", n.elements)
}

type objectPattern struct {
	properties []*node
}

func (*objectPattern) nodeType() nodeType { return objectPatternType }

func (n *objectPattern) fields(s sink) {
	s.list("properties", n.properties)
}

type restElement struct {
	argument *node
}

func (*restElement) nodeType() nodeType { return restElementType }

func (n *restElement) fields(s sink) {
	s.child("argument", n.argument)
}

type assignmentPattern struct {
	left  *node
	right *node
}

func (*assignmentPattern) nodeType() nodeType { return assignmentPatternType }

func (n *assignmentPattern) fields(s sink) {
	s.child("left", n.left)
	s.child("right", n.right)
}
