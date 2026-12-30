// Token types.

package main

type token int

const (
	tokNum token = iota
	tokRegExp
	tokString
	tokName
	tokPrivateID
	tokEOF
	tokBracketL
	tokBracketR
	tokBraceL
	tokBraceR
	tokParenL
	tokParenR
	tokComma
	tokSemi
	tokColon
	tokDot
	tokQuestion
	tokQuestionDot
	tokArrow
	tokTemplate
	tokInvalidTemplate
	tokEllipsis
	tokBackQuote
	tokDollarBraceL
	tokEq
	tokAssign
	tokIncDec
	tokPrefix
	tokLogicalOr
	tokLogicalAnd
	tokBitwiseOr
	tokBitwiseXor
	tokBitwiseAnd
	tokEquality
	tokRelational
	tokBitShift
	tokPlusMin
	tokModulo
	tokStar
	tokSlash
	tokStarStar
	tokCoalesce
	tokBreak
	tokCase
	tokCatch
	tokContinue
	tokDebugger
	tokDefault
	tokDo
	tokElse
	tokFinally
	tokFor
	tokFunction
	tokIf
	tokReturn
	tokSwitch
	tokThrow
	tokTry
	tokVar
	tokConst
	tokWhile
	tokWith
	tokNew
	tokThis
	tokSuper
	tokClass
	tokExtends
	tokExport
	tokImport
	tokNull
	tokTrue
	tokFalse
	tokIn
	tokInstanceof
	tokTypeof
	tokVoid
	tokDelete
)

// A tokenType holds the properties of a token.
type tokenType struct {
	// keyword is empty for other tokens.
	keyword string
	// beforeExpr tells if an expression may follow, so that a slash starts a regular expression.
	beforeExpr bool
	// startsExpr tells if the token can start an expression, or continue one like the inside of a
	// string.
	startsExpr bool
	isLoop     bool
	isAssign   bool
	prefix     bool
	// binop is the precedence of a binary operator, or 0.
	binop int
}

const logicalAndPrecedence = 2

var tokenTypes = [...]*tokenType{
	tokNum:             {startsExpr: true},
	tokRegExp:          {startsExpr: true},
	tokString:          {startsExpr: true},
	tokName:            {startsExpr: true},
	tokPrivateID:       {startsExpr: true},
	tokEOF:             {},
	tokBracketL:        {beforeExpr: true, startsExpr: true},
	tokBracketR:        {},
	tokBraceL:          {beforeExpr: true, startsExpr: true},
	tokBraceR:          {},
	tokParenL:          {beforeExpr: true, startsExpr: true},
	tokParenR:          {},
	tokComma:           {beforeExpr: true},
	tokSemi:            {beforeExpr: true},
	tokColon:           {beforeExpr: true},
	tokDot:             {},
	tokQuestion:        {beforeExpr: true},
	tokQuestionDot:     {},
	tokArrow:           {beforeExpr: true},
	tokTemplate:        {},
	tokInvalidTemplate: {},
	tokEllipsis:        {beforeExpr: true},
	tokBackQuote:       {startsExpr: true},
	tokDollarBraceL:    {beforeExpr: true, startsExpr: true},
	tokEq:              {beforeExpr: true, isAssign: true},
	tokAssign:          {beforeExpr: true, isAssign: true},
	tokIncDec:          {prefix: true, startsExpr: true},
	tokPrefix:          {beforeExpr: true, prefix: true, startsExpr: true},
	tokLogicalOr:       {beforeExpr: true, binop: 1},
	tokLogicalAnd:      {beforeExpr: true, binop: logicalAndPrecedence},
	tokBitwiseOr:       {beforeExpr: true, binop: 3},
	tokBitwiseXor:      {beforeExpr: true, binop: 4},
	tokBitwiseAnd:      {beforeExpr: true, binop: 5},
	tokEquality:        {beforeExpr: true, binop: 6},
	tokRelational:      {beforeExpr: true, binop: 7},
	tokBitShift:        {beforeExpr: true, binop: 8},
	tokPlusMin:         {beforeExpr: true, binop: 9, prefix: true, startsExpr: true},
	tokModulo:          {beforeExpr: true, binop: 10},
	tokStar:            {beforeExpr: true, binop: 10},
	tokSlash:           {beforeExpr: true, binop: 10},
	tokStarStar:        {beforeExpr: true},
	tokCoalesce:        {beforeExpr: true, binop: 1},
	tokBreak:           {keyword: "break"},
	tokCase:            {keyword: "case", beforeExpr: true},
	tokCatch:           {keyword: "catch"},
	tokContinue:        {keyword: "continue"},
	tokDebugger:        {keyword: "debugger"},
	tokDefault:         {keyword: "default", beforeExpr: true},
	tokDo:              {keyword: "do", isLoop: true, beforeExpr: true},
	tokElse:            {keyword: "else", beforeExpr: true},
	tokFinally:         {keyword: "finally"},
	tokFor:             {keyword: "for", isLoop: true},
	tokFunction:        {keyword: "function", startsExpr: true},
	tokIf:              {keyword: "if"},
	tokReturn:          {keyword: "return", beforeExpr: true},
	tokSwitch:          {keyword: "switch"},
	tokThrow:           {keyword: "throw", beforeExpr: true},
	tokTry:             {keyword: "try"},
	tokVar:             {keyword: "var"},
	tokConst:           {keyword: "const"},
	tokWhile:           {keyword: "while", isLoop: true},
	tokWith:            {keyword: "with"},
	tokNew:             {keyword: "new", beforeExpr: true, startsExpr: true},
	tokThis:            {keyword: "this", startsExpr: true},
	tokSuper:           {keyword: "super", startsExpr: true},
	tokClass:           {keyword: "class", startsExpr: true},
	tokExtends:         {keyword: "extends", beforeExpr: true},
	tokExport:          {keyword: "export"},
	tokImport:          {keyword: "import", startsExpr: true},
	tokNull:            {keyword: "null", startsExpr: true},
	tokTrue:            {keyword: "true", startsExpr: true},
	tokFalse:           {keyword: "false", startsExpr: true},
	tokIn:              {keyword: "in", beforeExpr: true, binop: 7},
	tokInstanceof:      {keyword: "instanceof", beforeExpr: true, binop: 7},
	tokTypeof:          {keyword: "typeof", beforeExpr: true, prefix: true, startsExpr: true},
	tokVoid:            {keyword: "void", beforeExpr: true, prefix: true, startsExpr: true},
	tokDelete:          {keyword: "delete", beforeExpr: true, prefix: true, startsExpr: true},
}

func (t token) props() *tokenType { return tokenTypes[t] }

// keyword returns the word, or an empty string for other tokens.
func (t token) keyword() string { return tokenTypes[t].keyword }

func (t token) isKeyword() bool { return t.keyword() != "" }

var (
	tokensByKeyword = make(map[string]token)

	es5Keywords       = wordSet("break case catch continue debugger default do else finally for function if return switch throw try var while with null true false instanceof typeof void delete new in this")
	es5ModuleKeywords = wordSet("export import", es5Keywords)
	es6Keywords       = wordSet("const class extends export import super", es5Keywords)
)

func init() {
	for t := range tokenTypes {
		if token(t).isKeyword() {
			tokensByKeyword[token(t).keyword()] = token(t)
		}
	}
}

func keywords(ecmaVersion int, inModule bool) map[string]bool {
	switch {
	case ecmaVersion >= 6:
		return es6Keywords
	case inModule:
		return es5ModuleKeywords
	}
	return es5Keywords
}

// reservedWords are the words that cannot name a variable although they are no keywords of the edition.
type reservedWords struct {
	sloppy, strict map[string]bool
	strictBind     map[string]bool // The words that strict mode forbids to bind or assign to.
}

func newReservedWords(ecmaVersion int, inModule bool) reservedWords {
	words := "enum"
	switch {
	case ecmaVersion < 5:
		words = "" // acorn allows reserved words in ES3 unless it is told otherwise.
	case ecmaVersion == 5:
		words = "class enum extends super const export import"
	}
	if inModule && ecmaVersion >= 5 {
		words += " await"
	}
	sloppy := wordSet(words)
	strict := wordSet("implements interface let package private protected public static yield", sloppy)
	return reservedWords{sloppy, strict, wordSet("eval arguments", strict)}
}

func (r *reservedWords) contains(word string, strict bool) bool {
	if strict {
		return r.strict[word]
	}
	return r.sloppy[word]
}
