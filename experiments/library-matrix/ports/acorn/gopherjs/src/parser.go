// The parser state, and what every part of the grammar uses.

package main

import "strconv"

type options struct {
	// ecmaVersion is 3, 5, 6 for ES2015 and so on.
	ecmaVersion int
	inModule    bool
	locations   bool
	ranges      bool
	comments    bool
}

// A syntaxError is what the parser panics with. Its position is in UTF-16 units.
type syntaxError struct {
	message  string
	pos      int
	loc      *position
	raisedAt int
}

type labelKind int

const (
	labelPlain labelKind = iota
	labelLoop
	labelSwitch
)

type label struct {
	// name is empty for the label a loop or switch statement sets itself.
	name           string
	kind           labelKind
	statementStart int
}

// destructuringErrors holds the positions of what is valid in a pattern or in an expression but not in
// both, or -1.
type destructuringErrors struct {
	shorthandAssign     int
	trailingComma       int
	parenthesizedAssign int
	parenthesizedBind   int
	doubleProto         int
}

func newDestructuringErrors() *destructuringErrors {
	return &destructuringErrors{-1, -1, -1, -1, -1}
}

// A forInit tells if `in` ends the expression, as in the head of a for loop.
type forInit int

const (
	notForInit forInit = iota
	inForInit
	inForAwaitInit
)

type undefinedExport struct {
	// order tells which export was noted first.
	order int
	pos   int
}

type parser struct {
	options
	input    string
	offsets  offsetTable
	keywords map[string]bool
	reserved reservedWords

	pos         int
	curLine     int
	lineStart   int
	containsEsc bool // Whether the last word had an escape in it.

	// The current token. value is the text of a word, operator, string or template element, and
	// literal the value of a number, string or regular expression.
	token             token
	value             string
	literal           literalValue
	start, end        int
	startLoc, endLoc  *position
	lastTokStart      int
	lastTokEnd        int
	lastTokStartLoc   *position
	lastTokEndLoc     *position
	context           []context
	exprAllowed       bool
	inTemplateElement bool
	strict            bool
	potentialArrowAt  int  // Where a parenthesis or a name could start an arrow function.
	arrowInForAwait   bool // Whether that is in the head of a `for await` loop.
	statementStart    int
	labels            []*label
	undefinedExports  map[string]undefinedExport
	scopeStack        []*scope
	privateNameStack  []*privateNames
	collected         []*comment

	// Where yield, await and the identifier await were seen, or 0, for the functions they turn out to
	// be parameters of.
	yieldPos, awaitPos, awaitIdentPos int
}

func newParser(opts options, input string) *parser {
	loc := &position{1, 0}
	return &parser{
		options:          opts,
		input:            input,
		offsets:          newOffsetTable(input),
		keywords:         keywords(opts.ecmaVersion, opts.inModule),
		reserved:         newReservedWords(opts.ecmaVersion, opts.inModule),
		curLine:          1,
		token:            tokEOF,
		startLoc:         loc,
		endLoc:           loc,
		lastTokStartLoc:  loc,
		lastTokEndLoc:    loc,
		context:          []context{ctxBraceStat},
		exprAllowed:      true,
		potentialArrowAt: -1,
		undefinedExports: make(map[string]undefinedExport),
	}
}

// parse returns the program, or the error that ended the parse.
func (p *parser) parse() (tree *node, err *syntaxError) {
	defer func() {
		if thrown := recover(); thrown != nil {
			var ok bool
			if err, ok = thrown.(*syntaxError); !ok {
				panic(thrown)
			}
		}
	}()
	p.enterScope(scopeTop)
	p.strict = p.inModule || p.strictDirective(0)
	if p.ecmaVersion >= 14 && hasPrefixAt(p.input, 0, "#!") {
		p.skipLineComment(2)
	}
	at := p.mark()
	p.nextToken()
	return p.parseTopLevel(at), nil
}

// Characters

func (p *parser) charAt(index int) rune          { return charAt(p.input, index) }
func (p *parser) isAt(index int, char byte) bool { return isAt(p.input, index, char) }

// Errors and positions

func (p *parser) lineInfo(offset int) *position {
	line, start := 1, 0
	for {
		next := nextLineBreak(p.input, start, offset)
		if next < 0 {
			return &position{line, p.offsets.utf16(offset) - p.offsets.utf16(start)}
		}
		line++
		start = next
	}
}

func (p *parser) raise(pos int, message string) {
	loc := p.lineInfo(pos)
	panic(&syntaxError{
		message:  message + " (" + strconv.Itoa(loc.line) + ":" + strconv.Itoa(loc.column) + ")",
		pos:      p.offsets.utf16(pos),
		loc:      loc,
		raisedAt: p.offsets.utf16(p.pos),
	})
}

func (p *parser) unexpectedAt(pos int) { p.raise(pos, "Unexpected token") }
func (p *parser) unexpected()          { p.unexpectedAt(p.start) }

func (p *parser) curPosition() *position {
	return &position{p.curLine, p.offsets.utf16(p.pos) - p.offsets.utf16(p.lineStart)}
}

// Nodes

// A mark is where a node starts.
type mark struct {
	pos int
	loc *position
}

func (p *parser) mark() *mark { return &mark{p.start, p.startLoc} }

// finish makes a node that ends with the last token.
func (p *parser) finish(at *mark, data nodeData) *node {
	return p.finishAt(at, p.lastTokEnd, p.lastTokEndLoc, data)
}

func (p *parser) finishAt(at *mark, end int, endLoc *position, data nodeData) *node {
	return &node{span{at.pos, end, p.location(at.loc, endLoc), p.ranges}, data}
}

// location returns the location of a node or comment if the options ask for it.
func (p *parser) location(start, end *position) *sourceLocation {
	if !p.locations {
		return nil
	}
	return &sourceLocation{start, end}
}

// Moving on

// next moves to the next token. An escaped keyword is only valid where next is not told that it is one.
func (p *parser) next() {
	if p.containsEsc && p.token.isKeyword() {
		p.raise(p.start, "Escape sequence in keyword "+p.token.keyword())
	}
	p.nextAfterName()
}

// nextAfterName is next where the current token is used as a name.
func (p *parser) nextAfterName() {
	p.lastTokEnd = p.end
	p.lastTokStart = p.start
	p.lastTokEndLoc = p.endLoc
	p.lastTokStartLoc = p.startLoc
	p.nextToken()
}

func (p *parser) eat(t token) bool {
	if p.token != t {
		return false
	}
	p.next()
	return true
}

func (p *parser) expect(t token) {
	if !p.eat(t) {
		p.unexpected()
	}
}

func (p *parser) isContextual(name string) bool {
	return p.token == tokName && p.value == name && !p.containsEsc
}

func (p *parser) eatContextual(name string) bool {
	if !p.isContextual(name) {
		return false
	}
	p.next()
	return true
}

func (p *parser) expectContextual(name string) {
	if !p.eatContextual(name) {
		p.unexpected()
	}
}

func (p *parser) hasLineBreakBeforeToken() bool {
	return hasLineBreak(p.input, p.lastTokEnd, p.start)
}

func (p *parser) canInsertSemicolon() bool {
	return p.token == tokEOF || p.token == tokBraceR || p.hasLineBreakBeforeToken()
}

func (p *parser) semicolon() {
	if !p.eat(tokSemi) && !p.canInsertSemicolon() {
		p.unexpected()
	}
}

func (p *parser) skipSpaceFrom(index int) int { return spaceEnd(p.input, index, p.inModule) }

// Destructuring errors

func (p *parser) checkPatternErrors(errs *destructuringErrors, isAssign bool) {
	if errs == nil {
		return
	}
	if errs.trailingComma > -1 {
		p.raise(errs.trailingComma, "Comma is not permitted after the rest element")
	}
	if isAssign && errs.parenthesizedAssign > -1 {
		p.raise(errs.parenthesizedAssign, "Assigning to rvalue")
	}
	if !isAssign && errs.parenthesizedBind > -1 {
		p.raise(errs.parenthesizedBind, "Parenthesized pattern")
	}
}

func (errs *destructuringErrors) hasExpressionErrors() bool {
	return errs != nil && (errs.shorthandAssign >= 0 || errs.doubleProto >= 0)
}

func (p *parser) checkExpressionErrors(errs *destructuringErrors) {
	if errs == nil {
		return
	}
	if errs.shorthandAssign >= 0 {
		p.raise(errs.shorthandAssign, "Shorthand property assignments are valid only in destructuring patterns")
	}
	if errs.doubleProto >= 0 {
		p.raise(errs.doubleProto, "Redefinition of __proto__ property")
	}
}

func (p *parser) checkYieldAwaitInDefaultParams() {
	if p.yieldPos != 0 && (p.awaitPos == 0 || p.yieldPos < p.awaitPos) {
		p.raise(p.yieldPos, "Yield expression cannot be a default value")
	}
	if p.awaitPos != 0 {
		p.raise(p.awaitPos, "Await expression cannot be a default value")
	}
}
