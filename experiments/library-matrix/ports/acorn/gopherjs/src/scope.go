// The scope stack: declarations, and what the scope around the current position permits.

package main

type scopeFlags int

const (
	scopeTop scopeFlags = 1 << iota
	scopeFunction
	scopeAsync
	scopeGenerator
	scopeArrow
	scopeSimpleCatch
	scopeSuper
	scopeDirectSuper
	scopeClassStaticBlock
	scopeClassFieldInit
	scopeSwitch

	scopeVar = scopeTop | scopeFunction | scopeClassStaticBlock
)

func functionFlags(async, generator bool) scopeFlags {
	flags := scopeFunction
	if async {
		flags |= scopeAsync
	}
	if generator {
		flags |= scopeGenerator
	}
	return flags
}

type scope struct {
	flags     scopeFlags
	variables []string
	lexical   []string
	functions []string
}

func (s *scope) has(flags scopeFlags) bool { return s.flags&flags != 0 }

func contains(names []string, name string) bool {
	for _, other := range names {
		if other == name {
			return true
		}
	}
	return false
}

// A binding tells how a name is bound.
type binding int

const (
	// bindNone is an assignment.
	bindNone binding = iota
	bindVar
	bindLexical
	bindFunction
	bindSimpleCatch
	// bindOutside is a function's name as seen inside the function, which declares nothing.
	bindOutside
)

func (p *parser) enterScope(flags scopeFlags) {
	p.scopeStack = append(p.scopeStack, &scope{flags: flags})
}

func (p *parser) exitScope() { p.scopeStack = p.scopeStack[:len(p.scopeStack)-1] }

func (p *parser) currentScope() *scope { return p.scopeStack[len(p.scopeStack)-1] }

// currentVarScope returns the scope that var declarations and await belong to.
func (p *parser) currentVarScope() *scope {
	for i := len(p.scopeStack) - 1; ; i-- {
		if s := p.scopeStack[i]; s.has(scopeVar | scopeClassFieldInit) {
			return s
		}
	}
}

// currentThisScope returns the scope that this and super refer to.
func (p *parser) currentThisScope() *scope {
	for i := len(p.scopeStack) - 1; ; i-- {
		if s := p.scopeStack[i]; s.has(scopeVar|scopeClassFieldInit) && !s.has(scopeArrow) {
			return s
		}
	}
}

func (p *parser) inFunction() bool         { return p.currentVarScope().has(scopeFunction) }
func (p *parser) inGenerator() bool        { return p.currentVarScope().has(scopeGenerator) }
func (p *parser) inAsync() bool            { return p.currentVarScope().has(scopeAsync) }
func (p *parser) inClassStaticBlock() bool { return p.currentVarScope().has(scopeClassStaticBlock) }
func (p *parser) inClassFieldInit() bool   { return !p.currentThisScope().has(scopeVar) }
func (p *parser) allowSuper() bool         { return p.currentThisScope().has(scopeSuper) }
func (p *parser) allowDirectSuper() bool   { return p.currentThisScope().has(scopeDirectSuper) }

func (p *parser) canAwait() bool {
	for i := len(p.scopeStack) - 1; i >= 0; i-- {
		s := p.scopeStack[i]
		if s.has(scopeClassStaticBlock | scopeClassFieldInit) {
			return false
		}
		if s.has(scopeFunction) {
			return s.has(scopeAsync)
		}
	}
	return p.inModule && p.ecmaVersion >= 13
}

func (p *parser) allowNewDotTarget() bool {
	for _, s := range p.scopeStack {
		if s.has(scopeClassStaticBlock|scopeClassFieldInit) || s.has(scopeFunction) && !s.has(scopeArrow) {
			return true
		}
	}
	return false
}

func (p *parser) allowUsing() bool {
	s := p.currentScope()
	return !s.has(scopeSwitch) && (p.inModule || !s.has(scopeTop))
}

func (p *parser) treatFunctionsAsVarIn(s *scope) bool {
	return s.has(scopeFunction) || !p.inModule && s.has(scopeTop)
}

// strictFunctionBinding tells how a strict, async or generator function declaration binds its name.
func (p *parser) strictFunctionBinding() binding {
	if p.treatFunctionsAsVarIn(p.currentScope()) {
		return bindVar
	}
	return bindLexical
}

// Declarations

func (p *parser) declareName(name string, kind binding, pos int) {
	redeclared := false
	switch s := p.currentScope(); kind {
	case bindLexical:
		redeclared = contains(s.lexical, name) || contains(s.functions, name) || contains(s.variables, name)
		s.lexical = append(s.lexical, name)
		p.forgetUndefinedExport(s, name)
	case bindSimpleCatch:
		s.lexical = append(s.lexical, name)
	case bindFunction:
		redeclared = contains(s.lexical, name) ||
			!p.treatFunctionsAsVarIn(s) && contains(s.variables, name)
		s.functions = append(s.functions, name)
	case bindVar:
		redeclared = p.declareVar(name)
	}
	if redeclared {
		p.raise(pos, "Identifier '"+name+"' has already been declared")
	}
}

// declareVar declares the name in every scope up to the function's, and tells if it was declared before.
func (p *parser) declareVar(name string) bool {
	for i := len(p.scopeStack) - 1; i >= 0; i-- {
		s := p.scopeStack[i]
		isCatchParam := s.has(scopeSimpleCatch) && s.lexical[0] == name
		if contains(s.lexical, name) && !isCatchParam ||
			!p.treatFunctionsAsVarIn(s) && contains(s.functions, name) {
			return true
		}
		s.variables = append(s.variables, name)
		p.forgetUndefinedExport(s, name)
		if s.has(scopeVar) {
			break
		}
	}
	return false
}

func (p *parser) forgetUndefinedExport(s *scope, name string) {
	if p.inModule && s.has(scopeTop) {
		delete(p.undefinedExports, name)
	}
}

// checkLocalExport notes an export of a name that the module has not declared so far. Noting it again
// keeps its place in the order.
func (p *parser) checkLocalExport(id *node) {
	name := id.data.(*identifier).name
	top := p.scopeStack[0]
	if contains(top.lexical, name) || contains(top.variables, name) {
		return
	}
	export, noted := p.undefinedExports[name]
	if !noted {
		export.order = id.start
	}
	export.pos = id.start
	p.undefinedExports[name] = export
}

// checkUndefinedExports reports the export without a declaration that was noted first.
func (p *parser) checkUndefinedExports() {
	first, order := "", -1
	for name, export := range p.undefinedExports {
		if order < 0 || export.order < order {
			first, order = name, export.order
		}
	}
	if order >= 0 {
		p.raise(p.undefinedExports[first].pos, "Export '"+first+"' is not defined")
	}
}
