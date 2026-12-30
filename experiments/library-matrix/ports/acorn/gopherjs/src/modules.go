// Import and export declarations.

package main

// specifierName returns the name of an import or export specifier, or of an attribute.
func specifierName(n *node) string {
	if id, isIdentifier := n.data.(*identifier); isIdentifier {
		return id.name
	}
	return string(n.data.(*literal).value.(stringValue))
}

// Exports

func (p *parser) parseExport(at *mark, exports map[string]bool) *node {
	p.next()
	if p.eat(tokStar) {
		return p.parseExportAllDeclaration(at, exports)
	}
	if p.eat(tokDefault) {
		p.checkExport(exports, "default", p.lastTokStart)
		return p.finish(at, &exportDefaultDeclaration{declaration: p.parseExportDefaultDeclaration()})
	}
	n := &exportNamedDeclaration{}
	if p.shouldParseExportStatement() {
		n.declaration = p.parseStatement(inBlock, nil)
		p.checkDeclarationExport(exports, n.declaration)
		return p.finish(at, n)
	}
	p.expect(tokBraceL)
	for p.hasNextInBraces(n.specifiers) {
		n.specifiers = append(n.specifiers, p.parseExportSpecifier(exports))
	}
	if p.eatContextual("from") {
		n.source = p.parseModuleSource()
		n.attributes = p.parseWithClause()
	} else {
		for _, specifier := range n.specifiers {
			local := specifier.data.(*exportSpecifier).local
			if !isName(local) {
				p.raise(local.start, "A string literal cannot be used as an exported binding without `from`.")
			}
			p.checkUnreserved(local)
			p.checkLocalExport(local)
		}
	}
	p.semicolon()
	return p.finish(at, n)
}

func (p *parser) parseExportAllDeclaration(at *mark, exports map[string]bool) *node {
	n := &exportAllDeclaration{}
	if p.ecmaVersion >= 11 && p.eatContextual("as") {
		n.exported = p.parseModuleExportName()
		p.checkExport(exports, specifierName(n.exported), p.lastTokStart)
	}
	p.expectContextual("from")
	n.source = p.parseModuleSource()
	n.attributes = p.parseWithClause()
	p.semicolon()
	return p.finish(at, n)
}

func (p *parser) parseModuleSource() *node {
	if p.token != tokString {
		p.unexpected()
	}
	return p.parseLiteral()
}

func (p *parser) shouldParseExportStatement() bool {
	switch p.token {
	case tokVar, tokConst, tokClass, tokFunction:
		return true
	}
	return p.isLet(false) || p.isAsyncFunction()
}

func (p *parser) parseExportDefaultDeclaration() *node {
	at := p.mark()
	async := p.isAsyncFunction()
	if p.token == tokFunction || async {
		p.next()
		if async {
			p.next()
		}
		return p.parseFunction(at, functionExportDefault, async)
	}
	if p.token == tokClass {
		return p.parseClassDeclaration(at, true)
	}
	declaration := p.parseMaybeAssign(notForInit, nil)
	p.semicolon()
	return declaration
}

func (p *parser) checkExport(exports map[string]bool, name string, pos int) {
	if exports[name] {
		p.raise(pos, "Duplicate export '"+name+"'")
	}
	exports[name] = true
}

func (p *parser) checkDeclarationExport(exports map[string]bool, declaration *node) {
	switch n := declaration.data.(type) {
	case *variableDeclaration:
		for _, declarator := range n.declarations {
			p.checkPatternExport(exports, declarator.data.(*variableDeclarator).id)
		}
	case *functionDeclaration:
		p.checkPatternExport(exports, n.id)
	case *classDeclaration:
		p.checkPatternExport(exports, n.id)
	}
}

func (p *parser) checkPatternExport(exports map[string]bool, pattern *node) {
	if pattern == nil {
		return
	}
	switch n := pattern.data.(type) {
	case *identifier:
		p.checkExport(exports, n.name, pattern.start)
	case *objectPattern:
		for _, property := range n.properties {
			p.checkPatternExport(exports, property)
		}
	case *arrayPattern:
		for _, element := range n.elements {
			p.checkPatternExport(exports, element)
		}
	case *property:
		p.checkPatternExport(exports, n.value)
	case *assignmentPattern:
		p.checkPatternExport(exports, n.left)
	case *restElement:
		p.checkPatternExport(exports, n.argument)
	}
}

func (p *parser) parseExportSpecifier(exports map[string]bool) *node {
	at := p.mark()
	local := p.parseModuleExportName()
	exported := local
	if p.eatContextual("as") {
		exported = p.parseModuleExportName()
	}
	p.checkExport(exports, specifierName(exported), exported.start)
	return p.finish(at, &exportSpecifier{local: local, exported: exported})
}

// hasNextInBraces tells if another item follows those of a list like `{ item, item }`, which may end with
// a comma, and moves to it or behind the list.
func (p *parser) hasNextInBraces(items []*node) bool {
	if p.eat(tokBraceR) {
		return false
	}
	if len(items) == 0 {
		return true
	}
	p.expect(tokComma)
	return !p.eat(tokBraceR)
}

// Imports

func (p *parser) parseImport(at *mark) *node {
	p.next()
	n := &importDeclaration{}
	if p.token != tokString {
		n.specifiers = p.parseImportSpecifiers()
		p.expectContextual("from")
	}
	n.source = p.parseModuleSource()
	n.attributes = p.parseWithClause()
	p.semicolon()
	return p.finish(at, n)
}

func (p *parser) parseImportSpecifiers() []*node {
	var nodes []*node
	if p.token == tokName {
		at := p.mark()
		nodes = append(nodes, p.finish(at, &importDefaultSpecifier{local: p.parseImportedBinding()}))
		if !p.eat(tokComma) {
			return nodes
		}
	}
	if p.token == tokStar {
		at := p.mark()
		p.next()
		p.expectContextual("as")
		return append(nodes, p.finish(at, &importNamespaceSpecifier{local: p.parseImportedBinding()}))
	}
	p.expect(tokBraceL)
	for first := len(nodes); p.hasNextInBraces(nodes[first:]); {
		nodes = append(nodes, p.parseImportSpecifier())
	}
	return nodes
}

func (p *parser) parseImportedBinding() *node {
	local := p.parseIdent(false)
	p.checkLValSimple(local, bindLexical, nil)
	return local
}

func (p *parser) parseImportSpecifier() *node {
	at := p.mark()
	imported := p.parseModuleExportName()
	local := imported
	if p.eatContextual("as") {
		local = p.parseIdent(false)
	} else if isName(imported) {
		p.checkUnreserved(imported)
	}
	p.checkLValSimple(local, bindLexical, nil)
	return p.finish(at, &importSpecifier{imported: imported, local: local})
}

// parseWithClause parses `with { type: "json" }`, if it is there.
func (p *parser) parseWithClause() []*node {
	if p.ecmaVersion < 16 || !p.eat(tokWith) {
		return nil
	}
	keys := make(map[string]bool)
	var attributes []*node
	p.expect(tokBraceL)
	for p.hasNextInBraces(attributes) {
		attributes = append(attributes, p.parseImportAttribute(keys))
	}
	return attributes
}

func (p *parser) parseImportAttribute(keys map[string]bool) *node {
	at := p.mark()
	n := &importAttribute{}
	if p.token == tokString {
		n.key = p.parseLiteral()
	} else {
		n.key = p.parseIdent(true)
	}
	p.expect(tokColon)
	n.value = p.parseModuleSource()
	name := specifierName(n.key)
	if keys[name] {
		p.raise(n.key.start, "Duplicate attribute key '"+name+"'")
	}
	keys[name] = true
	return p.finish(at, n)
}

func (p *parser) parseModuleExportName() *node {
	if p.ecmaVersion < 13 || p.token != tokString {
		return p.parseIdent(true)
	}
	name := p.parseLiteral()
	if hasLoneSurrogate(specifierName(name)) {
		p.raise(name.start, "An export name cannot include a lone surrogate.")
	}
	return name
}
