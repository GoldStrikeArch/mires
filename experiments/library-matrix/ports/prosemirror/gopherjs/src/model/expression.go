package model

import (
	"strconv"
	"strings"
	"unicode/utf8"
)

// expression is a parsed content expression: a choice, sequence, plus, star, optional, repeated or
// *NodeType.
type expression interface{ isExpression() }

type (
	choice   []expression
	sequence []expression
	plus     struct{ inner expression }
	star     struct{ inner expression }
	optional struct{ inner expression }
	repeated struct {
		min, max int // max is unbounded for an open range.
		inner    expression
	}
)

const unbounded = -1

func (choice) isExpression()    {}
func (sequence) isExpression()  {}
func (plus) isExpression()      {}
func (star) isExpression()      {}
func (optional) isExpression()  {}
func (repeated) isExpression()  {}
func (*NodeType) isExpression() {}

// expressionParser reads content expressions such as "heading (paragraph | list)+".
type expressionParser struct {
	source    string
	schema    *Schema
	tokens    []string
	inline    bool // Whether the names so far are inline nodes.
	seenNames bool
}

// parseExpression returns nil for an empty expression.
func parseExpression(source string, schema *Schema) (expression, error) {
	p := &expressionParser{source: source, schema: schema, tokens: tokenize(source)}
	if len(p.tokens) == 0 {
		return nil, nil
	}
	parsed, err := p.choice()
	if err == nil && len(p.tokens) > 0 {
		err = expressionError(source, "Unexpected trailing text")
	}
	return parsed, err
}

func expressionError(source string, message ...string) error {
	return NewRangeError(strings.Join(message, ""), " (in content expression '", source, "')")
}

// tokenize returns the words and all other characters one by one, without the white space.
func tokenize(source string) []string {
	var tokens []string
	for i := 0; i < len(source); {
		end := i
		for end < len(source) && isWord(source[end]) {
			end++
		}
		if end == i {
			char, size := utf8.DecodeRuneInString(source[i:])
			end += size
			if isSpace(char) {
				i = end
				continue
			}
		}
		tokens = append(tokens, source[i:end])
		i = end
	}
	return tokens
}

func isWord(b byte) bool {
	return b >= 'a' && b <= 'z' || b >= 'A' && b <= 'Z' || b >= '0' && b <= '9' || b == '_'
}

// isSpace knows the white space of JavaScript, which is not that of the unicode package.
func isSpace(char rune) bool {
	switch char {
	case ' ', 0xa0, 0x1680, 0x2028, 0x2029, 0x202f, 0x205f, 0x3000, 0xfeff:
		return true
	}
	return char >= '\t' && char <= '\r' || char >= 0x2000 && char <= 0x200a
}

func (p *expressionParser) next() string {
	if len(p.tokens) == 0 {
		return ""
	}
	return p.tokens[0]
}

func (p *expressionParser) eat(token string) bool {
	if p.next() != token {
		return false
	}
	p.tokens = p.tokens[1:]
	return true
}

func (p *expressionParser) choice() (expression, error) {
	var options choice
	for {
		option, err := p.sequence()
		if err != nil {
			return nil, err
		}
		options = append(options, option)
		if !p.eat("|") {
			break
		}
	}
	if len(options) == 1 {
		return options[0], nil
	}
	return options, nil
}

func (p *expressionParser) sequence() (expression, error) {
	var parts sequence
	for {
		part, err := p.subscript()
		if err != nil {
			return nil, err
		}
		parts = append(parts, part)
		if next := p.next(); next == "" || next == ")" || next == "|" {
			break
		}
	}
	if len(parts) == 1 {
		return parts[0], nil
	}
	return parts, nil
}

func (p *expressionParser) subscript() (expression, error) {
	parsed, err := p.atom()
	for err == nil {
		switch {
		case p.eat("+"):
			parsed = plus{parsed}
		case p.eat("*"):
			parsed = star{parsed}
		case p.eat("?"):
			parsed = optional{parsed}
		case p.eat("{"):
			parsed, err = p.repetition(parsed)
		default:
			return parsed, nil
		}
	}
	return nil, err
}

func (p *expressionParser) number() (int, error) {
	token := p.next()
	number, err := strconv.Atoi(token)
	if err != nil || token[0] < '0' || token[0] > '9' {
		return 0, expressionError(p.source, "Expected number, got '", token, "'")
	}
	p.eat(token)
	return number, nil
}

func (p *expressionParser) repetition(inner expression) (expression, error) {
	min, err := p.number()
	if err != nil {
		return nil, err
	}
	max := min
	if p.eat(",") {
		max = unbounded
		if p.next() != "}" {
			if max, err = p.number(); err != nil {
				return nil, err
			}
		}
	}
	if !p.eat("}") {
		return nil, expressionError(p.source, "Unclosed braced range")
	}
	return repeated{min, max, inner}, nil
}

func (p *expressionParser) atom() (expression, error) {
	if p.eat("(") {
		inner, err := p.choice()
		if err == nil && !p.eat(")") {
			err = expressionError(p.source, "Missing closing paren")
		}
		return inner, err
	}
	token := p.next()
	if token == "" || !isWord(token[0]) {
		return nil, expressionError(p.source, "Unexpected token '", token, "'")
	}
	var names choice
	for _, t := range p.resolveName(token) {
		if p.seenNames && p.inline != t.IsInline() {
			return nil, expressionError(p.source, "Mixing inline and block content")
		}
		p.inline, p.seenNames = t.IsInline(), true
		names = append(names, t)
	}
	if len(names) == 0 {
		return nil, expressionError(p.source, "No node type or group '", token, "' found")
	}
	p.eat(token)
	if len(names) == 1 {
		return names[0], nil
	}
	return names, nil
}

// resolveName returns the type with a name, or the types in the group with that name.
func (p *expressionParser) resolveName(name string) []*NodeType {
	if t := p.schema.nodes[name]; t != nil {
		return []*NodeType{t}
	}
	var group []*NodeType
	for _, typeName := range p.schema.nodeNames {
		if t := p.schema.nodes[typeName]; t.isInGroup(name) {
			group = append(group, t)
		}
	}
	return group
}
