// acorn 8.19.2's `parse`. Entry of the GopherJS port: parses every source and walks its AST.

package main

import "github.com/gopherjs/gopherjs/js"

func readOptions(input *js.Object) options {
	ecmaVersion := input.Get("ecmaVersion").Int()
	if ecmaVersion >= 2015 {
		ecmaVersion -= 2009
	}
	return options{
		ecmaVersion: ecmaVersion,
		inModule:    input.Get("sourceType").String() == "module",
		locations:   input.Get("locations").Bool(),
		ranges:      input.Get("ranges").Bool(),
		comments:    input.Get("comments").Bool(),
	}
}

func parseSource(source string, opts options, detail bool) *js.Object {
	result := newObject()
	p := newParser(opts, source)
	tree, err := p.parse()
	if err != nil {
		result.Set("ok", false)
		result.Set("message", toJSString(err.message))
		result.Set("pos", err.pos)
		result.Set("line", err.loc.line)
		result.Set("column", err.loc.column)
		result.Set("raisedAt", err.raisedAt)
		return result
	}
	d := newDigest(p.offsets)
	d.node(tree)
	for _, c := range p.collected {
		d.comment(c)
	}
	types := newObject()
	for i, count := range d.counts {
		if count > 0 {
			types.Set(typeNames[i], count)
		}
	}
	result.Set("ok", true)
	result.Set("nodes", d.nodes)
	result.Set("types", types)
	result.Set("comments", len(p.collected))
	result.Set("hash", d.hash)
	if detail {
		comments := make(js.S, len(p.collected))
		for i, c := range p.collected {
			comments[i] = commentJSON(p.offsets, c)
		}
		result.Set("tree", nodeJSON(p.offsets, tree))
		result.Set("commentList", comments)
	}
	return result
}

func run(input *js.Object) *js.Object {
	opts := readOptions(input)
	detail := input.Get("detail").Bool()
	sources := input.Get("sources")
	files := make(js.S, sources.Length())
	for i := range files {
		files[i] = parseSource(fromJSString(sources.Index(i)), opts, detail)
	}
	result := newObject()
	result.Set("files", files)
	return result
}

func main() {
	js.Module.Get("exports").Set("run", run)
}
