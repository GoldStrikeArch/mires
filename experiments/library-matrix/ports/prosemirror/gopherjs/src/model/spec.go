package model

// Whitespace says whether a node keeps line breaks.
type Whitespace int

const (
	DefaultWhitespace Whitespace = iota // Pre for code, and Normal for everything else.
	Normal
	Pre
)

// AttributeSpec declares an attribute. Without a default it is required.
type AttributeSpec struct {
	Name     string
	Default  Value
	Validate string // The allowed type names, separated by "|".
}

// NodeSpec is what a node type is made from.
type NodeSpec struct {
	Name                 string
	Content              string // The content expression.
	Marks                string // The allowed marks. Without any, inline content allows all.
	NoMarks              bool
	Group                string
	Inline               bool
	Atom                 bool
	Attrs                []AttributeSpec
	Code                 bool
	Whitespace           Whitespace
	DefiningAsContext    bool
	DefiningForContent   bool
	Defining             bool
	Isolating            bool
	LinebreakReplacement bool
}

// MarkSpec is what a mark type is made from.
type MarkSpec struct {
	Name            string
	Attrs           []AttributeSpec
	NotInclusive    bool
	Excludes        string // The marks to exclude, or only the type itself.
	ExcludesNothing bool
	Group           string
}
