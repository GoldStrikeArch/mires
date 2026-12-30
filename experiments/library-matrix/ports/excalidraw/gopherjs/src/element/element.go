// Package element has the elements of a scene: how they change, their bounds and their hit tests.
package element

import (
	"slices"
	"strings"

	"matrix/excalidraw/src/geometry"
	"matrix/excalidraw/src/ordered"
)

type Kind string

const (
	Rectangle Kind = "rectangle"
	Diamond   Kind = "diamond"
	Ellipse   Kind = "ellipse"
	Line      Kind = "line"
	Arrow     Kind = "arrow"
	Freedraw  Kind = "freedraw"
	Selection Kind = "selection"
)

type StrokeStyle string

const (
	Solid  StrokeStyle = "solid"
	Dashed StrokeStyle = "dashed"
	Dotted StrokeStyle = "dotted"
)

// Roundness is the package's roundness type; Sharp is its null.
type Roundness int

const (
	Sharp        Roundness = 0
	Proportional Roundness = 2
	Adaptive     Roundness = 3
)

// Element is shared by the scene, its maps and a gesture. A gesture changes geometry in place, and a
// reordering the index; any other change makes a new element. The lists are never nil.
type Element struct {
	ID              string
	Kind            Kind
	X, Y            float64
	Width, Height   float64
	Angle           float64
	StrokeColor     string
	BackgroundColor string
	FillStyle       string
	StrokeWidth     int
	StrokeStyle     StrokeStyle
	Roughness       int
	Opacity         int
	Roundness       Roundness
	GroupIDs        []string
	Index           string // Empty until the element is in a scene.
	Seed            int
	Version         int
	VersionNonce    int
	IsDeleted       bool
	Points          []geometry.Point // Relative to the position; empty for boxes.

	computed computed
}

// New returns an element with its own seed and defaults for what is not in the properties.
func New(properties Element) *Element {
	e := &properties
	e.StrokeColor = "#1e1e1e"
	e.FillStyle = "solid"
	e.Opacity = 100
	e.Seed = NextNonce()
	e.Version = 1
	if e.GroupIDs == nil {
		e.GroupIDs = []string{}
	}
	if e.Points == nil {
		e.Points = []geometry.Point{}
	}
	return e
}

func (e *Element) Position() geometry.Point { return geometry.Point{X: e.X, Y: e.Y} }
func (e *Element) IsLinear() bool           { return e.Kind == Line || e.Kind == Arrow }
func (e *Element) HasPoints() bool          { return e.IsLinear() || e.Kind == Freedraw }

func (e *Element) isTransparent() bool {
	color := e.BackgroundColor
	return len(color) == 5 && strings.HasSuffix(color, "0") ||
		len(color) == 9 && strings.HasSuffix(color, "00") ||
		color == "transparent"
}

// copy returns a new element. Nothing is computed for it yet.
func (e *Element) copy() *Element {
	next := *e
	next.computed = computed{}
	return &next
}

// DeepCopy returns a copy that shares no list with the element.
func (e *Element) DeepCopy() *Element {
	next := e.copy()
	next.GroupIDs = slices.Clone(e.GroupIDs)
	next.Points = slices.Clone(e.Points)
	return next
}

func (e *Element) WithIndex(index string) *Element {
	next := e.copy()
	next.Index = index
	return next
}

// Map has elements by id, in the order of insertion.
type Map = ordered.Map[*Element]

func MapOf(elements []*Element) *Map {
	m := ordered.New[*Element]()
	for _, e := range elements {
		m.Set(e.ID, e)
	}
	return m
}
