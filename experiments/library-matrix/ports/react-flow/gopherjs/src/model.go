// A port of the rendering core of React Flow: the records of @xyflow/system.
package main

import (
	"math"

	"github.com/gopherjs/gopherjs/js"
)

type position string

const (
	positionLeft   position = "left"
	positionTop    position = "top"
	positionRight  position = "right"
	positionBottom position = "bottom"
)

type handleKind string

const (
	handleSource handleKind = "source"
	handleTarget handleKind = "target"
)

type connectionMode string

const connectionStrict connectionMode = "strict"

type zIndexMode string

const (
	zIndexBasic  zIndexMode = "basic"
	zIndexManual zIndexMode = "manual"
)

// flag is an optional bool; the zero value is unset.
type flag uint8

const (
	unset flag = iota
	no
	yes
)

func flagOf(value bool) flag {
	if value {
		return yes
	}
	return no
}

// The helpers of flag and number are functions, because GopherJS allocates a wrapper object for a
// method call on a basic type.

func flagOr(f flag, other bool) bool {
	if f == unset {
		return other
	}
	return f == yes
}

// number is an optional float64; absent is NaN, so that a record needs no pointer per number.
type number float64

var absent = number(math.NaN())

func isSet(n number) bool { return n == n }

func numberOr(n number, other float64) float64 {
	if n != n {
		return other
	}
	return float64(n)
}

type xyPosition struct{ x, y float64 }
type dimensions struct{ width, height float64 }
type measured struct{ width, height number }
type rect struct{ x, y, width, height float64 }
type box struct{ x, y, x2, y2 float64 }
type transform struct{ x, y, zoom float64 }
type coordinateExtent struct{ min, max *xyPosition }
type nodeData struct {
	label    string
	snapshot *js.Object
}

func newNodeData(label string) *nodeData {
	data := &nodeData{label: label}
	data.snapshot = js.MakeWrapper(data)
	return data
}

// nodeHandle is a handle as the user gives it; a nil id is absent.
type nodeHandle struct {
	id            *string
	kind          handleKind
	position      position
	x, y          float64
	width, height number
}

type handleBounds struct {
	id            *string
	width, height float64
	nodeID        string
	x, y          float64
	position      position
	kind          handleKind
}

type nodeHandleBounds struct{ source, target []*handleBounds }

// flowNode is the user's node, and with internals the store's node: a copy of all fields of the
// user's node, its measured size and what the store derives. Only applyTo changes a node, on a copy.
type flowNode struct {
	id                                                      string
	position                                                *xyPosition
	data                                                    *nodeData
	width, height                                           number
	handles                                                 []*nodeHandle
	measured                                                *measured
	selected, draggable, selectable, connectable, focusable flag
	dragging, hidden                                        bool
	parentID                                                *string
	zIndex                                                  number
	internals                                               *internals
	snapshot                                                *js.Object
}

func (n *flowNode) identity() *js.Object {
	if n == nil {
		return nil
	}
	return n.snapshot
}

type internals struct {
	positionAbsolute *xyPosition
	handleBounds     *nodeHandleBounds
	z                float64
	userNode         *flowNode
	isParent         bool
}

type flowEdge struct {
	id, source, target              string
	sourceHandle, targetHandle      *string
	selected, selectable, focusable flag
	zIndex, interactionWidth        number
	snapshot                        *js.Object
}

type connection struct {
	edgeID, source, target     string
	sourceHandle, targetHandle *string
}

type (
	nodeLookup       = orderedMap[*flowNode]
	parentLookup     = orderedMap[*nodeLookup]
	edgeLookup       = orderedMap[*flowEdge]
	connections      = orderedMap[*connection]
	connectionLookup = orderedMap[*connections]
)

// Lists that cross React or are compared by identity are pointers to structs: a Go slice has no
// identity.
type (
	nodeList struct{ items []*flowNode }
	edgeList struct{ items []*flowEdge }
	idList   struct{ items []string }
)
