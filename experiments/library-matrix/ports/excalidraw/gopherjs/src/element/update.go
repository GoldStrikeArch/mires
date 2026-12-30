package element

import (
	"slices"

	"matrix/excalidraw/src/geometry"
)

// Update has some properties of an element: a change to it, or one side of a delta. A nil, or an empty
// index, leaves a property out.
type Update struct {
	X, Y            *float64
	Width, Height   *float64
	Angle           *float64
	Points          []geometry.Point
	BackgroundColor *string
	StrokeWidth     *int
	Roundness       *Roundness
	GroupIDs        []string
	Index           string
	IsDeleted       *bool
	Version         *int
	VersionNonce    *int
}

func differs[T comparable](value *T, current T) bool { return value != nil && *value != current }

// changes tells whether the update makes a new version. Lists and a roundness count as a change even
// when they are equal, as objects do in the package.
func (u *Update) changes(e *Element) bool {
	return differs(u.X, e.X) ||
		differs(u.Y, e.Y) ||
		differs(u.Width, e.Width) ||
		differs(u.Height, e.Height) ||
		differs(u.Angle, e.Angle) ||
		u.Points != nil ||
		differs(u.BackgroundColor, e.BackgroundColor) ||
		differs(u.StrokeWidth, e.StrokeWidth) ||
		u.Roundness != nil && (*u.Roundness != Sharp || e.Roundness != Sharp) ||
		u.GroupIDs != nil ||
		u.Index != "" && u.Index != e.Index ||
		differs(u.IsDeleted, e.IsDeleted) ||
		differs(u.Version, e.Version) ||
		differs(u.VersionNonce, e.VersionNonce)
}

// Mutate is mutateElement: it changes the element itself, and its version if anything is different. Only
// gestures and the order use it, and they change nothing but geometry and the index.
func (e *Element) Mutate(u *Update) {
	width, height := u.Width, u.Height
	if u.Points != nil {
		pointsWidth, pointsHeight := SizeOf(u.Points)
		if width == nil {
			width = &pointsWidth
		}
		if height == nil {
			height = &pointsHeight
		}
	}
	isChanged := false
	set := func(target, value *float64) {
		if value != nil && *value != *target {
			*target = *value
			isChanged = true
		}
	}
	set(&e.X, u.X)
	set(&e.Y, u.Y)
	set(&e.Width, width)
	set(&e.Height, height)
	set(&e.Angle, u.Angle)
	if u.Points != nil && !samePoints(e.Points, u.Points) {
		e.Points = u.Points
		isChanged = true
	}
	if u.Index != "" && u.Index != e.Index {
		e.Index = u.Index
		isChanged = true
	}
	if isChanged {
		e.Version++
		e.VersionNonce = NextNonce()
	}
}

func assign[T any](target, value *T) {
	if value != nil {
		*target = *value
	}
}

// With is newElementWith: a new version of the element, or the element itself without a change.
func (e *Element) With(u *Update) *Element {
	if !u.changes(e) {
		return e
	}
	next := e.copy()
	assign(&next.X, u.X)
	assign(&next.Y, u.Y)
	assign(&next.Width, u.Width)
	assign(&next.Height, u.Height)
	assign(&next.Angle, u.Angle)
	if u.Points != nil {
		next.Points = u.Points
	}
	assign(&next.BackgroundColor, u.BackgroundColor)
	assign(&next.StrokeWidth, u.StrokeWidth)
	assign(&next.Roundness, u.Roundness)
	if u.GroupIDs != nil {
		next.GroupIDs = u.GroupIDs
	}
	if u.Index != "" {
		next.Index = u.Index
	}
	assign(&next.IsDeleted, u.IsDeleted)
	next.Version++
	assign(&next.Version, u.Version)
	if u.VersionNonce == nil {
		next.VersionNonce = NextNonce()
	} else {
		next.VersionNonce = *u.VersionNonce
	}
	return next
}

// samePoints never looks at the first point, like the package.
func samePoints(a, b []geometry.Point) bool {
	return len(a) == len(b) && (len(a) == 0 || slices.Equal(a[1:], b[1:]))
}

// SizeOf returns the width and the height of the box around the points.
func SizeOf(points []geometry.Point) (width, height float64) {
	bounds := geometry.BoundsOf(points...)
	return bounds.Width(), bounds.Height()
}
