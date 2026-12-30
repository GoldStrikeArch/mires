package history

import (
	"slices"

	"matrix/excalidraw/src/element"
)

// One side of a delta has some properties of an element. The package loops over the keys of an object.

// everythingOf returns all properties of an element.
func everythingOf(e *element.Element) *element.Update {
	all := *e
	return &element.Update{
		X:               &all.X,
		Y:               &all.Y,
		Width:           &all.Width,
		Height:          &all.Height,
		Angle:           &all.Angle,
		Points:          all.Points,
		BackgroundColor: &all.BackgroundColor,
		StrokeWidth:     &all.StrokeWidth,
		Roundness:       &all.Roundness,
		GroupIDs:        all.GroupIDs,
		Index:           all.Index,
		IsDeleted:       &all.IsDeleted,
		Version:         &all.Version,
		VersionNonce:    &all.VersionNonce,
	}
}

func changed[T comparable](value, other T) *T {
	if value == other {
		return nil
	}
	return &value
}

func changedList[T comparable](values, others []T) []T {
	if slices.Equal(values, others) {
		return nil
	}
	return values
}

// differences returns the properties of an element that are different in another version.
func differences(e, other *element.Element) *element.Update {
	index := e.Index
	if index == other.Index {
		index = ""
	}
	return &element.Update{
		X:               changed(e.X, other.X),
		Y:               changed(e.Y, other.Y),
		Width:           changed(e.Width, other.Width),
		Height:          changed(e.Height, other.Height),
		Angle:           changed(e.Angle, other.Angle),
		Points:          changedList(e.Points, other.Points),
		BackgroundColor: changed(e.BackgroundColor, other.BackgroundColor),
		StrokeWidth:     changed(e.StrokeWidth, other.StrokeWidth),
		Roundness:       changed(e.Roundness, other.Roundness),
		GroupIDs:        changedList(e.GroupIDs, other.GroupIDs),
		Index:           index,
		IsDeleted:       changed(e.IsDeleted, other.IsDeleted),
		Version:         changed(e.Version, other.Version),
		VersionNonce:    changed(e.VersionNonce, other.VersionNonce),
	}
}

func refreshed[T any](side *T, value T) *T {
	if side == nil {
		return nil
	}
	return &value
}

func refreshedList[T any](side, values []T) []T {
	if side == nil {
		return nil
	}
	return values
}

// refresh returns the same properties as a side has, with the values of the element.
func refresh(side *element.Update, e *element.Element) *element.Update {
	index := e.Index
	if side.Index == "" {
		index = ""
	}
	return &element.Update{
		X:               refreshed(side.X, e.X),
		Y:               refreshed(side.Y, e.Y),
		Width:           refreshed(side.Width, e.Width),
		Height:          refreshed(side.Height, e.Height),
		Angle:           refreshed(side.Angle, e.Angle),
		Points:          refreshedList(side.Points, e.Points),
		BackgroundColor: refreshed(side.BackgroundColor, e.BackgroundColor),
		StrokeWidth:     refreshed(side.StrokeWidth, e.StrokeWidth),
		Roundness:       refreshed(side.Roundness, e.Roundness),
		GroupIDs:        refreshedList(side.GroupIDs, e.GroupIDs),
		Index:           index,
		IsDeleted:       refreshed(side.IsDeleted, e.IsDeleted),
		Version:         refreshed(side.Version, e.Version),
		VersionNonce:    refreshed(side.VersionNonce, e.VersionNonce),
	}
}

func differs[T comparable](a, b *T) bool { return a != nil && b != nil && *a != *b }

func listsDiffer[T comparable](a, b []T) bool { return a != nil && b != nil && !slices.Equal(a, b) }

// isInnerDifferent tells whether any property that both sides have differs.
func isInnerDifferent(a, b *element.Update) bool {
	return differs(a.X, b.X) ||
		differs(a.Y, b.Y) ||
		differs(a.Width, b.Width) ||
		differs(a.Height, b.Height) ||
		differs(a.Angle, b.Angle) ||
		listsDiffer(a.Points, b.Points) ||
		differs(a.BackgroundColor, b.BackgroundColor) ||
		differs(a.StrokeWidth, b.StrokeWidth) ||
		differs(a.Roundness, b.Roundness) ||
		listsDiffer(a.GroupIDs, b.GroupIDs) ||
		a.Index != "" && b.Index != "" && a.Index != b.Index ||
		differs(a.IsDeleted, b.IsDeleted) ||
		differs(a.Version, b.Version) ||
		differs(a.VersionNonce, b.VersionNonce)
}

func isTrue(value *bool) bool { return value != nil && *value }
