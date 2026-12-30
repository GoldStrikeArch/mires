package scene

import (
	"maps"
	"slices"

	"matrix/excalidraw/src/element"
	"matrix/excalidraw/src/lists"
	"matrix/excalidraw/src/ordered"
)

// IDs is a set of element ids.
type IDs map[string]bool

func IDsOf(elements []*element.Element) IDs {
	ids := IDs{}
	for _, e := range elements {
		ids[e.ID] = true
	}
	return ids
}

// Selection has the selected elements and groups (element/selection.ts and element/groups.ts). A group is
// false when only one element of it is left.
type Selection struct {
	IDs    IDs
	groups *ordered.Map[bool]
}

func NewSelection() Selection { return Selection{IDs{}, ordered.New[bool]()} }

// Select returns a selection of these elements, and of everything in the outermost groups that they are
// in.
func (s Selection) Select(ids IDs, visible []*element.Element) Selection {
	next := Selection{ids, ordered.New[bool]()}
	selected := SelectedElements(visible, ids)
	for _, e := range selected {
		if len(e.GroupIDs) > 0 {
			next.groups.Set(e.GroupIDs[len(e.GroupIDs)-1], true)
		}
	}
	if len(selected) > 0 {
		next.IDs = maps.Clone(ids)
		members := ordered.New[[]string]()
		for _, e := range visible {
			if i := slices.IndexFunc(e.GroupIDs, next.groups.Has); i >= 0 {
				next.IDs[e.ID] = true
				ids, _ := members.Get(e.GroupIDs[i])
				members.Set(e.GroupIDs[i], append(ids, e.ID))
			}
		}
		for i, groupID := range members.Keys() {
			// One element is not a group.
			if len(members.Values()[i]) < 2 {
				next.groups.Set(groupID, false)
			}
		}
	}
	if maps.Equal(s.IDs, next.IDs) {
		next.IDs = s.IDs
	}
	return next
}

// SelectGroup selects a whole group and nothing else as a group.
func (s Selection) SelectGroup(groupID string, visible []*element.Element) Selection {
	next := Selection{s.IDs, ordered.New[bool]()}
	members := ElementsInGroup(visible, groupID)
	if len(members) < 2 {
		return next
	}
	next.groups.Set(groupID, true)
	next.IDs = maps.Clone(s.IDs)
	maps.Copy(next.IDs, IDsOf(members))
	return next
}

func (s Selection) SelectedGroups() []string {
	var ids []string
	for i, id := range s.groups.Keys() {
		if s.groups.Values()[i] {
			ids = append(ids, id)
		}
	}
	return ids
}

func (s Selection) HasGroup(groupID string) bool {
	isSelected, _ := s.groups.Get(groupID)
	return isSelected
}

// SelectedElements returns the selected ones of the elements, in their order.
func SelectedElements(elements []*element.Element, ids IDs) []*element.Element {
	return lists.Filter(elements, func(e *element.Element) bool { return ids[e.ID] })
}

func ElementsInGroup(elements []*element.Element, groupID string) []*element.Element {
	return lists.Filter(elements, func(e *element.Element) bool { return slices.Contains(e.GroupIDs, groupID) })
}

// ElementsInBox returns the elements that are completely in the box.
func ElementsInBox(elements []*element.Element, box *element.Element) []*element.Element {
	outer := box.Coords()
	return lists.Filter(elements, func(e *element.Element) bool {
		inner := e.Bounds()
		return outer.MinX <= inner.MinX && outer.MinY <= inner.MinY &&
			outer.MaxX >= inner.MaxX && outer.MaxY >= inner.MaxY
	})
}
