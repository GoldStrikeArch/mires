package program

import (
	"slices"
	"strconv"

	"matrix/excalidraw/src/element"
	"matrix/excalidraw/src/geometry"
	"matrix/excalidraw/src/gesture"
	"matrix/excalidraw/src/lists"
	"matrix/excalidraw/src/scene"
)

const hitThreshold = 10

// editor has the pointer and menu actions of the editor over one scene, as in editor.mjs of the
// reference. Each returns the elements it hit or changed.
type editor struct {
	scene     *scene.Scene
	random    *mulberry32
	generator *generator
	input     Input
	selection scene.Selection
	groups    int
}

func (ed *editor) selected() []*element.Element {
	return scene.SelectedElements(ed.scene.Visible(), ed.selection.IDs)
}

func (ed *editor) choose(ids scene.IDs) { ed.selection = ed.selection.Select(ids, ed.scene.Visible()) }

func (ed *editor) clearSelection() { ed.choose(scene.IDs{}) }

// grab returns the selection, or clicks on some element when there is none.
func (ed *editor) grab() []*element.Element {
	if len(ed.selected()) == 0 {
		ed.choose(scene.IDs{pick(ed.random, ed.scene.Visible()).ID: true})
	}
	return ed.selected()
}

// originals returns what pointer down keeps for the length of a gesture.
func (ed *editor) originals() *element.Map {
	originals := element.MapOf(nil)
	for _, e := range ed.scene.Visible() {
		originals.Set(e.ID, e.DeepCopy())
	}
	return originals
}

func (ed *editor) pointNearElement() geometry.Point {
	random := ed.random
	anywhere := geometry.Point{X: random.next() * ed.input.Spread, Y: random.next() * ed.input.Spread}
	if random.isOneIn(4) {
		return anywhere
	}
	near := pick(random, ed.scene.Visible())
	return geometry.Point{
		X: near.X + (random.next()*1.2-0.1)*near.Width,
		Y: near.Y + (random.next()*1.2-0.1)*near.Height,
	}
}

func (ed *editor) click() []*element.Element {
	point := ed.pointNearElement()
	hits := lists.Filter(ed.scene.Visible(), func(e *element.Element) bool { return e.IsHit(point, hitThreshold) })
	var target *element.Element
	if len(hits) > 0 {
		target = hits[len(hits)-1]
	}
	// A hit in the margin of the top element gives way to the one below it.
	if len(hits) > 1 && !target.IsHit(point, hitThreshold/2) {
		target = hits[len(hits)-2]
	}
	extend := ed.random.isOneIn(3)
	if target != nil {
		ids := scene.IDs{target.ID: true}
		if extend {
			for id := range ed.selection.IDs {
				ids[id] = true
			}
		}
		ed.choose(ids)
	} else if !extend {
		ed.clearSelection()
	}
	return hits
}

func (ed *editor) marquee() []*element.Element {
	box := element.New(element.Element{
		ID:          "selection",
		Kind:        element.Selection,
		X:           ed.random.next() * ed.input.Spread,
		Y:           ed.random.next() * ed.input.Spread,
		Width:       ed.random.next() * ed.input.Marquee,
		Height:      ed.random.next() * ed.input.Marquee,
		StrokeStyle: element.Solid,
	})
	ed.choose(scene.IDsOf(scene.ElementsInBox(ed.scene.Visible(), box)))
	return ed.selected()
}

func (ed *editor) drag() []*element.Element {
	elements, originals := ed.grab(), ed.originals()
	gridSize := 0.0
	if ed.random.isOneIn(4) {
		gridSize = 20
	}
	var offset geometry.Point
	for i := 0; i < ed.input.Moves; i++ {
		offset = offset.Add(geometry.Point{X: (ed.random.next() - 0.5) * 80, Y: (ed.random.next() - 0.5) * 80})
		gesture.Drag(ed.scene, elements, originals, offset, gridSize)
	}
	return elements
}

type transformation func(
	elements []*element.Element, originals *element.Map, pointer, center geometry.Point, modifiers gesture.Modifiers,
)

func (ed *editor) transform(apply transformation) []*element.Element {
	elements, originals := ed.grab(), ed.originals()
	center := element.CommonBounds(elements).Middle()
	modifiers := gesture.Modifiers{
		DiscreteAngle: ed.random.isOneIn(4),
		FromCenter:    ed.random.isOneIn(4),
		KeepRatio:     ed.random.isOneIn(3),
	}
	for i := 0; i < ed.input.Moves; i++ {
		offset := geometry.Point{X: (ed.random.next() - 0.5) * 600, Y: (ed.random.next() - 0.5) * 600}
		apply(elements, originals, center.Add(offset), center, modifiers)
	}
	return elements
}

func (ed *editor) resize() []*element.Element {
	handle := pick(ed.random, gesture.Handles)
	return ed.transform(func(
		elements []*element.Element, originals *element.Map, pointer, _ geometry.Point, modifiers gesture.Modifiers,
	) {
		gesture.Resize(ed.scene, elements, originals, handle, pointer, modifiers)
	})
}

func (ed *editor) rotate() []*element.Element {
	return ed.transform(func(
		elements []*element.Element, originals *element.Map, pointer, center geometry.Point, modifiers gesture.Modifiers,
	) {
		gesture.Rotate(ed.scene, elements, originals, pointer, center, modifiers)
	})
}

func (ed *editor) isOneGroup(elements []*element.Element) bool {
	groups := ed.selection.SelectedGroups()
	if len(groups) != 1 {
		return false
	}
	members := scene.IDsOf(scene.ElementsInGroup(ed.scene.Elements(), groups[0]))
	return !slices.ContainsFunc(elements, func(e *element.Element) bool { return !members[e.ID] })
}

// updated returns all elements, with changed ones in place of those with these ids.
func (ed *editor) updated(ids scene.IDs, change func(*element.Element) *element.Update) []*element.Element {
	next := slices.Clone(ed.scene.Elements())
	for i, e := range next {
		if ids[e.ID] {
			next[i] = e.With(change(e))
		}
	}
	return next
}

func (ed *editor) group() []*element.Element {
	elements := ed.grab()
	if len(elements) < 2 || ed.isOneGroup(elements) {
		return nil
	}
	groupID := "g" + strconv.Itoa(ed.groups)
	ed.groups++
	grouped := ed.updated(scene.IDsOf(elements), func(e *element.Element) *element.Update {
		return &element.Update{GroupIDs: append(slices.Clone(e.GroupIDs), groupID)}
	})
	// The group takes the place of its highest element.
	members := scene.ElementsInGroup(grouped, groupID)
	last := slices.Index(grouped, members[len(members)-1])
	below := lists.Filter(grouped[:last], func(e *element.Element) bool { return !slices.Contains(e.GroupIDs, groupID) })
	reordered := lists.Concat(below, members, grouped[last+1:])
	scene.SyncMovedIndices(reordered, element.MapOf(members))
	ed.scene.ReplaceAll(reordered)
	ed.selection = ed.selection.SelectGroup(groupID, ed.scene.Visible())
	return ed.selected()
}

func (ed *editor) ungroup() []*element.Element {
	if len(ed.selection.SelectedGroups()) == 0 {
		return nil
	}
	elements := ed.selected()
	next := slices.Clone(ed.scene.Elements())
	for i, e := range next {
		groupIDs := slices.DeleteFunc(slices.Clone(e.GroupIDs), ed.selection.HasGroup)
		if len(groupIDs) != len(e.GroupIDs) {
			next[i] = e.With(&element.Update{GroupIDs: groupIDs})
		}
	}
	ed.scene.ReplaceAll(next)
	ed.choose(ed.selection.IDs)
	return elements
}

func (ed *editor) reorder() []*element.Element {
	ed.grab()
	elements, ids := ed.scene.Elements(), ed.selection.IDs
	// One step is the common case: it is the one that makes the indices longer.
	switch ed.random.below(6) {
	case 0, 2:
		elements = scene.MoveByOne(elements, ids, scene.Left)
	case 1, 3:
		elements = scene.MoveByOne(elements, ids, scene.Right)
	case 4:
		elements = scene.MoveToEnd(elements, ids, scene.Left)
	default:
		elements = scene.MoveToEnd(elements, ids, scene.Right)
	}
	ed.scene.ReplaceAll(elements)
	return ed.selected()
}

func (ed *editor) create() []*element.Element {
	e := ed.generator.element()
	// Mostly right below the selection, which makes the indices longer; otherwise on top.
	if selected := ed.selected(); len(selected) > 0 && !ed.random.isOneIn(8) {
		ed.scene.InsertAt(e, ed.scene.PositionOf(selected[0].ID))
	} else {
		ed.scene.Insert(e)
	}
	ed.choose(scene.IDs{e.ID: true})
	return []*element.Element{e}
}

func (ed *editor) restyle() []*element.Element {
	ed.grab()
	var change func(*element.Element) *element.Update
	switch ed.random.below(3) {
	case 0:
		color := pick(ed.random, backgroundColors)
		change = func(*element.Element) *element.Update { return &element.Update{BackgroundColor: &color} }
	case 1:
		strokeWidth := 1 + ed.random.below(4)
		change = func(*element.Element) *element.Update { return &element.Update{StrokeWidth: &strokeWidth} }
	default:
		isRound := ed.random.isOneIn(2)
		change = func(e *element.Element) *element.Update {
			roundness := element.Sharp
			if isRound {
				roundness = roundnessOf(e.Kind)
			}
			return &element.Update{Roundness: &roundness}
		}
	}
	ed.scene.ReplaceAll(ed.updated(ed.selection.IDs, change))
	return ed.selected()
}

func (ed *editor) remove() []*element.Element {
	elements := ed.grab()
	isDeleted := true
	ed.scene.ReplaceAll(ed.updated(ed.selection.IDs, func(*element.Element) *element.Update {
		return &element.Update{IsDeleted: &isDeleted}
	}))
	ed.clearSelection()
	return elements
}
