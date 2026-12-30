package program

import (
	"matrix/prosemirror/src/model"
	"matrix/prosemirror/src/transform"
)

// hasher folds everything that the session does into one number.
type hasher int32

func (h *hasher) mix(values ...int) {
	for _, value := range values {
		*h = *h*31 + hasher(value)
	}
}

func (h *hasher) text(text model.Text) {
	hash := *h
	for _, unit := range text.Units() {
		hash = hash*31 + hasher(unit)
	}
	*h = hash
}

// name adds an ASCII string.
func (h *hasher) name(name string) {
	hash := *h
	for i := 0; i < len(name); i++ {
		hash = hash*31 + hasher(name[i])
	}
	*h = hash
}

func (h *hasher) value(value model.Value) {
	switch value := value.(type) {
	case model.Number:
		h.mix(int(value))
	case model.String:
		h.text(model.Text(value))
	default:
		h.mix(7)
	}
}

func (h *hasher) attrs(attrs *model.Object) {
	for _, name := range attrs.Names() {
		h.name(name)
		h.value(attrs.Get(name))
	}
}

func (h *hasher) mark(mark *model.Mark) {
	h.name(mark.Type.Name)
	h.attrs(mark.Attrs)
}

func (h *hasher) node(node *model.Node) {
	h.name(node.Type.Name)
	h.attrs(node.Attrs)
	for _, mark := range node.Marks {
		h.mark(mark)
	}
	if node.IsText() {
		h.text(node.Text)
	} else {
		h.fragment(node.Content)
	}
}

func (h *hasher) fragment(fragment *model.Fragment) {
	h.mix(fragment.ChildCount())
	for _, child := range fragment.Children {
		h.node(child)
	}
}

func (h *hasher) slice(slice *model.Slice) {
	h.fragment(slice.Content)
	h.mix(slice.OpenStart, slice.OpenEnd)
}

func (h *hasher) step(step transform.Step) {
	h.name(step.ID())
	h.mix(step.StepMap().Numbers()...)
	switch step := step.(type) {
	case *transform.ReplaceStep:
		h.slice(step.Slice)
		h.mix(step.From, step.To)
	case *transform.ReplaceAroundStep:
		h.slice(step.Slice)
		h.mix(step.From, step.To)
	case *transform.MarkStep:
		h.mark(step.Mark)
		h.mix(step.From, step.To)
	case *transform.MarkSetStep:
		for _, inner := range step.Steps {
			h.step(inner)
		}
	case *transform.NodeMarkStep:
		h.mark(step.Mark)
		h.mix(step.Pos)
	case *transform.AttrStep:
		h.name(step.Attr)
		h.value(step.Value)
	case *transform.DocAttrStep:
		h.name(step.Attr)
		h.value(step.Value)
	}
}
