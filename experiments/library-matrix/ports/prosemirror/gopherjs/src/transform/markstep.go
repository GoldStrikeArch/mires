package transform

import "matrix/prosemirror/src/model"

// MarkChange says what a mark step does.
type MarkChange int

const (
	AddMark MarkChange = iota
	RemoveMark
)

func (c MarkChange) apply(mark *model.Mark, set []*model.Mark) []*model.Mark {
	if c == AddMark {
		return mark.AddToSet(set)
	}
	return mark.RemoveFromSet(set)
}

// MarkStep changes one mark on the inline content of a range.
type MarkStep struct {
	Change   MarkChange
	From, To int
	Mark     *model.Mark
}

func (s *MarkStep) ID() string {
	if s.Change == AddMark {
		return "addMark"
	}
	return "removeMark"
}

func (s *MarkStep) Apply(doc *model.Node) (StepResult, error) {
	old, err := doc.Slice(s.From, s.To, false)
	if err != nil {
		return StepResult{}, err
	}
	start, err := doc.Resolve(s.From)
	if err != nil {
		return StepResult{}, err
	}
	parent := start.Node(start.SharedDepth(s.To))
	slice := &model.Slice{Content: s.mapFragment(old.Content, parent), OpenStart: old.OpenStart, OpenEnd: old.OpenEnd}
	return applyReplace(doc, s.From, s.To, slice)
}

// mapFragment changes the marks of the inline nodes at any depth.
func (s *MarkStep) mapFragment(fragment *model.Fragment, parent *model.Node) *model.Fragment {
	mapped := make([]*model.Node, len(fragment.Children))
	for i, child := range fragment.Children {
		if child.Content.Size > 0 {
			child = child.Copy(s.mapFragment(child.Content, child))
		}
		if child.Type.IsInline() && s.appliesTo(child, parent) {
			child = child.WithMarks(s.Change.apply(s.Mark, child.Marks))
		}
		mapped[i] = child
	}
	return model.NewFragment(mapped...)
}

func (s *MarkStep) appliesTo(node, parent *model.Node) bool {
	return s.Change == RemoveMark || node.Type.IsAtom() && parent.Type.AllowsMarkType(s.Mark.Type)
}

func (s *MarkStep) StepMap() *StepMap { return EmptyMap }

func (s *MarkStep) Invert(doc *model.Node) (Step, error) {
	steps := s.inverse(doc)
	if len(steps) == 1 {
		return steps[0], nil
	}
	return &MarkSetStep{steps}, nil
}

func (s *MarkStep) inverse(doc *model.Node) []*MarkStep {
	var steps []*MarkStep
	doc.NodesBetween(s.From, s.To, func(node *model.Node, pos int, _ *model.Node) bool {
		if !node.Type.IsInline() || !node.Type.IsAtom() {
			return true
		}
		from, to := max(s.From, pos), min(s.To, pos+node.Size())
		if s.Change == RemoveMark {
			if s.Mark.IsInSet(node.Marks) {
				steps = pushMarkStep(steps, AddMark, from, to, s.Mark)
			}
			return true
		}
		added := s.Mark.AddToSet(node.Marks)
		if model.SameMarkSet(added, node.Marks) {
			return true
		}
		steps = pushMarkStep(steps, RemoveMark, from, to, s.Mark)
		for _, old := range node.Marks {
			if !old.IsInSet(added) {
				steps = pushMarkStep(steps, AddMark, from, to, old)
			}
		}
		return true
	})
	return steps
}

// pushMarkStep adds a step, or extends the last one when the new one is of the same kind and starts
// at its end.
func pushMarkStep(steps []*MarkStep, change MarkChange, from, to int, mark *model.Mark) []*MarkStep {
	if len(steps) > 0 {
		last := steps[len(steps)-1]
		if last.Change == change && last.To == from && last.Mark.Equal(mark) {
			steps[len(steps)-1] = &MarkStep{change, last.From, to, mark}
			return steps
		}
	}
	return append(steps, &MarkStep{change, from, to, mark})
}

func (s *MarkStep) mapped(mapping *Mapping) *MarkStep {
	from, to := mapping.Map(s.From, 1), mapping.Map(s.To, -1)
	if from >= to {
		return nil
	}
	return &MarkStep{s.Change, from, to, s.Mark}
}

func (s *MarkStep) Map(mapping *Mapping) Step {
	if mapped := s.mapped(mapping); mapped != nil {
		return mapped
	}
	return nil
}

func (s *MarkStep) Merge(next Step) Step {
	other, ok := next.(*MarkStep)
	if ok && other.Change == s.Change && other.Mark.Equal(s.Mark) && s.From <= other.To && s.To >= other.From {
		return &MarkStep{s.Change, min(s.From, other.From), max(s.To, other.To), s.Mark}
	}
	return nil
}

func (s *MarkStep) JSON() *model.Object {
	return stepJSON(s, model.Field{Name: "mark", Value: s.Mark.JSON()}, numberField("from", s.From), numberField("to", s.To))
}

func addMarkStepFromJSON(schema *model.Schema, json *model.Object) (Step, error) {
	return markStepFromJSON(schema, json, AddMark)
}

func removeMarkStepFromJSON(schema *model.Schema, json *model.Object) (Step, error) {
	return markStepFromJSON(schema, json, RemoveMark)
}

func markStepFromJSON(schema *model.Schema, json *model.Object, change MarkChange) (Step, error) {
	positions, ok := numbers(json, "from", "to")
	if !ok {
		if change == AddMark {
			return nil, invalidJSON("AddMarkStep")
		}
		return nil, invalidJSON("RemoveMarkStep")
	}
	mark, err := schema.MarkFromJSON(json.Get("mark"))
	if err != nil {
		return nil, err
	}
	return &MarkStep{change, positions[0], positions[1], mark}, nil
}

// MarkSetStep applies several mark steps as one. None of them moves a position.
type MarkSetStep struct{ Steps []*MarkStep }

func (s *MarkSetStep) ID() string { return "markSet" }

func (s *MarkSetStep) Apply(doc *model.Node) (StepResult, error) {
	result := StepResult{Doc: doc}
	for _, step := range s.Steps {
		var err error
		if result, err = step.Apply(result.Doc); err != nil || result.Failed != nil {
			return result, err
		}
	}
	return result, nil
}

func (s *MarkSetStep) StepMap() *StepMap { return EmptyMap }

func (s *MarkSetStep) Invert(doc *model.Node) (Step, error) {
	var steps []*MarkStep
	for _, step := range s.Steps {
		steps = append(steps, step.inverse(doc)...)
	}
	return &MarkSetStep{steps}, nil
}

func (s *MarkSetStep) Map(mapping *Mapping) Step {
	var steps []*MarkStep
	for _, step := range s.Steps {
		if mapped := step.mapped(mapping); mapped != nil {
			steps = append(steps, mapped)
		}
	}
	if steps == nil {
		return nil
	}
	return &MarkSetStep{steps}
}

func (s *MarkSetStep) Merge(Step) Step { return nil }

func (s *MarkSetStep) JSON() *model.Object {
	steps := make(model.Array, len(s.Steps))
	for i, step := range s.Steps {
		steps[i] = step.JSON()
	}
	return stepJSON(s, model.Field{Name: "steps", Value: steps})
}

func markSetStepFromJSON(schema *model.Schema, json *model.Object) (Step, error) {
	items, ok := json.Get("steps").(model.Array)
	for _, item := range items {
		step, _ := item.(*model.Object)
		id, _ := step.Name("stepType")
		ok = ok && (id == "addMark" || id == "removeMark")
	}
	if !ok {
		return nil, model.NewRangeError("Invalid JSON for MarkSetStep")
	}
	set := &MarkSetStep{}
	for _, item := range items {
		step, err := StepFromJSON(schema, item)
		if err != nil {
			return nil, err
		}
		set.Steps = append(set.Steps, step.(*MarkStep))
	}
	return set, nil
}

// NodeMarkStep changes one mark of the node after Pos.
type NodeMarkStep struct {
	Change MarkChange
	Pos    int
	Mark   *model.Mark
}

func (s *NodeMarkStep) ID() string {
	if s.Change == AddMark {
		return "addNodeMark"
	}
	return "removeNodeMark"
}

func (s *NodeMarkStep) Apply(doc *model.Node) (StepResult, error) {
	node, err := doc.NodeAt(s.Pos)
	if err != nil {
		return StepResult{}, err
	}
	if node == nil {
		return failed("No node at mark step's position")
	}
	updated, err := node.Type.Create(node.Attrs, model.EmptyFragment, s.Change.apply(s.Mark, node.Marks))
	if err != nil {
		return StepResult{}, err
	}
	return replaceNode(doc, s.Pos, updated)
}

func (s *NodeMarkStep) StepMap() *StepMap { return EmptyMap }

func (s *NodeMarkStep) Invert(doc *model.Node) (Step, error) {
	node, err := doc.NodeAt(s.Pos)
	if err != nil {
		return nil, err
	}
	if s.Change == RemoveMark {
		if node == nil || !s.Mark.IsInSet(node.Marks) {
			return s, nil
		}
		return &NodeMarkStep{AddMark, s.Pos, s.Mark}, nil
	}
	if node != nil {
		added := s.Mark.AddToSet(node.Marks)
		if len(added) == len(node.Marks) {
			for _, old := range node.Marks {
				if !old.IsInSet(added) {
					return &NodeMarkStep{AddMark, s.Pos, old}, nil
				}
			}
			return s, nil
		}
	}
	return &NodeMarkStep{RemoveMark, s.Pos, s.Mark}, nil
}

func (s *NodeMarkStep) Map(mapping *Mapping) Step {
	if pos, ok := mapNodePos(mapping, s.Pos); ok {
		return &NodeMarkStep{s.Change, pos, s.Mark}
	}
	return nil
}

func (s *NodeMarkStep) Merge(Step) Step { return nil }

func (s *NodeMarkStep) JSON() *model.Object {
	return stepJSON(s, numberField("pos", s.Pos), model.Field{Name: "mark", Value: s.Mark.JSON()})
}

func addNodeMarkStepFromJSON(schema *model.Schema, json *model.Object) (Step, error) {
	return nodeMarkStepFromJSON(schema, json, AddMark)
}

func removeNodeMarkStepFromJSON(schema *model.Schema, json *model.Object) (Step, error) {
	return nodeMarkStepFromJSON(schema, json, RemoveMark)
}

func nodeMarkStepFromJSON(schema *model.Schema, json *model.Object, change MarkChange) (Step, error) {
	positions, ok := numbers(json, "pos")
	if !ok {
		if change == AddMark {
			return nil, invalidJSON("AddNodeMarkStep")
		}
		return nil, invalidJSON("RemoveNodeMarkStep")
	}
	mark, err := schema.MarkFromJSON(json.Get("mark"))
	if err != nil {
		return nil, err
	}
	return &NodeMarkStep{change, positions[0], mark}, nil
}
