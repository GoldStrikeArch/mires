package transform

import "matrix/prosemirror/src/model"

// ReplaceStep replaces a range by a slice. With Structure, it fails when it would overwrite content,
// rather than only open and close tokens.
type ReplaceStep struct {
	From, To  int
	Slice     *model.Slice
	Structure bool
}

func (s *ReplaceStep) ID() string { return "replace" }

func (s *ReplaceStep) Apply(doc *model.Node) (StepResult, error) {
	if s.Structure {
		between, err := contentBetween(doc, s.From, s.To)
		if err != nil {
			return StepResult{}, err
		}
		if between {
			return failed("Structure replace would overwrite content")
		}
	}
	return applyReplace(doc, s.From, s.To, s.Slice)
}

func (s *ReplaceStep) StepMap() *StepMap {
	return newStepMap(mapRange{s.From, s.To - s.From, s.Slice.Size()})
}

func (s *ReplaceStep) Invert(doc *model.Node) (Step, error) {
	old, err := doc.Slice(s.From, s.To, false)
	if err != nil {
		return nil, err
	}
	return &ReplaceStep{From: s.From, To: s.From + s.Slice.Size(), Slice: old}, nil
}

func (s *ReplaceStep) Map(mapping *Mapping) Step {
	to := mapping.MapResult(s.To, -1)
	from := mapping.MapResult(s.From, 1)
	if from.DeletedAcross() && to.DeletedAcross() {
		return nil
	}
	return &ReplaceStep{from.Pos, max(from.Pos, to.Pos), s.Slice, s.Structure}
}

func (s *ReplaceStep) Merge(next Step) Step {
	other, ok := next.(*ReplaceStep)
	if !ok || other.Structure || s.Structure {
		return nil
	}
	if s.From+s.Slice.Size() == other.From && s.Slice.OpenEnd == 0 && other.Slice.OpenStart == 0 {
		return &ReplaceStep{From: s.From, To: s.To + other.To - other.From, Slice: joinSlices(s.Slice, other.Slice)}
	}
	if other.To == s.From && s.Slice.OpenStart == 0 && other.Slice.OpenEnd == 0 {
		return &ReplaceStep{From: other.From, To: s.To, Slice: joinSlices(other.Slice, s.Slice)}
	}
	return nil
}

func joinSlices(before, after *model.Slice) *model.Slice {
	if before.Size()+after.Size() == 0 {
		return model.EmptySlice
	}
	return &model.Slice{
		Content:   before.Content.Append(after.Content),
		OpenStart: before.OpenStart,
		OpenEnd:   after.OpenEnd,
	}
}

func (s *ReplaceStep) JSON() *model.Object {
	json := stepJSON(s, numberField("from", s.From), numberField("to", s.To))
	setSlice(json, s.Slice, s.Structure)
	return json
}

func setSlice(json *model.Object, slice *model.Slice, structure bool) {
	if slice.Size() > 0 {
		json.Set("slice", slice.JSON())
	}
	if structure {
		json.Set("structure", model.Bool(true))
	}
}

func replaceStepFromJSON(schema *model.Schema, json *model.Object) (Step, error) {
	positions, ok := numbers(json, "from", "to")
	if !ok {
		return nil, invalidJSON("ReplaceStep")
	}
	slice, err := schema.SliceFromJSON(json.Get("slice"))
	if err != nil {
		return nil, err
	}
	return &ReplaceStep{positions[0], positions[1], slice, hasStructure(json)}, nil
}

func hasStructure(json *model.Object) bool {
	structure, _ := json.Get("structure").(model.Bool)
	return bool(structure)
}

// ReplaceAroundStep replaces a range but keeps the part between GapFrom and GapTo, which moves to
// Insert in the slice.
type ReplaceAroundStep struct {
	From, To, GapFrom, GapTo int
	Slice                    *model.Slice
	Insert                   int
	Structure                bool
}

func (s *ReplaceAroundStep) ID() string { return "replaceAround" }

func (s *ReplaceAroundStep) Apply(doc *model.Node) (StepResult, error) {
	if s.Structure {
		overwrites, err := contentBetween(doc, s.From, s.GapFrom)
		if err == nil && !overwrites {
			overwrites, err = contentBetween(doc, s.GapTo, s.To)
		}
		if err != nil {
			return StepResult{}, err
		}
		if overwrites {
			return failed("Structure gap-replace would overwrite content")
		}
	}
	gap, err := doc.Slice(s.GapFrom, s.GapTo, false)
	if err != nil {
		return StepResult{}, err
	}
	if gap.OpenStart > 0 || gap.OpenEnd > 0 {
		return failed("Gap is not a flat range")
	}
	inserted, err := s.Slice.InsertAt(s.Insert, gap.Content)
	if err != nil {
		return StepResult{}, err
	}
	if inserted == nil {
		return failed("Content does not fit in gap")
	}
	return applyReplace(doc, s.From, s.To, inserted)
}

func (s *ReplaceAroundStep) StepMap() *StepMap {
	return newStepMap(
		mapRange{s.From, s.GapFrom - s.From, s.Insert},
		mapRange{s.GapTo, s.To - s.GapTo, s.Slice.Size() - s.Insert},
	)
}

func (s *ReplaceAroundStep) Invert(doc *model.Node) (Step, error) {
	old, err := doc.Slice(s.From, s.To, false)
	if err != nil {
		return nil, err
	}
	around, err := old.RemoveBetween(s.GapFrom-s.From, s.GapTo-s.From)
	if err != nil {
		return nil, err
	}
	gap := s.GapTo - s.GapFrom
	return &ReplaceAroundStep{
		From:      s.From,
		To:        s.From + s.Slice.Size() + gap,
		GapFrom:   s.From + s.Insert,
		GapTo:     s.From + s.Insert + gap,
		Slice:     around,
		Insert:    s.GapFrom - s.From,
		Structure: s.Structure,
	}, nil
}

func (s *ReplaceAroundStep) Map(mapping *Mapping) Step {
	from, to := mapping.MapResult(s.From, 1), mapping.MapResult(s.To, -1)
	gapFrom, gapTo := from.Pos, to.Pos
	if s.From != s.GapFrom {
		gapFrom = mapping.Map(s.GapFrom, -1)
	}
	if s.To != s.GapTo {
		gapTo = mapping.Map(s.GapTo, 1)
	}
	if from.DeletedAcross() && to.DeletedAcross() || gapFrom < from.Pos || gapTo > to.Pos || gapFrom > gapTo {
		return nil
	}
	return &ReplaceAroundStep{from.Pos, to.Pos, gapFrom, gapTo, s.Slice, s.Insert, s.Structure}
}

func (s *ReplaceAroundStep) Merge(Step) Step { return nil }

func (s *ReplaceAroundStep) JSON() *model.Object {
	json := stepJSON(s, numberField("from", s.From), numberField("to", s.To),
		numberField("gapFrom", s.GapFrom), numberField("gapTo", s.GapTo), numberField("insert", s.Insert))
	setSlice(json, s.Slice, s.Structure)
	return json
}

func replaceAroundStepFromJSON(schema *model.Schema, json *model.Object) (Step, error) {
	p, ok := numbers(json, "from", "to", "gapFrom", "gapTo", "insert")
	if !ok {
		return nil, invalidJSON("ReplaceAroundStep")
	}
	slice, err := schema.SliceFromJSON(json.Get("slice"))
	if err != nil {
		return nil, err
	}
	return &ReplaceAroundStep{p[0], p[1], p[2], p[3], slice, p[4], hasStructure(json)}, nil
}

// contentBetween reports whether there is more than closing and opening tokens between two
// positions.
func contentBetween(doc *model.Node, from, to int) (bool, error) {
	start, err := doc.Resolve(from)
	if err != nil {
		return false, err
	}
	distance, depth := to-from, start.Depth
	for distance > 0 && depth > 0 && start.IndexAfter(depth) == start.Node(depth).Content.ChildCount() {
		depth--
		distance--
	}
	if distance > 0 {
		next := start.Node(depth).Content.MaybeChild(start.IndexAfter(depth))
		for ; distance > 0; distance-- {
			if next == nil || next.IsLeaf() {
				return true, nil
			}
			next = next.Content.FirstChild()
		}
	}
	return false, nil
}
