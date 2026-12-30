package main

import (
	"strconv"
	"strings"

	"github.com/gopherjs/gopherjs/js"
)

// The driver of libraries/preact/app.mjs: it clicks through the app and reports what the DOM shows.

type input struct {
	*js.Object
	seed    int      `js:"seed"`
	salt    int      `js:"salt"`
	rows    int      `js:"rows"`
	depth   int      `js:"depth"`
	breadth int      `js:"breadth"`
	text    string   `js:"text"`
	repeat  int      `js:"repeat"`
	script  []string `js:"script"`
	detail  bool     `js:"detail"`
}

// Synchronous rendering as act in preact/test-utils does it: Preact hands over its flushes, the driver
// runs them once the event has been dispatched.
var rerender, effects flush

func installScheduler() {
	installHooks()
	options.debounceRendering = func(flush flush) { rerender = flush }
	options.requestAnimationFrame = func(flush flush) { effects = flush }
}

func settle() error {
	for {
		var next flush
		if rerender != nil {
			next, rerender = rerender, nil
		} else if effects != nil {
			next, effects = effects, nil
		} else {
			return nil
		}
		if err := next(); err != nil {
			return err
		}
	}
}

const sampled = 8

type sampledRow struct {
	node domNode
	id   string
}

type session struct {
	*input
	random   *random
	host     domNode
	root     *root
	observer *js.Object
	mounts   int
	out      js.S
}

func newSession(input *input) *session {
	host := document.Call("createElement", "div")
	return &session{
		input:    input,
		random:   &random{uint32(input.seed)},
		host:     host,
		root:     &root{container: host},
		observer: js.Global.Get("MutationObserver").New(func() {}),
	}
}

func (s *session) query(selector string) domNode { return s.host.Call("querySelector", selector) }
func (s *session) queryAll(selector string) *js.Object {
	return s.host.Call("querySelectorAll", selector)
}
func (s *session) tableRows() *js.Object { return s.query("tbody").Get("children") }

func (s *session) mount() error {
	s.mounts++
	hint := "mount " + strconv.Itoa(s.mounts)
	return s.root.render(app.of(&appProps{s.rows, s.depth, s.breadth, hint}))
}

func (s *session) clickAny(selector string) {
	nodes := s.queryAll(selector)
	if nodes.Length() > 0 {
		nodes.Index(s.random.below(nodes.Length())).Call("click")
	}
}

func (s *session) perform(step string) error {
	switch step {
	case "select":
		s.clickAny(".col-md-4 a")
	case "remove":
		s.clickAny(".col-md-1 a")
	case "bump", "toggle", "fuse", "retry":
		s.clickAny("." + step)
	case "type":
		field := s.query("#text")
		field.Set("value", field.Get("value").String()+s.text)
		field.Call("dispatchEvent", js.Global.Get("Event").New("input", js.M{"bubbles": true}))
	case "render":
		return s.mount()
	case "remount":
		if err := s.root.render(nil); err != nil {
			return err
		}
		return s.mount()
	default:
		s.query("#" + step).Call("click")
	}
	return nil
}

func idOf(node domNode) string { return node.Get("firstChild").Get("textContent").String() }

func (s *session) sampleRows() []sampledRow {
	rows := s.tableRows()
	length := rows.Length()
	var samples []sampledRow
	for i := 0; i < sampled && i < length; i++ {
		node := rows.Index(i * length / sampled)
		samples = append(samples, sampledRow{node, idOf(node)})
	}
	return samples
}

func (s *session) report(before []sampledRow) {
	rows := s.tableRows()
	length := rows.Length()
	kept := 0
	for _, sample := range before {
		if sample.node.Get("isConnected").Bool() && idOf(sample.node) == sample.id {
			kept++
		}
	}
	line := js.S{length, kept, s.queryAll(".danger").Length(), len(journal)}
	if length > 0 {
		for _, index := range []int{0, length / 2, length - 1} {
			line = append(line, rows.Index(index).Get("textContent"))
		}
	}
	s.out = append(s.out, line)
	if s.detail {
		s.out = append(s.out, s.host.Get("innerHTML"), describe(s.observer.Call("takeRecords")))
	}
}

func describe(records *js.Object) string {
	var entries []string
	for i := 0; i < records.Length(); i++ {
		record := records.Index(i)
		target := record.Get("target")
		name := target.Get("nodeName").String()
		switch record.Get("type").String() {
		case "childList":
			added, removed := record.Get("addedNodes").Length(), record.Get("removedNodes").Length()
			entries = append(entries, name+"+"+strconv.Itoa(added)+"-"+strconv.Itoa(removed))
		case "attributes":
			entries = append(entries, name+"@"+record.Get("attributeName").String())
		default:
			entries = append(entries, "~"+target.Get("data").String())
		}
	}
	return strings.Join(entries, " ")
}

func (s *session) play() error {
	if err := s.mount(); err != nil {
		return err
	}
	if err := settle(); err != nil {
		return err
	}
	s.report(nil)
	script := s.script
	for repeat := 0; repeat < s.repeat; repeat++ {
		for _, step := range script {
			before := s.sampleRows()
			if err := s.perform(step); err != nil {
				return err
			}
			if err := settle(); err != nil {
				return err
			}
			s.report(before)
		}
	}
	s.out = append(s.out, hashText(0, s.host.Get("innerHTML").String()))
	return nil
}

func (s *session) cleanUp() error {
	defer func() {
		s.observer.Call("disconnect")
		s.host.Call("remove")
	}()
	if err := s.root.render(nil); err != nil {
		return err
	}
	return settle()
}

func (s *session) run() (js.S, error) {
	document.Get("body").Call("appendChild", s.host)
	if s.detail {
		s.observer.Call("observe", s.host,
			js.M{"attributes": true, "characterData": true, "childList": true, "subtree": true})
	}
	err := s.play()
	if cleanUpErr := s.cleanUp(); err == nil {
		err = cleanUpErr
	}
	hash := int32(0)
	for _, entry := range journal {
		hash = hashText(hash, entry)
	}
	s.out = append(s.out, js.S{s.host.Get("childNodes").Length(), len(journal), hash})
	if s.detail {
		s.out = append(s.out, journal)
	}
	return s.out, err
}
