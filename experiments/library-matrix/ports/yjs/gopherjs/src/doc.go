// yjs/src/utils/Doc.js

package main

// remote is the origin of the updates that come from another peer.
const remote = "remote"

type logEntry struct {
	from   int
	update []byte
}

type updateLog struct {
	entries []*logEntry
}

// listener is the program's update listener, a record instead of a function value: GopherJS makes
// every function that calls a function value resumable.
type listener struct {
	from int
	log  *updateLog
}

func (l *listener) call(update []byte, origin string) {
	if origin != remote {
		l.log.entries = append(l.log.entries, &logEntry{l.from, update})
	}
}

type Doc struct {
	clientID            int
	share               *orderedMap[string, *Type]
	store               *StructStore
	observers           map[string][]*listener
	transaction         *Transaction
	transactionCleanups []*Transaction
	// searchMarkerTimestamp orders the uses of the search markers. It is global in Yjs; only markers
	// of the same type are compared, so one counter per document gives the same order.
	searchMarkerTimestamp int
}

func newDoc(clientID int) *Doc {
	return &Doc{
		clientID:  clientID,
		share:     newOrderedMap[string, *Type](),
		store:     &StructStore{newOrderedMap[int, *structList]()},
		observers: map[string][]*listener{},
	}
}

func (doc *Doc) nextTimestamp() int {
	timestamp := doc.searchMarkerTimestamp
	doc.searchMarkerTimestamp++
	return timestamp
}

func (doc *Doc) on(name string, l *listener) {
	doc.observers[name] = append(doc.observers[name], l)
}

// emit calls the listeners of an event; only "update" has a message and an origin.
func (doc *Doc) emit(name string, update []byte, origin string) {
	for _, l := range doc.observers[name] {
		l.call(update, origin)
	}
}

// get returns the root type name, which is created on its first use.
func (doc *Doc) get(name string, ref typeRef) *Type {
	t := doc.share.get(name)
	if t == nil {
		t = newType(ref)
		t.integrate(doc, nil)
		doc.share.set(name, t)
	}
	if t.ref != ref {
		panic("Type with the name " + name + " has another constructor")
	}
	return t
}

// opened returns the root type an update names. The program opens every root type before it applies
// an update.
func (doc *Doc) opened(name string) *Type {
	t := doc.share.get(name)
	if t == nil {
		panic("unknown root type " + name)
	}
	return t
}

func (doc *Doc) findRootTypeKey(t *Type) string {
	for _, e := range doc.share.entries {
		if e.value == t {
			return e.key
		}
	}
	panic("not a root type")
}
