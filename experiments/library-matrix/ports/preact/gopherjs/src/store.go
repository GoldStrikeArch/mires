package main

import "slices"

// The table's state: js-framework-benchmark's row data, seeded, with more kinds of reorder.

var (
	storeRandom = &random{}
	nextID      = 1

	adjectives = []string{
		"pretty", "large", "big", "small", "tall", "short", "long", "handsome", "plain", "quaint", "clean",
		"elegant", "easy", "angry", "crazy", "helpful", "mushy", "odd", "unsightly", "adorable", "important",
		"inexpensive", "cheap", "expensive", "fancy", "naïve",
	}
	colours = []string{
		"red", "yellow", "blue", "green", "pink", "brown", "purple", "brown", "white", "black", "orange", "紫色",
	}
	nouns = []string{
		"table", "chair", "house", "bbq", "desk", "car", "pony", "cookie", "sandwich", "burger", "pizza", "mouse",
		"keyboard", "🦊",
	}
)

func seed(value, firstID int) {
	storeRandom = &random{uint32(value)}
	nextID = firstID
}

func pick(words []string) string { return words[storeRandom.below(len(words))] }

func createLabel() string {
	adjective := pick(adjectives)
	colour := pick(colours)
	return adjective + " " + colour + " " + pick(nouns)
}

// Rows are compared by address, so an edited row is a new one.
type row struct {
	id    int
	label string
}

func createRow() *row {
	id := nextID
	nextID++
	return &row{id, createLabel()}
}

func appendRows(rows []*row, count int) []*row {
	rows = slices.Clip(rows)
	for ; count > 0; count-- {
		rows = append(rows, createRow())
	}
	return rows
}

func shuffled[T any](items []T) []T {
	out := slices.Clone(items)
	for i := len(out) - 1; i > 0; i-- {
		j := storeRandom.below(i + 1)
		out[i], out[j] = out[j], out[i]
	}
	return out
}

func sample[T any](items []T, least int) []T {
	all := shuffled(items)
	return all[:least+storeRandom.below(len(items)-least+1)]
}

// A table is immutable; every action returns a new one, by whose address it is compared.
type table struct {
	rows     []*row
	selected int
}

type command string

const (
	commandCreate  command = "create"
	commandAppend  command = "append"
	commandUpdate  command = "update"
	commandEdit    command = "edit"
	commandShuffle command = "shuffle"
	commandSwap    command = "swap"
	commandInsert  command = "insert"
	commandDrop    command = "drop"
	commandReverse command = "reverse"
	commandClear   command = "clear"
)

var commands = []command{
	commandCreate, commandAppend, commandUpdate, commandEdit, commandShuffle, commandSwap, commandInsert,
	commandDrop, commandReverse, commandClear,
}

// An action is a runCommand, a selectRow or a removeRow.
type (
	action     interface{ apply(table *table) *table }
	runCommand struct {
		command command
		count   int
	}
	selectRow struct{ id int }
	removeRow struct{ id int }
)

func reduce(table *table, action action) *table { return action.apply(table) }

func (a selectRow) apply(old *table) *table { return &table{old.rows, a.id} }

func (a removeRow) apply(old *table) *table {
	return &table{filter(old.rows, func(row *row) bool { return row.id != a.id }), old.selected}
}

func (a runCommand) apply(old *table) *table {
	rows := old.rows
	switch a.command {
	case commandCreate:
		return &table{appendRows(nil, a.count), 0}
	case commandAppend:
		rows = appendRows(rows, a.count)
	case commandUpdate:
		rows = slices.Clone(rows)
		for i := 0; i < len(rows); i += 10 {
			rows[i] = &row{rows[i].id, rows[i].label + " !!!"}
		}
	case commandEdit:
		rows = editTenth(rows)
	case commandShuffle:
		rows = shuffled(rows)
	case commandSwap:
		rows = swapped(rows)
	case commandInsert:
		rows = inserted(rows)
	case commandDrop:
		rows = filter(rows, func(*row) bool { return storeRandom.below(10) != 0 })
	case commandReverse:
		rows = slices.Clone(rows)
		slices.Reverse(rows)
	case commandClear:
		return &table{}
	}
	return &table{rows, old.selected}
}

func filter(rows []*row, keep func(row *row) bool) []*row {
	var out []*row
	for _, row := range rows {
		if keep(row) {
			out = append(out, row)
		}
	}
	return out
}

func editTenth(rows []*row) []*row {
	out := slices.Clone(rows)
	for edits := (len(rows) + 9) / 10; edits > 0; edits-- {
		index := storeRandom.below(len(rows))
		out[index] = &row{rows[index].id, createLabel()}
	}
	return out
}

func swapped(rows []*row) []*row {
	if len(rows) < 2 {
		return rows
	}
	out := slices.Clone(rows)
	i := storeRandom.below(len(rows))
	j := storeRandom.below(len(rows))
	out[i], out[j] = rows[j], rows[i]
	return out
}

func inserted(rows []*row) []*row {
	var out []*row
	for _, row := range rows {
		if storeRandom.below(10) == 0 {
			out = append(out, createRow())
		}
		out = append(out, row)
	}
	return append(out, createRow())
}
