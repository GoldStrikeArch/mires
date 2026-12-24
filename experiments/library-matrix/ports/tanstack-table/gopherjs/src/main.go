// Entry of the GopherJS port: the seeded program of libraries/tanstack-table/reference.mjs. The
// input is read through *js.Object; the steps are slices that GopherJS converts to JS arrays.

package main

import (
	"math"
	"strconv"

	"github.com/gopherjs/gopherjs/js"
)

// random is mulberry32: a seeded generator of [0, 1).
type random struct{ state uint32 }

func (r *random) next() float64 {
	r.state += 0x6d2b79f5
	s := r.state
	t := (s ^ s>>15) * (1 | s)
	t = (t + (t^t>>7)*(61|t)) ^ t
	return float64(t^t>>14) / 4294967296
}

func (r *random) int(n int) int { return int(r.next() * float64(n)) }

func pick[T any](r *random, items []T) T { return items[r.int(len(items))] }

// mixNumber is `(Math.imul(hash, 31) + value) | 0` for a value that may be fractional. math.Trunc is
// wrong beyond int32 in GopherJS.
func mixNumber(hash int32, value float64) int32 {
	sum := float64(hash*31) + value
	if sum < 0 {
		sum = math.Ceil(sum)
	} else {
		sum = math.Floor(sum)
	}
	return int32(sum - 4294967296*math.Floor((sum+2147483648)/4294967296))
}

func mixString(hash int32, text string) int32 {
	for i := 0; i < len(text); i++ {
		hash = hash*31 + int32(text[i])
	}
	return hash
}

var (
	firstNames = []string{
		"Ada", "Alan", "Barbara", "Claude", "Dennis", "Donald", "Edsger", "Frances", "Grace", "Guido", "Hedy",
		"Jean", "John", "Karen", "Katherine", "Ken", "Leslie", "Linus", "Margaret", "Niklaus", "Radia", "Robin",
		"Shafi", "Tony",
	}
	lastNames = []string{
		"Allen", "Backus", "Dijkstra", "Goldwasser", "Hamilton", "Hoare", "Hopper", "Johnson", "Kernighan",
		"Knuth", "Lamarr", "Lamport", "Liskov", "Lovelace", "Milner", "Perlman", "Ritchie", "Shannon",
		"Thompson", "Torvalds", "Turing", "Wirth",
	}
	statuses  = []string{"relationship", "complicated", "single"}
	regions   = []string{"north", "south", "east", "west", "central", "coast", "island"}
	searches  = []string{"an", "er", "th", "on", "li", "gr", "zz", "a1", "7"}
	groupings = [][]string{
		{"status"},
		{"region"},
		{"region", "status"},
		{"status", "region", "firstName"},
	}
	columns = []*Column{
		{0, "firstName", sortText, includesString, aggregateUniqueCount, true, 1, false},
		{1, "lastName", sortText, includesString, aggregateCount, true, 1, false},
		{2, "code", sortAlphanumeric, startsWith, aggregateFirst, true, 1, false},
		{3, "age", sortBasic, inNumberRange, aggregateMean, false, 1, false},
		{4, "visits", sortBasic, inNumberRange, aggregateSum, false, 1, false},
		{5, "progress", sortBasic, inNumberRange, aggregateMedian, false, 1, false},
		{6, "status", sortText, equalsString, aggregateCount, true, 1, false},
		{7, "region", sortText, equalsString, aggregateMax, true, 1, false},
	}
)

// makePerson makes one value per column, in the order of columns.
func makePerson(r *random) []*Cell {
	firstName := text(pick(r, firstNames))
	lastName := text(pick(r, lastNames))
	letter := r.int(8)
	code := "abcdefgh"[letter:letter+1] + strconv.Itoa(r.int(400)) + "-" + strconv.Itoa(r.int(30))
	age := undefined
	if r.int(40) != 0 {
		age = number(float64(18 + r.int(60)))
	}
	visits := number(float64(r.int(1000)))
	progress := number(float64(r.int(10000)) / 100)
	return []*Cell{firstName, lastName, text(code), age, visits, progress, text(pick(r, statuses)), text(pick(r, regions))}
}

func filterValue(r *random, id string) FilterValue {
	search := func(text string) FilterValue { return FilterValue{kind: searchFilter, text: text} }
	switch id {
	case "firstName":
		return search(pick(r, firstNames)[0:2])
	case "lastName":
		return search(pick(r, lastNames)[1:3])
	case "code":
		letter := r.int(8)
		return search("ABCDEFGH"[letter:letter+1] + strconv.Itoa(1+r.int(9)))
	case "age":
		low := 18 + r.int(40)
		return FilterValue{kind: rangeFilter, min: float64(low), max: float64(low + 5 + r.int(30))}
	case "visits":
		low := r.int(700)
		return FilterValue{kind: rangeFilter, min: float64(low + 300), max: float64(low)}
	case "progress":
		low := float64(r.int(60))
		return FilterValue{kind: rangeFilter, min: low + 0.5, max: low + 40.25}
	case "status":
		return search(pick(r, statuses))
	}
	return search(pick(r, regions))
}

type program struct {
	table    *Table
	random   *random
	pageSize int
	detail   bool
	hash     int32
	out      []any
}

func (p *program) act(op string) {
	table, r := p.table, p.random
	// Every change but paging returns to the first page, as a grid does.
	if op != "page" {
		table.setPagination(Pagination{0, p.pageSize})
	}
	switch op {
	case "sort":
		id := pick(r, columns).id
		table.setSorting([]ColumnSort{{id, r.int(2) == 1}})
	case "multisort":
		first := r.int(8)
		sort := ColumnSort{columns[first].id, r.int(2) == 1}
		second := columns[(first+1+r.int(7))%8].id
		table.setSorting([]ColumnSort{sort, {second, r.int(2) == 1}})
	case "unsort":
		table.setSorting(nil)
	case "filter":
		id := pick(r, columns).id
		table.setColumnFilters([]ColumnFilter{{id, filterValue(r, id)}})
	case "narrow":
		id := pick(r, columns).id
		value := filterValue(r, id)
		var next []ColumnFilter
		for _, entry := range table.columnFilters.entries {
			if entry.id != id {
				next = append(next, entry)
			}
		}
		table.setColumnFilters(append(next, ColumnFilter{id, value}))
	case "unfilter":
		table.setColumnFilters(nil)
	case "search":
		table.setGlobalFilter(pick(r, searches))
	case "unsearch":
		table.setGlobalFilter(nil)
	case "group":
		table.setGrouping(pick(r, groupings))
	case "ungroup":
		table.setGrouping(nil)
	case "expand":
		table.setExpanded(&Expanded{all: true})
	case "open":
		ids := map[string]bool{}
		rows := table.getSortedRowModel().rows
		for _, row := range rows[:min(5, len(rows))] {
			ids[row.id] = true
		}
		table.setExpanded(&Expanded{ids: ids})
	case "collapse":
		table.setExpanded(&Expanded{})
	case "page":
		pages := (len(table.getPrePaginatedRowModel().rows) + p.pageSize - 1) / p.pageSize
		table.setPagination(Pagination{r.int(max(pages, 1)), p.pageSize})
	}
}

// render reads every cell of the visible page, and reports on the step.
func (p *program) render(op string) {
	model := p.table.getRowModel()
	cells := []any{}
	for _, row := range model.rows {
		p.hash = mixNumber(mixString(p.hash, row.id), float64(row.depth))
		line := []any{row.id, row.depth, len(row.subRows)}
		for _, column := range columns {
			var out any
			switch value := row.getValue(column); value.kind {
			case textCell:
				p.hash = mixString(p.hash, value.text)
				out = value.text
			case numberCell:
				p.hash = mixNumber(p.hash, value.number)
				out = value.number
			}
			if p.detail {
				line = append(line, out)
			}
		}
		if p.detail {
			cells = append(cells, line)
		}
	}
	step := []any{
		op,
		len(p.table.getFilteredRowModel().flatRows),
		len(p.table.getGroupedRowModel().rows),
		len(p.table.getPrePaginatedRowModel().rows),
		len(model.rows),
		len(model.flatRows),
		p.hash,
	}
	if p.detail {
		step = append(step, cells)
	}
	p.out = append(p.out, step)
}

func run(input *js.Object) []any {
	seed, salt := input.Get("seed").Int(), input.Get("salt").Int()
	people := &random{uint32(seed + salt)}
	var data [][]*Cell
	for i := input.Get("rows").Int(); i > 0; i-- {
		data = append(data, makePerson(people))
	}
	pageSize := input.Get("pageSize").Int()
	p := &program{
		table:    newTable(data, columns, pageSize),
		random:   &random{uint32(seed)},
		pageSize: pageSize,
		detail:   input.Get("detail").Bool(),
	}
	p.render("mount")
	script := input.Get("script")
	for i := input.Get("repeat").Int(); i > 0; i-- {
		for j := 0; j < script.Length(); j++ {
			op := script.Index(j).String()
			p.act(op)
			p.render(op)
		}
	}
	return p.out
}

func main() { js.Module.Get("exports").Set("run", run) }
