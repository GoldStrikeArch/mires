import { useState } from "react";
import { editAt, probe, rank, relabelAt, seed, Row, N, type Item } from "./common";

export function DerivedHelper() {
  const [items, setItems] = useState(() => seed(N));
  const [desk, setDesk] = useState(0);
  const [selected, setSelected] = useState(0);
  const [ticks, setTicks] = useState(0);

  const top = rank(items, desk);
  const rows = top.map((item) => (
    <Row key={item.id} id={item.id} label={item.label} score={item.score} selected={item.id === selected} />
  ));

  return (
    <section>
      <output>{ticks}</output>
      <button data-act="tick" onClick={() => setTicks((n) => n + 1)}>tick</button>
      <button data-act="select" onClick={() => setSelected((s) => (s + 5) % N)}>select</button>
      <button data-act="desk" onClick={() => setDesk((d) => (d + 1) % 5)}>desk</button>
      <button data-act="edit" onClick={() => setItems((list) => editAt(list, 0))}>edit</button>
      <table><tbody>{rows}</tbody></table>
    </section>
  );
}

function atLeast(items: Item[], floor: number): Item[] {
  probe("filter");
  return items.filter((item) => item.score >= floor);
}

function ordered(items: Item[], descending: boolean): Item[] {
  probe("order");
  const sorted = items.slice().sort((a, b) => a.score - b.score || a.id - b.id);
  if (descending) {
    sorted.reverse();
  }
  return sorted;
}

function total(items: Item[]): number {
  probe("sum");
  return items.reduce((sum, item) => sum + item.score, 0);
}

export function DerivedChain() {
  const [items] = useState(() => seed(N));
  const [floor, setFloor] = useState(0);
  const [descending, setDescending] = useState(false);
  const [selected, setSelected] = useState(0);
  const [ticks, setTicks] = useState(0);

  const visible = atLeast(items, floor);
  const sorted = ordered(visible, descending);
  const sum = total(visible);
  const rows = sorted.slice(0, 30).map((item) => (
    <Row key={item.id} id={item.id} label={item.label} score={item.score} selected={item.id === selected} />
  ));

  return (
    <section>
      <output>{ticks}</output>
      <output>{sum}</output>
      <button data-act="tick" onClick={() => setTicks((n) => n + 1)}>tick</button>
      <button data-act="select" onClick={() => setSelected((s) => (s + 11) % N)}>select</button>
      <button data-act="flip" onClick={() => setDescending((v) => !v)}>flip</button>
      <button data-act="floor" onClick={() => setFloor((f) => (f + 10) % 60)}>floor</button>
      <table><tbody>{rows}</tbody></table>
    </section>
  );
}

function useRanked(items: Item[]) {
  const [desk, setDesk] = useState(0);
  const top = rank(items, desk);
  return [top, setDesk] as const;
}

export function DerivedCustomHook() {
  const [items] = useState(() => seed(N));
  const [selected, setSelected] = useState(0);
  const [ticks, setTicks] = useState(0);
  const [top, setDesk] = useRanked(items);

  const rows = top.map((item) => (
    <Row key={item.id} id={item.id} label={item.label} score={item.score} selected={item.id === selected} />
  ));

  return (
    <section>
      <output>{ticks}</output>
      <button data-act="tick" onClick={() => setTicks((n) => n + 1)}>tick</button>
      <button data-act="select" onClick={() => setSelected((s) => (s + 5) % N)}>select</button>
      <button data-act="desk" onClick={() => setDesk((d) => (d + 1) % 5)}>desk</button>
      <table><tbody>{rows}</tbody></table>
    </section>
  );
}

export function DerivedStructState() {
  const [board, setBoard] = useState(() => ({ items: seed(N), desk: 0, ticks: 0 }));

  const top = rank(board.items, board.desk);
  const rows = top.map((item) => (
    <Row key={item.id} id={item.id} label={item.label} score={item.score} selected={false} />
  ));

  return (
    <section>
      <output>{board.ticks}</output>
      <button data-act="tick" onClick={() => setBoard((b) => ({ ...b, ticks: b.ticks + 1 }))}>tick</button>
      <button data-act="desk" onClick={() => setBoard((b) => ({ ...b, desk: (b.desk + 1) % 5 }))}>desk</button>
      <table><tbody>{rows}</tbody></table>
    </section>
  );
}

type Entry = { id: number; score: number };

function rankEntries(entries: Entry[], desk: number): Entry[] {
  probe("rank");
  return entries
    .filter((entry) => entry.id % 5 === desk)
    .sort((a, b) => b.score - a.score || a.id - b.id)
    .slice(0, 20);
}

export function DerivedJsProp({ data, desk, selected }: { data: Entry[]; desk: number; selected: number }) {
  const top = rankEntries(data, desk);
  const rows = top.map((entry) => (
    <Row key={entry.id} id={entry.id} label={`entry ${entry.id}`} score={entry.score} selected={entry.id === selected} />
  ));

  return (
    <section>
      <output>{desk}</output>
      <table><tbody>{rows}</tbody></table>
    </section>
  );
}

function evenIds(items: Item[]): number[] {
  probe("visible");
  return items.filter((item) => item.score % 2 === 0).map((item) => item.id);
}

function describe(ids: number[]): string {
  probe("describe");
  const sum = ids.reduce((acc, id) => acc + id, 0);
  return `${ids.length} ids, sum ${sum}`;
}

export function DerivedValueEqual() {
  const [items, setItems] = useState(() => seed(N));
  const [ticks, setTicks] = useState(0);

  const visible = evenIds(items);
  const summary = describe(visible);

  return (
    <section>
      <output>{ticks}</output>
      <button data-act="tick" onClick={() => setTicks((n) => n + 1)}>tick</button>
      <button data-act="relabel" onClick={() => setItems((list) => relabelAt(list, 3))}>relabel</button>
      <button data-act="rescore" onClick={() => setItems((list) => editAt(list, 3))}>rescore</button>
      <p data-m="summary">{summary}</p>
    </section>
  );
}
