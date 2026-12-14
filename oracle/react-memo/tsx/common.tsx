export const N = 200;

declare global {
  var __memoProbe: (name: string) => void;
}

// Reports one execution of a derived computation to the runner. Called from plain helper
// functions only, never from a component body.
export function probe(name: string) {
  globalThis.__memoProbe(name);
}

export type Item = { id: number; label: string; score: number };

export function seed(count: number): Item[] {
  return Array.from({ length: count }, (_, id) => ({ id, label: `item ${id}`, score: (id * 37) % 101 }));
}

export function editAt(items: Item[], index: number): Item[] {
  return items.map((item, i) => (i === index ? { ...item, label: `${item.label}!`, score: item.score + 1 } : item));
}

export function relabelAt(items: Item[], index: number): Item[] {
  return items.map((item, i) => (i === index ? { ...item, label: `${item.label}?` } : item));
}

export function swapEnds(items: Item[]): Item[] {
  const next = items.slice();
  const last = Math.max(next.length - 2, 0);
  if (last > 1) {
    [next[1], next[last]] = [next[last], next[1]];
  }
  return next;
}

export function removeAt(items: Item[], index: number): Item[] {
  return items.filter((_, i) => i !== index);
}

export function bump(items: Item[], id: number, by: number): Item[] {
  return items.map((item) => (item.id === id ? { ...item, score: item.score + by } : item));
}

export function rank(items: Item[], desk: number): Item[] {
  probe("rank");
  return items
    .filter((item) => item.id % 5 === desk)
    .sort((a, b) => b.score - a.score || a.id - b.id)
    .slice(0, 20);
}

export function Row({ id, label, score, selected }: { id: number; label: string; score: number; selected: boolean }) {
  return (
    <tr data-m="row" className={selected ? "sel" : ""}>
      <td>{id}</td>
      <td>{label}</td>
      <td>{score}</td>
    </tr>
  );
}

export function ActionRow({ id, label, score, selected, onBump }: {
  id: number;
  label: string;
  score: number;
  selected: boolean;
  onBump: (id: number) => void;
}) {
  return (
    <tr data-m="row" className={selected ? "sel" : ""}>
      <td>{id}</td>
      <td>{label}</td>
      <td>{score}</td>
      <td>
        <button data-act={`bump-${id}`} onClick={() => onBump(id)}>
          +
        </button>
      </td>
    </tr>
  );
}

export function Panel({ name, value }: { name: string; value: number }) {
  return (
    <div data-m="panel">
      <h3>{name}</h3>
      <p>{value}</p>
      <p>{value * 2}</p>
    </div>
  );
}
