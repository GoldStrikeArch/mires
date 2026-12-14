import { useState } from "react";
import { editAt, removeAt, seed, swapEnds, Row, N, type Item } from "./common";

export function ListStatefulParent() {
  const [items, setItems] = useState(() => seed(N));
  const [selected, setSelected] = useState(0);
  const [ticks, setTicks] = useState(0);

  const rows = items.map((item) => (
    <Row key={item.id} id={item.id} label={item.label} score={item.score} selected={item.id === selected} />
  ));

  return (
    <section>
      <output>{ticks}</output>
      <button data-act="tick" onClick={() => setTicks((n) => n + 1)}>tick</button>
      <button data-act="select" onClick={() => setSelected((s) => (s + 7) % N)}>select</button>
      <button data-act="edit" onClick={() => setItems((list) => editAt(list, 3))}>edit</button>
      <button data-act="swap" onClick={() => setItems((list) => swapEnds(list))}>swap</button>
      <button data-act="remove" onClick={() => setItems((list) => removeAt(list, 5))}>remove</button>
      <table><tbody>{rows}</tbody></table>
    </section>
  );
}

export function ListPropParent({ selected, ticks, rev }: { selected: number; ticks: number; rev: number }) {
  const rows = Array.from({ length: N }, (_, id) => {
    const score = ((id * 37) % 101) + (id === 3 ? rev : 0);
    return <Row key={id} id={id} label={`item ${id}`} score={score} selected={id === selected} />;
  });

  return (
    <section>
      <output>{ticks}</output>
      <table><tbody>{rows}</tbody></table>
    </section>
  );
}

export function ListEarlyReturn() {
  const [items, setItems] = useState(() => seed(N));
  const [selected, setSelected] = useState(0);
  const [ticks, setTicks] = useState(0);

  if (items.length === 0) {
    return <p>empty</p>;
  }

  const rows = items.map((item) => (
    <Row key={item.id} id={item.id} label={item.label} score={item.score} selected={item.id === selected} />
  ));

  return (
    <section>
      <output>{ticks}</output>
      <button data-act="tick" onClick={() => setTicks((n) => n + 1)}>tick</button>
      <button data-act="select" onClick={() => setSelected((s) => (s + 7) % N)}>select</button>
      <button data-act="edit" onClick={() => setItems((list) => editAt(list, 3))}>edit</button>
      <table><tbody>{rows}</tbody></table>
    </section>
  );
}

export function ListRsxFor() {
  const [items, setItems] = useState(() => seed(N));
  const [selected, setSelected] = useState(0);
  const [ticks, setTicks] = useState(0);

  return (
    <section>
      <output>{ticks}</output>
      <button data-act="tick" onClick={() => setTicks((n) => n + 1)}>tick</button>
      <button data-act="select" onClick={() => setSelected((s) => (s + 7) % N)}>select</button>
      <button data-act="edit" onClick={() => setItems((list) => editAt(list, 3))}>edit</button>
      <table>
        <tbody>
          {items.map((item) => (
            <Row key={item.id} id={item.id} label={item.label} score={item.score} selected={item.id === selected} />
          ))}
        </tbody>
      </table>
    </section>
  );
}

export function ListImperativePush() {
  const [items, setItems] = useState(() => seed(N));
  const [selected, setSelected] = useState(0);
  const [ticks, setTicks] = useState(0);

  const rows = [];
  for (const item of items) {
    rows.push(
      <Row key={item.id} id={item.id} label={item.label} score={item.score} selected={item.id === selected} />,
    );
  }

  return (
    <section>
      <output>{ticks}</output>
      <button data-act="tick" onClick={() => setTicks((n) => n + 1)}>tick</button>
      <button data-act="select" onClick={() => setSelected((s) => (s + 7) % N)}>select</button>
      <button data-act="edit" onClick={() => setItems((list) => editAt(list, 3))}>edit</button>
      <table><tbody>{rows}</tbody></table>
    </section>
  );
}

export function ListFilterMap() {
  const [items, setItems] = useState(() => seed(N));
  const [selected, setSelected] = useState(0);
  const [ticks, setTicks] = useState(0);
  const [evenOnly, setEvenOnly] = useState(false);

  const rows = items
    .filter((item) => !evenOnly || item.score % 2 === 0)
    .map((item) => (
      <Row key={item.id} id={item.id} label={item.label} score={item.score} selected={item.id === selected} />
    ));

  return (
    <section>
      <output>{ticks}</output>
      <button data-act="tick" onClick={() => setTicks((n) => n + 1)}>tick</button>
      <button data-act="select" onClick={() => setSelected((s) => (s + 7) % N)}>select</button>
      <button data-act="edit" onClick={() => setItems((list) => editAt(list, 3))}>edit</button>
      <button data-act="filter" onClick={() => setEvenOnly((v) => !v)}>filter</button>
      <table><tbody>{rows}</tbody></table>
    </section>
  );
}

function IndexedRow({ index, id, label, selected }: { index: number; id: number; label: string; selected: boolean }) {
  const className = selected ? "sel" : index % 2 === 0 ? "even" : "odd";
  return (
    <tr data-m="row" className={className}>
      <td>{index}</td>
      <td>{id}</td>
      <td>{label}</td>
    </tr>
  );
}

export function ListEnumerate() {
  const [items, setItems] = useState(() => seed(N));
  const [selected, setSelected] = useState(0);
  const [ticks, setTicks] = useState(0);

  const rows = items.map((item, index) => (
    <IndexedRow key={item.id} index={index} id={item.id} label={item.label} selected={item.id === selected} />
  ));

  return (
    <section>
      <output>{ticks}</output>
      <button data-act="tick" onClick={() => setTicks((n) => n + 1)}>tick</button>
      <button data-act="select" onClick={() => setSelected((s) => (s + 7) % N)}>select</button>
      <button data-act="edit" onClick={() => setItems((list) => editAt(list, 3))}>edit</button>
      <table><tbody>{rows}</tbody></table>
    </section>
  );
}

function renderRow(item: Item, selected: boolean) {
  return (
    <tr key={item.id} data-m="row" className={selected ? "sel" : ""}>
      <td>{item.id}</td>
      <td>{item.label}</td>
      <td>{item.score}</td>
    </tr>
  );
}

export function ListHelperFn() {
  const [items, setItems] = useState(() => seed(N));
  const [selected, setSelected] = useState(0);
  const [ticks, setTicks] = useState(0);

  const rows = items.map((item) => renderRow(item, item.id === selected));

  return (
    <section>
      <output>{ticks}</output>
      <button data-act="tick" onClick={() => setTicks((n) => n + 1)}>tick</button>
      <button data-act="select" onClick={() => setSelected((s) => (s + 7) % N)}>select</button>
      <button data-act="edit" onClick={() => setItems((list) => editAt(list, 3))}>edit</button>
      <table><tbody>{rows}</tbody></table>
    </section>
  );
}

export function ListInlineItems() {
  const [items, setItems] = useState(() => seed(N));
  const [selected, setSelected] = useState(0);
  const [ticks, setTicks] = useState(0);

  const rows = items.map((item) => (
    <tr key={item.id} data-m="row" className={item.id === selected ? "sel" : ""}>
      <td>{item.id}</td>
      <td>{item.label}</td>
      <td>{item.score}</td>
    </tr>
  ));

  return (
    <section>
      <output>{ticks}</output>
      <button data-act="tick" onClick={() => setTicks((n) => n + 1)}>tick</button>
      <button data-act="select" onClick={() => setSelected((s) => (s + 7) % N)}>select</button>
      <button data-act="edit" onClick={() => setItems((list) => editAt(list, 3))}>edit</button>
      <table><tbody>{rows}</tbody></table>
    </section>
  );
}

export function ListInlineHandlers() {
  const [items, setItems] = useState(() => seed(N));
  const [selected, setSelected] = useState(0);
  const [ticks, setTicks] = useState(0);

  const rows = items.map((item) => (
    <tr key={item.id} data-m="row" className={item.id === selected ? "sel" : ""}>
      <td>{item.id}</td>
      <td>{item.label}</td>
      <td>
        <button data-act={`pick-${item.id}`} onClick={() => setSelected(item.id)}>
          pick
        </button>
      </td>
    </tr>
  ));

  return (
    <section>
      <output>{ticks}</output>
      <button data-act="tick" onClick={() => setTicks((n) => n + 1)}>tick</button>
      <button data-act="edit" onClick={() => setItems((list) => editAt(list, 3))}>edit</button>
      <table><tbody>{rows}</tbody></table>
    </section>
  );
}

export function ListStringKeys() {
  const [items, setItems] = useState(() => seed(N));
  const [selected, setSelected] = useState(0);
  const [ticks, setTicks] = useState(0);

  const rows = items.map((item) => (
    <Row key={`k${item.id}`} id={item.id} label={item.label} score={item.score} selected={item.id === selected} />
  ));

  return (
    <section>
      <output>{ticks}</output>
      <button data-act="tick" onClick={() => setTicks((n) => n + 1)}>tick</button>
      <button data-act="select" onClick={() => setSelected((s) => (s + 7) % N)}>select</button>
      <button data-act="edit" onClick={() => setItems((list) => editAt(list, 3))}>edit</button>
      <table><tbody>{rows}</tbody></table>
    </section>
  );
}

type WideRowProps = {
  id: number; selected: boolean;
  c00: number; c01: number; c02: number; c03: number; c04: number; c05: number;
  c06: number; c07: number; c08: number; c09: number; c10: number; c11: number;
  c12: number; c13: number; c14: number; c15: number; c16: number; c17: number;
};

function WideRow(p: WideRowProps) {
  return (
    <tr data-m="row" className={p.selected ? "sel" : ""}>
      <td>{p.id}</td>
      <td>{p.c00}</td>
      <td>{p.c01}</td>
      <td>{p.c02}</td>
      <td>{p.c03}</td>
      <td>{p.c04}</td>
      <td>{p.c05}</td>
      <td>{p.c06}</td>
      <td>{p.c07}</td>
      <td>{p.c08}</td>
      <td>{p.c09}</td>
      <td>{p.c10}</td>
      <td>{p.c11}</td>
      <td>{p.c12}</td>
      <td>{p.c13}</td>
      <td>{p.c14}</td>
      <td>{p.c15}</td>
      <td>{p.c16}</td>
      <td>{p.c17}</td>
    </tr>
  );
}

export function ListWideRow() {
  const [items, setItems] = useState(() => seed(N));
  const [selected, setSelected] = useState(0);
  const [ticks, setTicks] = useState(0);

  const rows = items.map((item) => {
    const s = item.score;
    return (
      <WideRow
        key={item.id} id={item.id} selected={item.id === selected}
        c00={s} c01={s + 1} c02={s + 2} c03={s + 3} c04={s + 4} c05={s + 5}
        c06={s + 6} c07={s + 7} c08={s + 8} c09={s + 9} c10={s + 10} c11={s + 11}
        c12={s + 12} c13={s + 13} c14={s + 14} c15={s + 15} c16={s + 16} c17={s + 17}
      />
    );
  });

  return (
    <section>
      <output>{ticks}</output>
      <button data-act="tick" onClick={() => setTicks((n) => n + 1)}>tick</button>
      <button data-act="select" onClick={() => setSelected((s) => (s + 7) % N)}>select</button>
      <button data-act="edit" onClick={() => setItems((list) => editAt(list, 3))}>edit</button>
      <table><tbody>{rows}</tbody></table>
    </section>
  );
}

function Group({ group, items, selected }: { group: number; items: Item[]; selected: number }) {
  const rows = items.map((item) => (
    <Row key={item.id} id={item.id} label={item.label} score={item.score} selected={item.id === selected} />
  ));

  return (
    <tbody data-m="group">
      <tr><th>{group}</th></tr>
      {rows}
    </tbody>
  );
}

function groupOf(items: Item[], group: number) {
  return items.filter((item) => item.id % 5 === group);
}

export function ListNested() {
  const [items, setItems] = useState(() => seed(N));
  const [selected, setSelected] = useState(0);
  const [ticks, setTicks] = useState(0);

  const groups = [0, 1, 2, 3, 4].map((group) => (
    <Group key={group} group={group} items={groupOf(items, group)} selected={selected} />
  ));

  return (
    <section>
      <output>{ticks}</output>
      <button data-act="tick" onClick={() => setTicks((n) => n + 1)}>tick</button>
      <button data-act="select" onClick={() => setSelected((s) => (s + 7) % N)}>select</button>
      <button data-act="edit" onClick={() => setItems((list) => editAt(list, 3))}>edit</button>
      <table>{groups}</table>
    </section>
  );
}
