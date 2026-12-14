import { useState, type ReactNode } from "react";
import { HostBadge } from "react-memo-host";
import { bump, editAt, seed, ActionRow, N, type Item } from "./common";

function ToggleRow({ id, label, selected }: { id: number; label: string; selected: boolean }) {
  const [open, setOpen] = useState(false);
  return (
    <tr data-m="row" className={selected ? "sel" : ""}>
      <td>{id}</td>
      <td>{label}</td>
      <td>
        <button data-act={`open-${id}`} onClick={() => setOpen((v) => !v)}>
          {open ? "-" : "+"}
        </button>
      </td>
    </tr>
  );
}

export function ItemStateful() {
  const [items, setItems] = useState(() => seed(N));
  const [selected, setSelected] = useState(0);
  const [ticks, setTicks] = useState(0);

  const rows = items.map((item) => (
    <ToggleRow key={item.id} id={item.id} label={item.label} selected={item.id === selected} />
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

export function ItemCallbacks() {
  const [items, setItems] = useState(() => seed(N));
  const [selected, setSelected] = useState(0);
  const [ticks, setTicks] = useState(0);

  const onBump = (id: number) => setItems((list) => bump(list, id, 1));

  const rows = items.map((item) => (
    <ActionRow
      key={item.id} id={item.id} label={item.label} score={item.score}
      selected={item.id === selected} onBump={onBump}
    />
  ));

  return (
    <section>
      <output>{ticks}</output>
      <button data-act="tick" onClick={() => setTicks((n) => n + 1)}>tick</button>
      <button data-act="select" onClick={() => setSelected((s) => (s + 7) % N)}>select</button>
      <table><tbody>{rows}</tbody></table>
    </section>
  );
}

export function ItemCallbacksApart() {
  const [items, setItems] = useState(() => seed(N));
  const onBump = (id: number) => setItems((list) => bump(list, id, 1));
  const [selected, setSelected] = useState(0);
  const [ticks, setTicks] = useState(0);

  const rows = items.map((item) => (
    <ActionRow
      key={item.id} id={item.id} label={item.label} score={item.score}
      selected={item.id === selected} onBump={onBump}
    />
  ));

  return (
    <section>
      <output>{ticks}</output>
      <button data-act="tick" onClick={() => setTicks((n) => n + 1)}>tick</button>
      <button data-act="select" onClick={() => setSelected((s) => (s + 7) % N)}>select</button>
      <table><tbody>{rows}</tbody></table>
    </section>
  );
}

function StructRow({ item, selected }: { item: Item; selected: boolean }) {
  const { id, label, score } = item;
  return (
    <tr data-m="row" className={selected ? "sel" : ""}>
      <td>{id}</td>
      <td>{label}</td>
      <td>{score}</td>
    </tr>
  );
}

export function ItemStructProp() {
  const [items, setItems] = useState(() => seed(N));
  const [selected, setSelected] = useState(0);
  const [ticks, setTicks] = useState(0);

  const rows = items.map((item) => <StructRow key={item.id} item={item} selected={item.id === selected} />);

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

function FieldRow({ item, selected }: { item: Item; selected: boolean }) {
  return (
    <tr data-m="row" className={selected ? "sel" : ""}>
      <td>{item.id}</td>
      <td>{item.label}</td>
      <td>{item.score}</td>
    </tr>
  );
}

export function ItemStructFields() {
  const [items, setItems] = useState(() => seed(N));
  const [selected, setSelected] = useState(0);
  const [ticks, setTicks] = useState(0);

  const rows = items.map((item) => <FieldRow key={item.id} item={item} selected={item.id === selected} />);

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

type Tagged = { id: number; tags: string[] };

function seedTagged(count: number): Tagged[] {
  return Array.from({ length: count }, (_, id) => ({ id, tags: [`t${id % 3}`, `g${id % 7}`] }));
}

function tagAt(items: Tagged[], index: number): Tagged[] {
  return items.map((item, i) => (i === index ? { ...item, tags: [...item.tags, "x"] } : item));
}

function TagRow({ id, tags, selected }: { id: number; tags: string[]; selected: boolean }) {
  return (
    <tr data-m="row" className={selected ? "sel" : ""}>
      <td>{id}</td>
      <td>{tags.join(" ")}</td>
    </tr>
  );
}

export function ItemCollectionProp() {
  const [items, setItems] = useState(() => seedTagged(N));
  const [selected, setSelected] = useState(0);
  const [ticks, setTicks] = useState(0);

  const rows = items.map((item) => (
    <TagRow key={item.id} id={item.id} tags={item.tags} selected={item.id === selected} />
  ));

  return (
    <section>
      <output>{ticks}</output>
      <button data-act="tick" onClick={() => setTicks((n) => n + 1)}>tick</button>
      <button data-act="select" onClick={() => setSelected((s) => (s + 7) % N)}>select</button>
      <button data-act="edit" onClick={() => setItems((list) => tagAt(list, 3))}>edit</button>
      <table><tbody>{rows}</tbody></table>
    </section>
  );
}

type Status = "open" | "done" | "blocked";

function statusOf(score: number): Status {
  const kind = score % 3;
  return kind === 0 ? "open" : kind === 1 ? "done" : "blocked";
}

function NoteRow({ id, note, selected }: { id: number; note?: string; selected: boolean }) {
  return (
    <tr data-m="row" className={selected ? "sel" : ""}>
      <td>{id}</td>
      <td>{note ?? ""}</td>
    </tr>
  );
}

export function ItemOptionProp() {
  const [items, setItems] = useState(() => seed(N));
  const [selected, setSelected] = useState(0);
  const [ticks, setTicks] = useState(0);

  const rows = items.map((item) => (
    <NoteRow
      key={item.id} id={item.id} note={item.score % 2 === 0 ? item.label : undefined}
      selected={item.id === selected}
    />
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

function StatusRow({ id, status, selected }: { id: number; status: Status; selected: boolean }) {
  return (
    <tr data-m="row" className={selected ? "sel" : ""}>
      <td>{id}</td>
      <td>{status}</td>
    </tr>
  );
}

export function ItemEnumProp() {
  const [items, setItems] = useState(() => seed(N));
  const [selected, setSelected] = useState(0);
  const [ticks, setTicks] = useState(0);

  const rows = items.map((item) => (
    <StatusRow key={item.id} id={item.id} status={statusOf(item.score)} selected={item.id === selected} />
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

function Card({ title, selected, children }: { title: string; selected: boolean; children: ReactNode }) {
  return (
    <li data-m="row" className={selected ? "sel" : ""}>
      <b>{title}</b>
      {children}
    </li>
  );
}

export function ItemChildren() {
  const [items, setItems] = useState(() => seed(N));
  const [selected, setSelected] = useState(0);
  const [ticks, setTicks] = useState(0);

  const cards = items.map((item) => (
    <Card key={item.id} title={item.label} selected={item.id === selected}>
      <span>{item.score}</span>
    </Card>
  ));

  return (
    <section>
      <output>{ticks}</output>
      <button data-act="tick" onClick={() => setTicks((n) => n + 1)}>tick</button>
      <button data-act="select" onClick={() => setSelected((s) => (s + 7) % N)}>select</button>
      <button data-act="edit" onClick={() => setItems((list) => editAt(list, 3))}>edit</button>
      <ul>{cards}</ul>
    </section>
  );
}

export function ItemExternComponent() {
  const [items, setItems] = useState(() => seed(N));
  const [selected, setSelected] = useState(0);
  const [ticks, setTicks] = useState(0);

  const badges = items.map((item) => (
    <HostBadge key={item.id} id={item.id} label={item.label} selected={item.id === selected} />
  ));

  return (
    <section>
      <output>{ticks}</output>
      <button data-act="tick" onClick={() => setTicks((n) => n + 1)}>tick</button>
      <button data-act="select" onClick={() => setSelected((s) => (s + 7) % N)}>select</button>
      <button data-act="edit" onClick={() => setItems((list) => editAt(list, 3))}>edit</button>
      <ul>{badges}</ul>
    </section>
  );
}
