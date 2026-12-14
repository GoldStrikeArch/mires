import { createContext, useContext, useEffect, useMemo, useReducer, useRef, useState, type ReactNode } from "react";
import { bump, editAt, rank, seed, ActionRow, Panel, Row, N, type Item } from "./common";

export function SiblingsStateful() {
  const [alpha, setAlpha] = useState(0);
  const [beta, setBeta] = useState(0);
  const [gamma] = useState(0);

  return (
    <section>
      <button data-act="alpha" onClick={() => setAlpha((n) => n + 1)}>alpha</button>
      <button data-act="beta" onClick={() => setBeta((n) => n + 1)}>beta</button>
      <Panel name="alpha" value={alpha} />
      <Panel name="beta" value={beta} />
      <Panel name="gamma" value={gamma} />
    </section>
  );
}

export function SiblingsPropParent({ alpha, beta, gamma }: { alpha: number; beta: number; gamma: number }) {
  return (
    <section>
      <Panel name="alpha" value={alpha} />
      <Panel name="beta" value={beta} />
      <Panel name="gamma" value={gamma} />
    </section>
  );
}

export function StaticSubtree() {
  const [ticks, setTicks] = useState(0);

  return (
    <section>
      <output>{ticks}</output>
      <button data-act="tick" onClick={() => setTicks((n) => n + 1)}>tick</button>
      <nav data-m="static">
        <ul data-m="static">
          <li data-m="static">Home</li>
          <li data-m="static">Docs</li>
          <li data-m="static">Blog</li>
        </ul>
      </nav>
      <footer data-m="static">
        <p data-m="static">Fixed footer</p>
      </footer>
    </section>
  );
}

function Header({ columns }: { columns: string[] }) {
  const cells = columns.map((name) => <th key={name}>{name}</th>);
  return <tr data-m="header">{cells}</tr>;
}

export function StaticCollectionProp() {
  const [ticks, setTicks] = useState(0);
  const columns = ["id", "label", "score"];

  return (
    <section>
      <output>{ticks}</output>
      <button data-act="tick" onClick={() => setTicks((n) => n + 1)}>tick</button>
      <table><thead><Header columns={columns} /></thead></table>
    </section>
  );
}

export function ConditionalBranch() {
  const [items] = useState(() => seed(N));
  const [selected, setSelected] = useState(0);
  const [ticks, setTicks] = useState(0);
  const [open, setOpen] = useState(false);

  const rows = items.map((item) => (
    <Row key={item.id} id={item.id} label={item.label} score={item.score} selected={item.id === selected} />
  ));
  const detail = open ? <Panel name="details" value={selected} /> : <p data-m="panel">collapsed</p>;

  return (
    <section>
      <output>{ticks}</output>
      <button data-act="tick" onClick={() => setTicks((n) => n + 1)}>tick</button>
      <button data-act="select" onClick={() => setSelected((s) => (s + 7) % N)}>select</button>
      <button data-act="toggle" onClick={() => setOpen((v) => !v)}>toggle</button>
      {detail}
      <table><tbody>{rows}</tbody></table>
    </section>
  );
}

function Frame({ title, children }: { title: string; children: ReactNode }) {
  return (
    <fieldset data-m="frame">
      <legend>{title}</legend>
      {children}
    </fieldset>
  );
}

export function ChildrenPassthrough() {
  const [items] = useState(() => seed(N));
  const [selected, setSelected] = useState(0);
  const [ticks, setTicks] = useState(0);
  const [revision, setRevision] = useState(0);

  const rows = items.map((item) => (
    <Row key={item.id} id={item.id} label={item.label} score={item.score} selected={item.id === selected} />
  ));

  return (
    <section>
      <output>{ticks}</output>
      <button data-act="tick" onClick={() => setTicks((n) => n + 1)}>tick</button>
      <button data-act="select" onClick={() => setSelected((s) => (s + 7) % N)}>select</button>
      <button data-act="retitle" onClick={() => setRevision((n) => n + 1)}>retitle</button>
      <Frame title={`frame ${revision}`}>
        <table><tbody>{rows}</tbody></table>
      </Frame>
    </section>
  );
}

type Settings = { theme: string; density: number };

const SettingsContext = createContext<Settings>({ theme: "light", density: 1 });

function ThemedRow({ id, label }: { id: number; label: string }) {
  const { theme } = useContext(SettingsContext);
  return (
    <tr data-m="row" className={theme}>
      <td>{id}</td>
      <td>{label}</td>
    </tr>
  );
}

export function ContextConsumers() {
  const [dark, setDark] = useState(false);
  const [density, setDensity] = useState(1);
  const [ticks, setTicks] = useState(0);

  const rows = Array.from({ length: N }, (_, id) => <ThemedRow key={id} id={id} label={`item ${id}`} />);

  return (
    <SettingsContext.Provider value={{ theme: dark ? "dark" : "light", density }}>
      <section>
        <output>{ticks}</output>
        <output>{density}</output>
        <button data-act="tick" onClick={() => setTicks((n) => n + 1)}>tick</button>
        <button data-act="density" onClick={() => setDensity((n) => n + 1)}>density</button>
        <button data-act="theme" onClick={() => setDark((v) => !v)}>theme</button>
        <table><tbody>{rows}</tbody></table>
      </section>
    </SettingsContext.Provider>
  );
}

type Model = { items: Item[]; selected: number; ticks: number };
type Action = { type: "tick" } | { type: "select" } | { type: "bump"; id: number };

function reduce(model: Model, action: Action): Model {
  switch (action.type) {
    case "tick":
      return { ...model, ticks: model.ticks + 1 };
    case "select":
      return { ...model, selected: (model.selected + 7) % N };
    case "bump":
      return { ...model, items: bump(model.items, action.id, 1) };
  }
}

export function ReducerDispatch() {
  const [model, dispatch] = useReducer(reduce, undefined, () => ({ items: seed(N), selected: 0, ticks: 0 }));

  const onBump = (id: number) => dispatch({ type: "bump", id });

  const rows = model.items.map((item) => (
    <ActionRow
      key={item.id} id={item.id} label={item.label} score={item.score}
      selected={item.id === model.selected} onBump={onBump}
    />
  ));

  return (
    <section>
      <output>{model.ticks}</output>
      <button data-act="tick" onClick={() => dispatch({ type: "tick" })}>tick</button>
      <button data-act="select" onClick={() => dispatch({ type: "select" })}>select</button>
      <table><tbody>{rows}</tbody></table>
    </section>
  );
}

export function EffectAndRef() {
  const [items, setItems] = useState(() => seed(N));
  const [selected, setSelected] = useState(0);
  const [ticks, setTicks] = useState(0);

  const commits = useRef(0);
  useEffect(() => {
    commits.current += 1;
  }, [ticks]);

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

export function ManualMemo() {
  const [items, setItems] = useState(() => seed(N));
  const [desk, setDesk] = useState(0);
  const [selected, setSelected] = useState(0);
  const [ticks, setTicks] = useState(0);

  const top = useMemo(() => rank(items, desk), [items, desk]);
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

export function HandlerReadsLatest() {
  const [items, setItems] = useState(() => seed(N));
  const [step, setStep] = useState(1);

  const onBump = (id: number) => setItems((list) => bump(list, id, step));

  const rows = items.map((item) => (
    <ActionRow key={item.id} id={item.id} label={item.label} score={item.score} selected={false} onBump={onBump} />
  ));

  return (
    <section>
      <output>{step}</output>
      <button data-act="step" onClick={() => setStep((n) => n + 1)}>step</button>
      <table><tbody>{rows}</tbody></table>
    </section>
  );
}
