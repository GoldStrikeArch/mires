import {memo, useCallback, useMemo, useState, type ChangeEvent} from "react";

type SectionSpec = {id: number, count: number, minimum: number};
const Field = memo(function Field({id, minimum}: {id: number, minimum: number}) {
  const [value, setValue] = useState("item");
  const valid = value.length >= minimum;
  const change = useCallback((event: ChangeEvent<HTMLInputElement>) => setValue(event.target.value), []);
  const input = useMemo(() => <input value={value} onChange={change}/>, [value, change]);
  return useMemo(() => <label className={valid ? "valid" : "invalid"}>
    {id}{input}<small>{valid ? "" : "Too short"}</small>
  </label>, [id, input, valid]);
});

const Section = memo(function Section({id, count, minimum}: SectionSpec) {
  const fields = useMemo(() => Array.from({length: count}, (_, i) => {
    const field = id * 100 + i;
    return <Field key={field} id={field} minimum={minimum + i % 3}/>;
  }), [id, count, minimum]);
  return <fieldset><legend>{id}</legend>{fields}</fieldset>;
});

type FormProps = {schema: SectionSpec[], cross: boolean, extended: boolean, status: number};
export function Form({schema, cross, extended, status}: FormProps) {
  const [value, setAccount] = useState("acme");
  const change = useCallback((event: ChangeEvent<HTMLInputElement>) => setAccount(event.target.value), []);
  const extra = cross ? value.length % 4 : 0;
  const sections = useMemo(() => schema.filter(spec => extended || spec.id < 10).map(spec =>
    <Section key={spec.id} id={spec.id} count={spec.count} minimum={spec.minimum + extra}/>
  ), [schema, extended, extra]);
  const validation = status === 1 ? "Checking" : status === 2 ? "Available" :
    status === 3 ? "Taken" : value.length < 4 ? "Too short" : "";
  const account = useMemo(() => <label>Account<input value={value} onChange={change}/></label>, [value, change]);
  const output = useMemo(() => <output>{validation}</output>, [validation]);
  return <form>{account}{output}{sections}</form>;
}
