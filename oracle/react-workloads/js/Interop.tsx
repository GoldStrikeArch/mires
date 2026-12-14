import { memo, useCallback, useState } from 'react';
import { Grid as TableView, Switcher as Controls, Trend as Plot, Details as Editor } from '@bench/widgets';
import type { Order, Options } from '@bench/widgets';

const Grid = memo(TableView);
const Switcher = memo(Controls);
const Trend = memo(Plot);
const Details = memo(Editor);

export function Interop({ data, options, tick }: { data: Order[]; options: Options; tick: number }) {
  const [selected, setSelected] = useState(0);
  const pick = useCallback((id: number) => setSelected(id), []);
  return (
    <section>
      <output>{tick}</output>
      <Switcher selected={selected} pick={pick} />
      <Details selected={selected} options={options} />
      <Grid data={data} selected={selected} pick={pick} />
      <Trend data={data} options={options} />
    </section>
  );
}
