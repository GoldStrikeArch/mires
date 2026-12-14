import * as Toggle from '@radix-ui/react-toggle-group';
import { flexRender, getCoreRowModel, useReactTable } from '@tanstack/react-table';
import { useForm } from 'react-hook-form';
import { Package, Truck, Store, BarChart3 } from 'lucide-react';
import { Line, LineChart } from 'recharts';

export type Order = { id: number; price: number; qty: number };
export type Options = { line: { color: string }; min: number };
type Selection = { selected: number; pick: (id: number) => void };

const columns = [
  { accessorKey: 'id' },
  { accessorKey: 'price' },
  { accessorKey: 'qty' },
  { id: 'total', accessorFn: (row: Order) => row.qty * row.price },
];

export function Grid({ data, selected, pick }: Selection & { data: Order[] }) {
  const table = useReactTable({ data, columns, getCoreRowModel: getCoreRowModel(), autoResetAll: false });
  return (
    <table>
      <tbody>
        {table
          .getRowModel()
          .rows.slice(0, 40)
          .map((row) => (
            <tr
              key={row.id}
              className={row.original.id === selected ? 'selected' : 'normal'}
              onClick={() => pick(row.original.id)}
            >
              {row.getVisibleCells().map((cell) => (
                <td key={cell.id}>{flexRender(cell.column.columnDef.cell, cell.getContext())}</td>
              ))}
            </tr>
          ))}
      </tbody>
    </table>
  );
}

export function Switcher({ selected, pick }: Selection) {
  return (
    <Toggle.Root type="single" value={String(selected)} onValueChange={(v) => v && pick(+v)}>
      {[Package, Truck, Store, BarChart3].map((Icon, i) => (
        <Toggle.Item key={i} value={String(i)} aria-label={'Order ' + i}>
          <Icon />
        </Toggle.Item>
      ))}
    </Toggle.Root>
  );
}

export function Details({ selected, options }: { selected: number; options: Options }) {
  const { register, watch } = useForm({ mode: 'onChange' });
  return (
    <form>
      <label>
        Order {selected}
        <input type="number" {...register('amount', { min: options.min })} min={options.min} />
      </label>
      <strong>{watch('amount', '')}</strong>
    </form>
  );
}

export function Trend({ data, options }: { data: Order[]; options: Options }) {
  return (
    <LineChart data={data} width={500} height={145}>
      <Line dataKey="price" dot={false} stroke={options.line.color} isAnimationActive={false} />
    </LineChart>
  );
}
