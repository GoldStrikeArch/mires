// Stands in for a third-party component: shipped as plain JS, compiled by no memoizing toolchain.
export function HostBadge({ id, label, selected }) {
  return (
    <li data-m="row" className={selected ? "sel" : ""}>
      <b>{id}</b>
      <span>{label}</span>
    </li>
  );
}
