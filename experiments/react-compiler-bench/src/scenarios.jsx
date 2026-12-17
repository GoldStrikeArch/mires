import React, { createContext, useContext, useState } from "react";
import { renderToString } from "react-dom/server";

// Optional render-count telemetry hook used by the benchmark harness to count
// how many child component renders actually executed (zero overhead when null).
let renderCounters = null;
export function setRenderCounters(counters) {
  renderCounters = counters;
}
function bumpCounter(name) {
  if (renderCounters !== null) {
    renderCounters[name] = (renderCounters[name] || 0) + 1;
  }
}

// ============================================================================
// Scenario 1: Analytics Data Grid & Filterable Dashboard (500 rows)
// ============================================================================

const REGIONS = ["US", "EU", "APAC"];
const CATEGORIES = ["Compute", "Storage", "Network", "AI"];

function buildAnalyticsDataset() {
  const rows = [];
  for (let i = 0; i < 500; i++) {
    const id = i + 1;
    const region = REGIONS[i % 3];
    const category = CATEGORIES[(i * 7 + 3) % 4];
    const amountCents = 1250 + ((i * 7919 + 104729) % 98750);
    const latencyMs = 12 + ((i * 3571 + 17) % 480);
    const score = 40 + ((i * 101 + 13) % 61);
    const active = (i * 5 + 1) % 4 !== 0;
    const title = `${category} node-${id} (${region})`;
    rows.push({ id, title, region, category, amountCents, latencyMs, score, active });
  }
  return rows;
}

function formatCents(cents) {
  const dollars = Math.floor(cents / 100);
  const rem = cents % 100;
  return `$${dollars}.${rem < 10 ? "0" : ""}${rem}`;
}

function computeAnalytics(rows, query, regionFilter, sortBy) {
  const q = query.trim().toLowerCase();
  const filtered = [];
  for (let i = 0; i < rows.length; i++) {
    const r = rows[i];
    if (regionFilter !== "ALL" && r.region !== regionFilter) continue;
    if (q.length > 0 && !r.title.toLowerCase().includes(q)) continue;
    filtered.push(r);
  }

  filtered.sort((a, b) => {
    if (sortBy === "amount") {
      return b.amountCents - a.amountCents || a.id - b.id;
    }
    if (sortBy === "latency") {
      return a.latencyMs - b.latencyMs || a.id - b.id;
    }
    return b.score - a.score || a.id - b.id;
  });

  let totalRevenue = 0;
  let activeCount = 0;
  let scoreSum = 0;
  const latencies = [];
  const regCounts = [0, 0, 0];
  const regRev = [0, 0, 0];

  for (let i = 0; i < filtered.length; i++) {
    const r = filtered[i];
    totalRevenue += r.amountCents;
    if (r.active) activeCount += 1;
    scoreSum += r.score;
    latencies.push(r.latencyMs);
    const rIdx = r.region === "US" ? 0 : r.region === "EU" ? 1 : 2;
    regCounts[rIdx] += 1;
    regRev[rIdx] += r.amountCents;
  }

  latencies.sort((a, b) => a - b);
  const p95 =
    latencies.length === 0
      ? 0
      : latencies[Math.min(latencies.length - 1, Math.floor((latencies.length * 95) / 100))];
  const avgScore = filtered.length === 0 ? 0 : Math.floor(scoreSum / filtered.length);

  return {
    rows: filtered,
    totalRevenue,
    activeCount,
    p95,
    avgScore,
    regions: [
      { name: "US", count: regCounts[0], revenue: regRev[0] },
      { name: "EU", count: regCounts[1], revenue: regRev[1] },
      { name: "APAC", count: regCounts[2], revenue: regRev[2] },
    ],
  };
}

function StatCard({ label, value, testId }) {
  bumpCounter("StatCard");
  return (
    <div className="stat-card" data-testid={testId}>
      <span className="stat-label">{label}</span>
      <strong className="stat-value">{value}</strong>
    </div>
  );
}

function RegionBreakdown({ regions, totalRevenue }) {
  bumpCounter("RegionBreakdown");
  return (
    <ul className="region-list" data-testid="region-breakdown">
      {regions.map((reg) => {
        const pct = totalRevenue === 0 ? 0 : Math.floor((reg.revenue * 100) / totalRevenue);
        return (
          <li key={reg.name} className="region-item" data-region={reg.name}>
            <span className="region-name">{reg.name}</span>
            <span className="region-count">{reg.count}</span>
            <span className="region-rev">{formatCents(reg.revenue)}</span>
            <span className="region-pct">{`${pct}%`}</span>
          </li>
        );
      })}
    </ul>
  );
}

function DataRow({ row, selected, onSelect }) {
  bumpCounter("DataRow");
  const cls = selected ? "data-row is-selected" : "data-row";
  return (
    <tr className={cls} data-row-id={row.id} aria-selected={selected}>
      <td className="col-id">{row.id}</td>
      <td className="col-title">{row.title}</td>
      <td className="col-region">{row.region}</td>
      <td className="col-cat">{row.category}</td>
      <td className="col-amount">{formatCents(row.amountCents)}</td>
      <td className="col-lat">{`${row.latencyMs}ms`}</td>
      <td className="col-score">{row.score}</td>
      <td className="col-status">{row.active ? "active" : "idle"}</td>
      <td className="col-act">
        <button type="button" data-select-id={row.id} onClick={() => onSelect(row.id)}>
          Select
        </button>
      </td>
    </tr>
  );
}

export function AnalyticsDashboard() {
  bumpCounter("AnalyticsDashboard");
  const [dataset] = useState(buildAnalyticsDataset);
  const [query, setQuery] = useState("");
  const [regionFilter, setRegionFilter] = useState("ALL");
  const [sortBy, setSortBy] = useState("amount");
  const [darkTheme, setDarkTheme] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [selectedId, setSelectedId] = useState(-1);

  const view = computeAnalytics(dataset, query, regionFilter, sortBy);

  const handleSelect = (id) => {
    setSelectedId(id);
  };

  const rootClass = darkTheme ? "dashboard theme-dark" : "dashboard theme-light";
  const sidebarClass = sidebarOpen ? "sidebar is-open" : "sidebar is-closed";

  return (
    <div className={rootClass} data-testid="analytics-dashboard">
      <header className="dash-toolbar">
        <h1>Analytics Grid</h1>
        <span data-testid="row-count">{view.rows.length}</span>
        <span data-testid="selected-id">{selectedId}</span>
        <button type="button" data-action="toggle-theme" onClick={() => setDarkTheme((d) => !d)}>
          Theme
        </button>
        <button
          type="button"
          data-action="toggle-sidebar"
          onClick={() => setSidebarOpen((o) => !o)}
        >
          Sidebar
        </button>
        <button type="button" data-action="sort-amount" onClick={() => setSortBy("amount")}>
          SortAmount
        </button>
        <button type="button" data-action="sort-latency" onClick={() => setSortBy("latency")}>
          SortLatency
        </button>
        <button type="button" data-action="sort-score" onClick={() => setSortBy("score")}>
          SortScore
        </button>
        <button type="button" data-action="region-all" onClick={() => setRegionFilter("ALL")}>
          All
        </button>
        <button type="button" data-action="region-us" onClick={() => setRegionFilter("US")}>
          US
        </button>
        <button type="button" data-action="region-eu" onClick={() => setRegionFilter("EU")}>
          EU
        </button>
        <button type="button" data-action="query-ai" onClick={() => setQuery("AI")}>
          QueryAI
        </button>
        <button type="button" data-action="query-clear" onClick={() => setQuery("")}>
          QueryClear
        </button>
      </header>
      <aside className={sidebarClass} data-testid="dash-sidebar">
        <RegionBreakdown regions={view.regions} totalRevenue={view.totalRevenue} />
      </aside>
      <section className="stat-grid">
        <StatCard label="Revenue" value={formatCents(view.totalRevenue)} testId="stat-rev" />
        <StatCard label="Active" value={String(view.activeCount)} testId="stat-active" />
        <StatCard label="P95" value={`${view.p95}ms`} testId="stat-p95" />
        <StatCard label="AvgScore" value={String(view.avgScore)} testId="stat-score" />
      </section>
      <table className="data-table">
        <tbody>
          {view.rows.map((row) => (
            <DataRow
              key={row.id}
              row={row}
              selected={row.id === selectedId}
              onSelect={handleSelect}
            />
          ))}
        </tbody>
      </table>
    </div>
  );
}

// ============================================================================
// Scenario 2: Deep Recursive File Tree Explorer (341 nodes, 4 levels deep)
// ============================================================================

const LANGS = ["rs", "ts", "js", "md"];

function buildFileTree() {
  let nextId = 1;
  function makeNode(name, depth) {
    const id = nextId++;
    if (depth === 4) {
      const bytes = 400 + ((id * 173 + 29) % 9600);
      const errors = id % 7 === 0 ? (id % 3) + 1 : 0;
      const lang = LANGS[id % 4];
      return { id, name: `${name}.${lang}`, isDir: false, bytes, errors, children: [] };
    }
    const children = [];
    for (let i = 0; i < 4; i++) {
      const childName =
        depth === 0
          ? `pkg-${i}`
          : depth === 1
            ? `mod-${i}`
            : depth === 2
              ? `sub-${i}`
              : `file-${i}`;
      children.push(makeNode(childName, depth + 1));
    }
    return { id, name, isDir: true, bytes: 0, errors: 0, children };
  }
  return makeNode("workspace", 0);
}

function summarizeTree(node, filterTerm, collapsedId) {
  const q = filterTerm.trim().toLowerCase();
  const selfMatch = q.length === 0 || node.name.toLowerCase().includes(q);
  if (!node.isDir) {
    if (!selfMatch) return null;
    return {
      id: node.id,
      name: node.name,
      isDir: false,
      totalBytes: node.bytes,
      totalErrors: node.errors,
      fileCount: 1,
      collapsed: false,
      children: [],
    };
  }
  const collapsed = node.id === collapsedId;
  let totalBytes = 0;
  let totalErrors = 0;
  let fileCount = 0;
  const keptChildren = [];
  for (let i = 0; i < node.children.length; i++) {
    const sub = summarizeTree(node.children[i], filterTerm, collapsedId);
    if (sub !== null) {
      totalBytes += sub.totalBytes;
      totalErrors += sub.totalErrors;
      fileCount += sub.fileCount;
      keptChildren.push(sub);
    }
  }
  if (keptChildren.length === 0 && !selfMatch) return null;
  return {
    id: node.id,
    name: node.name,
    isDir: true,
    totalBytes,
    totalErrors,
    fileCount,
    collapsed,
    children: collapsed ? [] : keptChildren,
  };
}

function StatusBar({ tick, totalBytes, totalErrors, fileCount }) {
  bumpCounter("StatusBar");
  return (
    <div className="tree-status" data-testid="tree-status">
      <span data-testid="tree-tick">{tick}</span>
      <span data-testid="tree-files">{fileCount}</span>
      <span data-testid="tree-bytes">{totalBytes}</span>
      <span data-testid="tree-errors">{totalErrors}</span>
    </div>
  );
}

function TreeNode({ node, depth, onToggle }) {
  bumpCounter("TreeNode");
  const cls = node.isDir ? "tree-node is-dir" : "tree-node is-file";
  return (
    <li className={cls} data-node-id={node.id} data-depth={depth}>
      <div className="tree-row">
        <span className="tree-name">{node.name}</span>
        <span className="tree-bytes">{`${node.totalBytes}B`}</span>
        {node.totalErrors > 0 ? <span className="tree-err">{`!${node.totalErrors}`}</span> : null}
        {node.isDir ? (
          <button type="button" data-toggle-node={node.id} onClick={() => onToggle(node.id)}>
            {node.collapsed ? "+" : "-"}
          </button>
        ) : null}
      </div>
      {node.children.length > 0 ? (
        <ul className="tree-children">
          {node.children.map((child) => (
            <TreeNode key={child.id} node={child} depth={depth + 1} onToggle={onToggle} />
          ))}
        </ul>
      ) : null}
    </li>
  );
}

export function FileTreeExplorer() {
  bumpCounter("FileTreeExplorer");
  const [root] = useState(buildFileTree);
  const [tick, setTick] = useState(0);
  const [filterTerm, setFilterTerm] = useState("");
  const [collapsedId, setCollapsedId] = useState(-1);

  const summary = summarizeTree(root, filterTerm, collapsedId);

  const handleToggle = (id) => {
    setCollapsedId((prev) => (prev === id ? -1 : id));
  };

  return (
    <div className="file-explorer" data-testid="file-explorer">
      <header className="explorer-bar">
        <StatusBar
          tick={tick}
          totalBytes={summary ? summary.totalBytes : 0}
          totalErrors={summary ? summary.totalErrors : 0}
          fileCount={summary ? summary.fileCount : 0}
        />
        <button type="button" data-action="tick" onClick={() => setTick((t) => t + 1)}>
          Tick
        </button>
        <button type="button" data-action="filter-mod2" onClick={() => setFilterTerm("mod-2")}>
          FilterMod2
        </button>
        <button type="button" data-action="filter-rs" onClick={() => setFilterTerm(".rs")}>
          FilterRs
        </button>
        <button type="button" data-action="filter-clear" onClick={() => setFilterTerm("")}>
          FilterClear
        </button>
        <button type="button" data-action="collapse-2" onClick={() => setCollapsedId(2)}>
          CollapsePkg0
        </button>
        <button type="button" data-action="expand-all" onClick={() => setCollapsedId(-1)}>
          ExpandAll
        </button>
      </header>
      <ul className="tree-root">
        {summary ? <TreeNode node={summary} depth={0} onToggle={handleToggle} /> : null}
      </ul>
    </div>
  );
}

// ============================================================================
// Scenario 3: Reactive 25x12 Spreadsheet & Formula Engine (300 cells)
// ============================================================================

const SHEET_ROWS = 25;
const SHEET_COLS = 12;

function evaluateSheet(revision) {
  const rows = [];
  const colTotals = new Array(SHEET_COLS).fill(0);
  let grandTotal = 0;

  for (let r = 0; r < SHEET_ROWS; r++) {
    const vals = new Array(SHEET_COLS);
    let rowSum = 0;
    for (let c = 0; c < 8; c++) {
      const v = ((r * 13 + c * 7 + revision * 3 + 5) % 97) + 10;
      vals[c] = v * 100; // fixed-point hundredths for exact integer parity
      rowSum += vals[c];
    }
    vals[8] = rowSum; // SUM(C0..C7)
    const rowAvg = Math.floor(rowSum / 8);
    vals[9] = rowAvg; // AVG(C0..C7)
    const weighted = Math.floor((rowSum * 115) / 100) - Math.floor((vals[0] * 25) / 100);
    vals[10] = weighted; // C8 * 1.15 - C0 * 0.25
    const denom = rowAvg > 100 ? rowAvg : 100;
    vals[11] = Math.floor((weighted * 100) / denom); // C10 / MAX(C9, 1.00)

    for (let c = 0; c < SHEET_COLS; c++) {
      colTotals[c] += vals[c];
    }
    grandTotal += weighted;
    rows.push({ rowIndex: r, vals });
  }
  return { rows, colTotals, grandTotal };
}

function formatFixed2(hundredths) {
  const neg = hundredths < 0;
  const abs = neg ? -hundredths : hundredths;
  const whole = Math.floor(abs / 100);
  const frac = abs % 100;
  return `${neg ? "-" : ""}${whole}.${frac < 10 ? "0" : ""}${frac}`;
}

function FormulaBar({ activeCell, sheet }) {
  bumpCounter("FormulaBar");
  const r = Math.floor(activeCell / SHEET_COLS);
  const c = activeCell % SHEET_COLS;
  const val = sheet.rows[r].vals[c];
  const formula =
    c < 8
      ? `=${formatFixed2(val)}`
      : c === 8
        ? `=SUM(R${r}C0:R${r}C7)`
        : c === 9
          ? `=AVG(R${r}C0:R${r}C7)`
          : c === 10
            ? `=C8*1.15-C0*0.25`
            : `=C10/MAX(C9,1)`;
  return (
    <div className="formula-bar" data-testid="formula-bar">
      <span data-testid="active-coord">{`R${r}C${c}`}</span>
      <span data-testid="active-formula">{formula}</span>
      <span data-testid="active-val">{formatFixed2(val)}</span>
      <span data-testid="grand-total">{formatFixed2(sheet.grandTotal)}</span>
    </div>
  );
}

function SheetCell({ cellId, value, isFormula, active, onFocus }) {
  bumpCounter("SheetCell");
  const cls = active
    ? "sheet-cell is-active"
    : isFormula
      ? "sheet-cell is-formula"
      : "sheet-cell";
  return (
    <td className={cls} data-cell-id={cellId} onClick={() => onFocus(cellId)}>
      {formatFixed2(value)}
    </td>
  );
}

function SheetRow({ row, activeCell, onFocus }) {
  bumpCounter("SheetRow");
  return (
    <tr className="sheet-row" data-row={row.rowIndex}>
      {row.vals.map((val, c) => {
        const cellId = row.rowIndex * SHEET_COLS + c;
        return (
          <SheetCell
            key={c}
            cellId={cellId}
            value={val}
            isFormula={c >= 8}
            active={cellId === activeCell}
            onFocus={onFocus}
          />
        );
      })}
    </tr>
  );
}

export function SpreadsheetGrid() {
  bumpCounter("SpreadsheetGrid");
  const [revision, setRevision] = useState(0);
  const [activeCell, setActiveCell] = useState(0);

  const sheet = evaluateSheet(revision);

  const handleFocus = (cellId) => {
    setActiveCell(cellId);
  };

  return (
    <div className="spreadsheet" data-testid="spreadsheet">
      <header className="sheet-controls">
        <FormulaBar activeCell={activeCell} sheet={sheet} />
        <button type="button" data-action="recalc" onClick={() => setRevision((r) => r + 1)}>
          Recalc
        </button>
        <button
          type="button"
          data-action="move-cursor"
          onClick={() => setActiveCell((c) => (c + 13) % (SHEET_ROWS * SHEET_COLS))}
        >
          MoveCursor
        </button>
      </header>
      <table className="sheet-table">
        <tbody>
          {sheet.rows.map((row) => (
            <SheetRow key={row.rowIndex} row={row} activeCell={activeCell} onFocus={handleFocus} />
          ))}
        </tbody>
        <tfoot>
          <tr className="sheet-footer">
            {sheet.colTotals.map((tot, c) => (
              <td key={c} className="col-total">
                {formatFixed2(tot)}
              </td>
            ))}
          </tr>
        </tfoot>
      </table>
    </div>
  );
}

// ============================================================================
// Scenario 4: Multi-Field Validated Checkout + Live Rule Engine + Context
// ============================================================================

const CurrencyContext = createContext({ code: "USD", symbol: "$", ratePct: 100 });

const LINE_ITEMS = [
  { sku: "CORE-1", name: "Compiler License", unitCents: 19900 },
  { sku: "EDGE-2", name: "Edge Runtime Pack", unitCents: 8900 },
  { sku: "PRO-3", name: "Profiler Addon", unitCents: 4900 },
  { sku: "SUP-4", name: "Priority Support", unitCents: 14900 },
];

function validateEmail(s) {
  const at = s.indexOf("@");
  if (at <= 0) return false;
  const dot = s.indexOf(".", at + 2);
  return dot > at + 1 && dot + 2 <= s.length;
}

function luhnCheck(digits) {
  let sum = 0;
  let count = 0;
  let dbl = false;
  for (let i = digits.length - 1; i >= 0; i--) {
    const ch = digits.charCodeAt(i);
    if (ch >= 48 && ch <= 57) {
      let d = ch - 48;
      if (dbl) {
        d *= 2;
        if (d > 9) d -= 9;
      }
      sum += d;
      dbl = !dbl;
      count += 1;
    }
  }
  return count >= 8 && sum % 10 === 0;
}

function passwordEntropyScore(pw) {
  let lower = false;
  let upper = false;
  let digit = false;
  let sym = false;
  for (let i = 0; i < pw.length; i++) {
    const c = pw.charCodeAt(i);
    if (c >= 97 && c <= 122) lower = true;
    else if (c >= 65 && c <= 90) upper = true;
    else if (c >= 48 && c <= 57) digit = true;
    else sym = true;
  }
  const classes = (lower ? 1 : 0) + (upper ? 1 : 0) + (digit ? 1 : 0) + (sym ? 1 : 0);
  return Math.min(100, pw.length * 4 + classes * 15);
}

function evaluateCheckout(form) {
  const errors = [];
  if (form.customer.trim().length < 2) errors.push("Customer name too short");
  if (!validateEmail(form.email)) errors.push("Invalid email");
  if (!luhnCheck(form.taxId)) errors.push("Invalid tax checksum");
  const entropy = passwordEntropyScore(form.token);
  if (entropy < 60) errors.push("Weak API token");

  let subtotalCents = 0;
  for (let i = 0; i < LINE_ITEMS.length; i++) {
    subtotalCents += LINE_ITEMS[i].unitCents * form.qtys[i];
  }

  let discountPct = 0;
  if (form.coupon === "MIRES20") discountPct = 20;
  else if (form.coupon === "SAVE10") discountPct = 10;
  else if (form.coupon.length > 0) errors.push("Unknown coupon");

  const discountCents = Math.floor((subtotalCents * discountPct) / 100);
  const afterDiscount = subtotalCents - discountCents;
  const taxRate = form.country === "DE" ? 19 : form.country === "GB" ? 20 : 8;
  const taxCents = Math.floor((afterDiscount * taxRate) / 100);
  const shippingCents = form.express ? 2500 : afterDiscount >= 30000 ? 0 : 900;
  const totalCents = afterDiscount + taxCents + shippingCents;

  return {
    errors,
    entropy,
    subtotalCents,
    discountCents,
    taxCents,
    shippingCents,
    totalCents,
    valid: errors.length === 0,
  };
}

function formatMoney(cents, currency) {
  const converted = Math.floor((cents * currency.ratePct) / 100);
  const whole = Math.floor(converted / 100);
  const rem = converted % 100;
  return `${currency.symbol}${whole}.${rem < 10 ? "0" : ""}${rem}`;
}

function LineItemRow({ item, qty, onInc }) {
  bumpCounter("LineItemRow");
  const currency = useContext(CurrencyContext);
  return (
    <li className="line-item" data-sku={item.sku}>
      <span className="item-name">{item.name}</span>
      <span className="item-qty">{qty}</span>
      <span className="item-total">{formatMoney(item.unitCents * qty, currency)}</span>
      <button type="button" data-inc-sku={item.sku} onClick={onInc}>
        +1
      </button>
    </li>
  );
}

function InvoiceSummary({ evaluation }) {
  bumpCounter("InvoiceSummary");
  const currency = useContext(CurrencyContext);
  return (
    <section className="invoice-summary" data-testid="invoice-summary">
      <div data-testid="inv-currency">{currency.code}</div>
      <div data-testid="inv-subtotal">{formatMoney(evaluation.subtotalCents, currency)}</div>
      <div data-testid="inv-discount">{formatMoney(evaluation.discountCents, currency)}</div>
      <div data-testid="inv-tax">{formatMoney(evaluation.taxCents, currency)}</div>
      <div data-testid="inv-shipping">{formatMoney(evaluation.shippingCents, currency)}</div>
      <strong data-testid="inv-total">{formatMoney(evaluation.totalCents, currency)}</strong>
      <span data-testid="inv-entropy">{evaluation.entropy}</span>
      <span data-testid="inv-valid">{evaluation.valid ? "valid" : "invalid"}</span>
      <ul className="error-list">
        {evaluation.errors.map((err, idx) => (
          <li key={idx} className="error-item">
            {err}
          </li>
        ))}
      </ul>
    </section>
  );
}

export function CheckoutValidator() {
  bumpCounter("CheckoutValidator");
  const [form, setForm] = useState(() => ({
    customer: "Ada Lovelace",
    email: "ada@analytical.io",
    country: "US",
    coupon: "SAVE10",
    taxId: "79927398713",
    token: "Mires#2026!Secure",
    express: false,
    qtys: [1, 2, 1, 1],
  }));
  const [useEur, setUseEur] = useState(false);

  const evaluation = evaluateCheckout(form);
  const currency = useEur
    ? { code: "EUR", symbol: "E", ratePct: 92 }
    : { code: "USD", symbol: "$", ratePct: 100 };

  const bumpQty = (idx) => {
    setForm((prev) => {
      const nextQtys = prev.qtys.slice();
      nextQtys[idx] = (nextQtys[idx] % 5) + 1;
      return { ...prev, qtys: nextQtys };
    });
  };

  return (
    <CurrencyContext.Provider value={currency}>
      <div className="checkout" data-testid="checkout">
        <header className="checkout-controls">
          <button type="button" data-action="toggle-currency" onClick={() => setUseEur((e) => !e)}>
            ToggleCurrency
          </button>
          <button
            type="button"
            data-action="cycle-coupon"
            onClick={() =>
              setForm((p) => ({
                ...p,
                coupon: p.coupon === "SAVE10" ? "MIRES20" : p.coupon === "MIRES20" ? "BAD" : "SAVE10",
              }))
            }
          >
            CycleCoupon
          </button>
          <button
            type="button"
            data-action="toggle-express"
            onClick={() => setForm((p) => ({ ...p, express: !p.express }))}
          >
            ToggleExpress
          </button>
          <button
            type="button"
            data-action="cycle-country"
            onClick={() =>
              setForm((p) => ({
                ...p,
                country: p.country === "US" ? "DE" : p.country === "DE" ? "GB" : "US",
              }))
            }
          >
            CycleCountry
          </button>
          <button type="button" data-action="bump-item-0" onClick={() => bumpQty(0)}>
            Bump0
          </button>
        </header>
        <ul className="line-items">
          {LINE_ITEMS.map((item, idx) => (
            <LineItemRow
              key={item.sku}
              item={item}
              qty={form.qtys[idx]}
              onInc={() => bumpQty(idx)}
            />
          ))}
        </ul>
        <InvoiceSummary evaluation={evaluation} />
      </div>
    </CurrencyContext.Provider>
  );
}

// ============================================================================
// SSR helpers matching the Rust exports
// ============================================================================

export function renderS1() {
  return renderToString(<AnalyticsDashboard />);
}
export function renderS2() {
  return renderToString(<FileTreeExplorer />);
}
export function renderS3() {
  return renderToString(<SpreadsheetGrid />);
}
export function renderS4() {
  return renderToString(<CheckoutValidator />);
}
