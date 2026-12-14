// Scenario table for the React memoization matrix. Each entry names a root component that
// exists twice with identical DOM output: in `src/` (Rust, compiled by Mires) and in `tsx/`.
//
// A step is one user action. `act(driver, i)` performs it; `i` is 0 for the counted run and
// increases when the step is repeated for timing. `compute` gives, per probe name, how many
// executions of that derived computation the action actually requires (default 0).

const click = (act) => (d) => d.click(act);
const patch = (next) => (d, i) => d.render({ ...d.props, ...next(d.props, i) });

const tick = { name: "unrelated state", act: click("tick") };
const select = { name: "move selection", act: click("select") };
const edit = { name: "edit one item", act: click("edit") };
const list = [tick, select, edit];

const entries = Array.from({ length: 2000 }, (_, id) => ({ id, score: (id * 37) % 101 }));
const patchedEntries = entries.map((entry, i) => (i % 101 === 0 ? { ...entry, score: entry.score + 50 } : entry));
const topEntryIds = entries
  .filter((entry) => entry.id % 5 === 0)
  .sort((a, b) => b.score - a.score || a.id - b.id)
  .slice(0, 20)
  .map((entry) => entry.id);

export const scenarios = [
  {
    id: "list-stateful-parent",
    component: "ListStatefulParent",
    shape: "stateful parent, pure row component, map().collect()",
    steps: [
      ...list,
      { name: "swap two items", act: click("swap") },
      { name: "remove one item", act: click("remove") },
    ],
  },
  {
    id: "list-prop-parent",
    component: "ListPropParent",
    shape: "exported parent driven only by scalar props",
    props: { selected: 0, ticks: 0, rev: 0 },
    steps: [
      { name: "unrelated prop", act: patch((p) => ({ ticks: p.ticks + 1 })) },
      { name: "move selection", act: patch((p) => ({ selected: (p.selected + 7) % 200 })) },
      { name: "edit one item", act: patch((p) => ({ rev: p.rev + 1 })) },
    ],
  },
  {
    id: "list-early-return",
    component: "ListEarlyReturn",
    shape: "parent returns early for the empty state",
    steps: list,
  },
  {
    id: "list-rsx-for",
    component: "ListRsxFor",
    shape: "list written inline in the markup (`for` in rsx!, map in JSX)",
    steps: list,
  },
  {
    id: "list-imperative-push",
    component: "ListImperativePush",
    shape: "list accumulated with a loop and push",
    steps: list,
  },
  {
    id: "list-filter-map",
    component: "ListFilterMap",
    shape: "filter().map() chain",
    steps: [...list, { name: "toggle filter", act: click("filter") }],
  },
  {
    id: "list-enumerate",
    component: "ListEnumerate",
    shape: "enumerate().map() with the index as a prop",
    steps: list,
  },
  {
    id: "list-helper-fn",
    component: "ListHelperFn",
    shape: "rows produced by a plain function, not a component",
    steps: list,
  },
  {
    id: "list-inline-items",
    component: "ListInlineItems",
    shape: "rows written as inline host elements",
    steps: list,
  },
  {
    id: "list-inline-handlers",
    component: "ListInlineHandlers",
    shape: "inline rows that each close over a handler",
    steps: [tick, { name: "pick one row", act: click("pick-9") }, edit],
  },
  {
    id: "list-string-keys",
    component: "ListStringKeys",
    shape: "string keys",
    steps: list,
  },
  {
    id: "list-wide-row",
    component: "ListWideRow",
    shape: "row with 20 props",
    steps: list,
  },
  {
    id: "list-nested",
    component: "ListNested",
    shape: "groups of rows, each group fed a freshly filtered collection",
    steps: list,
  },
  {
    id: "item-stateful",
    component: "ItemStateful",
    shape: "row with its own state",
    steps: [...list, { name: "toggle one item", act: click("open-9") }],
  },
  {
    id: "item-callbacks",
    component: "ItemCallbacks",
    shape: "row receives a parent callback",
    steps: [tick, select, { name: "item handler", act: click("bump-9") }],
  },
  {
    id: "item-callbacks-apart",
    component: "ItemCallbacksApart",
    shape: "same, callback declared away from the list that uses it",
    steps: [tick, select, { name: "item handler", act: click("bump-9") }],
  },
  {
    id: "item-struct-prop",
    component: "ItemStructProp",
    shape: "row receives the whole record and destructures it",
    steps: list,
  },
  {
    id: "item-struct-fields",
    component: "ItemStructFields",
    shape: "row receives the whole record and reads its fields",
    steps: list,
  },
  {
    id: "item-collection-prop",
    component: "ItemCollectionProp",
    shape: "row receives a collection",
    steps: list,
  },
  {
    id: "item-option-prop",
    component: "ItemOptionProp",
    shape: "row receives an optional prop",
    steps: list,
  },
  {
    id: "item-enum-prop",
    component: "ItemEnumProp",
    shape: "row receives an enum prop",
    steps: list,
  },
  {
    id: "item-children",
    component: "ItemChildren",
    shape: "row wraps children",
    steps: list,
  },
  {
    id: "item-extern-component",
    component: "ItemExternComponent",
    shape: "row is a third-party component no toolchain compiled",
    steps: list,
  },
  {
    id: "derived-helper",
    component: "DerivedHelper",
    shape: "ranking computed by a helper during render",
    steps: [
      tick,
      select,
      { name: "change helper input", act: click("desk"), compute: { rank: 1 } },
      { name: "edit one item", act: click("edit"), compute: { rank: 1 } },
    ],
  },
  {
    id: "derived-chain",
    component: "DerivedChain",
    shape: "filter, order and sum helpers with different inputs",
    steps: [
      tick,
      select,
      { name: "change order only", act: click("flip"), compute: { order: 1 } },
      { name: "change filter", act: click("floor"), compute: { filter: 1, order: 1, sum: 1 } },
    ],
  },
  {
    id: "derived-custom-hook",
    component: "DerivedCustomHook",
    shape: "ranking computed inside a custom hook",
    steps: [tick, select, { name: "change hook state", act: click("desk"), compute: { rank: 1 } }],
  },
  {
    id: "derived-struct-state",
    component: "DerivedStructState",
    shape: "ranking reads two fields of one state object",
    steps: [
      { name: "change unread field", act: click("tick") },
      { name: "change read field", act: click("desk"), compute: { rank: 1 } },
    ],
  },
  {
    id: "derived-js-prop",
    component: "DerivedJsProp",
    shape: "exported component ranks an array received from JS",
    props: { data: entries, desk: 0, selected: topEntryIds[0] },
    steps: [
      { name: "move selection", act: patch((_, i) => ({ selected: topEntryIds[1 + (i % 2)] })) },
      { name: "change helper input", act: patch((p) => ({ desk: (p.desk + 1) % 5 })), compute: { rank: 1 } },
      {
        name: "new array from JS",
        act: patch((_, i) => ({ data: i % 2 === 0 ? patchedEntries : entries })),
        compute: { rank: 1 },
      },
    ],
  },
  {
    id: "derived-value-equal",
    component: "DerivedValueEqual",
    shape: "derived collection that is recreated with equal contents",
    steps: [
      tick,
      { name: "edit leaves result equal", act: click("relabel"), compute: { visible: 1 } },
      { name: "edit changes result", act: click("rescore"), compute: { visible: 1, describe: 1 } },
    ],
  },
  {
    id: "siblings-stateful",
    component: "SiblingsStateful",
    shape: "sibling panels reading different state",
    steps: [
      { name: "change first sibling", act: click("alpha") },
      { name: "change second sibling", act: click("beta") },
    ],
  },
  {
    id: "siblings-prop-parent",
    component: "SiblingsPropParent",
    shape: "sibling panels under an exported prop-only parent",
    props: { alpha: 0, beta: 0, gamma: 0 },
    steps: [
      { name: "change first sibling", act: patch((p) => ({ alpha: p.alpha + 1 })) },
      { name: "change second sibling", act: patch((p) => ({ beta: p.beta + 1 })) },
    ],
  },
  {
    id: "static-subtree",
    component: "StaticSubtree",
    shape: "static markup next to changing state",
    steps: [tick],
  },
  {
    id: "static-collection-prop",
    component: "StaticCollectionProp",
    shape: "constant collection built in render and passed to a child",
    steps: [tick],
  },
  {
    id: "conditional-branch",
    component: "ConditionalBranch",
    shape: "if/else between two subtrees next to a list",
    steps: [tick, select, { name: "swap branch", act: click("toggle") }, tick],
  },
  {
    id: "children-passthrough",
    component: "ChildrenPassthrough",
    shape: "list passed as children through a wrapper component",
    steps: [tick, select, { name: "change wrapper prop", act: click("retitle") }],
  },
  {
    id: "context-consumers",
    component: "ContextConsumers",
    shape: "rows read one field of a context value",
    steps: [
      tick,
      { name: "change unread context field", act: click("density") },
      { name: "change read context field", act: click("theme") },
    ],
  },
  {
    id: "reducer-dispatch",
    component: "ReducerDispatch",
    shape: "reducer state, rows dispatch through a callback",
    steps: [tick, select, { name: "item handler", act: click("bump-9") }],
  },
  {
    id: "effect-and-ref",
    component: "EffectAndRef",
    shape: "parent also owns an effect and a ref",
    steps: list,
  },
  {
    id: "manual-memo",
    component: "ManualMemo",
    shape: "ranking wrapped in a manual memo hook",
    steps: [
      tick,
      select,
      { name: "change helper input", act: click("desk"), compute: { rank: 1 } },
      { name: "edit one item", act: click("edit"), compute: { rank: 1 } },
    ],
  },
  {
    id: "handler-reads-latest",
    component: "HandlerReadsLatest",
    shape: "row handler needs the latest value of unrelated state",
    steps: [
      { name: "item handler", act: click("bump-9") },
      { name: "change state the handler reads", act: click("step") },
      { name: "item handler again", act: click("bump-9") },
    ],
  },
];
