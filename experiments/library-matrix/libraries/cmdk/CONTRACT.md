# cmdk

[Port notes](../../ports/cmdk/NOTES.md) · [Third-party notices](../THIRD-PARTY-NOTICES.md)

The reference is the published cmdk 1.1.1 with its Radix helpers, mounted in a command palette and driven by real input, keyboard, pointer and mouse events. Nothing in the package is replaced: `reference.mjs` passes the package to `program.mjs`, which holds the application, the user and the output.

`restricted.mjs` is a second JavaScript control: the same program on the published source (`restricted/`) without the dialog, the loading indicator, `asChild`, forwarded refs, `defaultValue`, the application's own `onKeyDown` and the server branch. It gives the same output as the reference on every case. It creates elements with `jsx`, as the ports and current compilers do; the published bundle calls `createElement`, which copies the props. **The ports implement `restricted.mjs`.** The dialog is never mounted, so the reference does not pay for it at run time, but its code is in the reference's bundle: compare sizes with `restricted.mjs`.

## What a port implements

- **`command-score`**: `commandScoreInner` with its memo table, the gap, space, jump, transposition, case and completeness factors, `formatInput`, keywords appended to the value.
- **`CommandRoot`**: the mutable state behind one ref (search, value, selected item id, count, scores, visible groups), the item, group and id tables, the store (`subscribe`, `snapshot`, `setState`, `emit`), the context, and the scheduler that runs keyed callbacks in the next layout effect. Filtering, sorting by moving DOM nodes, group sorting, first-item selection, movement by item, group and index, scrolling, focus, the key handler with vim keys, `loop`, `shouldFilter`, `filter`, controlled and uncontrolled `value`.
- **`CommandItem`, `CommandGroup`, `CommandList`, `CommandInput`, `CommandSeparator`, `CommandEmpty`, `useCommandState`**, with the same hooks, dependencies and component boundaries, including the `Primitive` component around each element and the `ResizeObserver` in the list. The store and the context may be one record in one context, and the root's refs one ref.
- **Application and driver**: everything in `program.mjs`.

## Data structures

The ports retain the upstream data structures where the language supports them.

- Maps from ids: scores (`filtered.items`), values and keywords, groups to their item sets, and the scheduled tasks. Sets of ids: all items, the items of a group, visible groups. A set of listeners.
- The memo table of `command-score` is a map keyed by the text `stringIndex,abbreviationIndex`, built on every call, and a new table for every score. A pair of numbers or a two-dimensional array is an optimisation.
- The DOM is queried where cmdk queries it: the valid items and the selected item on every use, `closest` for each moved item, the `id` attribute and the score of both items in every comparison of the sort. Nothing is kept between uses.

## Traps

- **The scheduler's callbacks add to the table while it is being walked.** `Map.forEach` visits keys added during the walk, `set` on a known key keeps its place, and the table is replaced afterwards, so a callback set again after its turn is lost. This is why `aria-activedescendant` is still empty after typing. Tasks 1 to 7 are the only keys.
- **Sorting moves nodes behind React's back.** The order at any time depends on earlier queries; an empty search does not restore it. React then places returning items relative to its own order.
- The group sort looks for a group whose `data-value` is the group's id. `data-value` holds the heading, so it never finds one. The lookup still scans the list for every visible group and is part of the work.
- A group without a heading gets the attribute `data-value="undefined"`.
- `value` is a string or absent; "" and absent differ in `setState`, not when read.
- Text is UTF-16: `charAt` past either end gives "", lowercase text can be longer than the original (`İ`), and skipped characters are counted in code units. `trim` and `\s` use JavaScript's white space.
- Values, keywords and names are compared after trimming. An item's value is its `value`, else its text if its child is a string, else its rendered text.
- An item's "selected" snapshot is true, false, or absent while nothing is selected, so losing the selection (no results) and finding one again renders every item. A boolean snapshot would skip that work.
- Every item subscribes to the store twice and re-runs its value effect on each render, as upstream does.
- Updates from passive effects wait for the scheduler. The driver flushes them by updating a small component in the same root, twice, after each action.

## Where cmdk itself fails

Random inputs found two states in which the published cmdk 1.1.1 throws. No case and no timed input reaches them, and a port need not fail the same way.

- **A group removed while `shouldFilter` is false and a search is typed.** The visible groups are not reset in that state. After `shouldFilter` is true again, the next item that mounts runs `sort` before `filterItems`, `allGroups.get(id)` is undefined, and React unmounts the menu: `TypeError: Cannot read properties of undefined (reading 'forEach')`.
- **A search with `İ` that ends in a doubled letter, such as "opy İsnn".** `formatInput` makes it one unit longer than the query. The transposition branch then steps over the end of the query, `indexOf("")` always finds something, and the recursion ends in `RangeError: Maximum call stack size exceeded`. The input keeps the previous text.

## The application

`Palette` keeps the catalogue (loose commands and groups), the filter switch, and the controlled value and search in state, and memoises the list, because an unmemoised list would render every item on each key. Commands come in three kinds: text child, explicit `value` with keywords, and element child whose text becomes the value. Group headings are text, an element or missing.

Two generators run side by side: `seed` chooses the actions, `seed + salt` the names, keywords and typed text. The user picks a command and types some of its characters in order (`recall` percent of them, at most `length`); `typo` types a random character. Text is changed with `setRangeText` and an `input` event. Other actions: `back`, `clear`, `paste`, the keys by name, `compose` (Enter during composition), `letter`, `hover`, `click`, `add`, `remove`, `regroup`, `rename`, `disable`, `add-group`, `drop-group`, `filtering` (toggles `shouldFilter`).

## Output

After each action: its name, the text of the input, the number of items in the DOM, the text of a component that shows `filtered.count`, the selected value or null, whether `aria-activedescendant` names the selected item, whether the empty message shows, the list's scroll position, renders of the item content, selections, `onValueChange` calls of the root, and a running hash. The hash covers the value of every `stride`-th item in DOM order, each group's value and `hidden` flag, and every selected value. With `detail`, also the container's `innerHTML`, with React's ids numbered by first appearance.

## Elm + JavaScript React

Elm owns the store, scoring, filtering, ordering, the choice of the next selection and the application's data and random choices; the host owns React, the DOM and the events. Label it a hybrid.

## Stress

`stress-typing` drives 20,000 commands in 40 groups through 11 typing steps.
`stress-edits` mixes typing, keys and edits over 10 steps. `stress-session`
runs 120 actions on 2,000 commands. The measurements include React updates
and browser layout. The `js-ids` control reads each item ID before sorting, as
the Elm port does.
