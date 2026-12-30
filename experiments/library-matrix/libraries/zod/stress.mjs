// Inputs come from the seeded generator, one seed per call. The `js` arm of tools/stress.mjs is the
// published package with generated object parsers (JIT); restricted.mjs is the jitless control.
import { eventDefs, events, eventsSchema, records, recordSchema } from './generate.mjs'

const seeds = (count, make) => Array.from({ length: count }, (_, k) => make(k + 1))

export const load = (count) => [
  { id: 'records-100k', note: '100,000 nested account records, 10% invalid; js is the JIT build', inputs: seeds(count, (seed) => ({ schema: recordSchema, values: records(seed, 100000) })) },
  { id: 'unions-100k', note: '100,000 events of plain and recursive unions, 10% invalid; js is the JIT build', inputs: seeds(count, (seed) => ({ schema: eventsSchema, defs: eventDefs, values: events(seed, 100000) })) },
]
