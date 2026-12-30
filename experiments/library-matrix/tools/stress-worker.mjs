import { writeSync } from 'node:fs'
import { runStress } from './lib/stress-cell.mjs'

const chunks = []
for await (const chunk of process.stdin) chunks.push(chunk)
const result = await runStress(JSON.parse(Buffer.concat(chunks).toString('utf8')), {
  heartbeat: (label) => writeSync(2, `\u0001heartbeat ${label}\n`),
})
process.stdout.write(JSON.stringify({ ...result, maxRssKb: process.resourceUsage().maxRSS }))
