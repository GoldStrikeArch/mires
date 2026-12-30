// The user-written functions a schema description names. Every port contains the same ones.

export const transforms = {
  size: (value) => value.length,
  cents: (value) => Math.round(value * 100),
  upper: (value) => value.toUpperCase(),
  split: (value) => value.split(','),
  wrap: (value) => ({ value }),
  fullName: ({ first, last }) => `${first} ${last}`,
  toNumber(value, ctx) {
    const number = Number(value)
    if (Number.isNaN(number)) ctx.issues.push({ code: 'custom', path: [], message: 'Not a number', input: value })
    return Number.isNaN(number) ? undefined : number
  },
}

export const refinements = {
  even: (value) => value % 2 === 0,
  noSpaces: (value) => !value.includes(' '),
  passwordsMatch: ({ password, confirm }) => password === confirm,
  endAfterStart: ({ start, end }) => end >= start,
  notEmpty: (value) => Object.keys(value).length > 0,
}

export const superRefinements = {
  uniqueItems(items, ctx) {
    items.forEach((item, index) => {
      if (items.indexOf(item) < index) ctx.addIssue({ code: 'custom', path: [index], message: `Duplicate item at ${index}` })
    })
  },
  totalMatches({ items, total }, ctx) {
    let sum = 0
    for (const { qty, price } of items) sum += qty * price
    if (Math.abs(sum - total) > 0.005) ctx.addIssue({ code: 'custom', path: ['total'], message: 'Total does not match the items' })
  },
}
