// Another order of the same values and another hash seed. Every value is still parsed.
export function variant(input, k) {
  const shift = input.values.length ? k % input.values.length : 0
  return { ...input, salt: (input.salt ?? 0) + k, values: [...input.values.slice(shift), ...input.values.slice(0, shift)] }
}
