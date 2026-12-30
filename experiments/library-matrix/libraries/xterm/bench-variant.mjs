// The k-th variant reseeds the generator, so every word, colour, chunk boundary and size of the
// output changes, while the schedule of operations and the byte budget stay the same.
export const variant = (input, k) => ({ ...input, salt: input.salt + k * 7919 })
