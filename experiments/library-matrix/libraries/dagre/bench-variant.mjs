// `salt` changes every node and label size; the graphs keep their shape.
export const variant = (input, k) => ({ ...input, salt: input.salt + k })
