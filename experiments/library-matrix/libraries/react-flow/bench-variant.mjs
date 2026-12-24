// `salt` changes node positions and sizes; the graph and the actions stay the same.
export const variant = (input, k) => ({ ...input, salt: input.salt + k })
