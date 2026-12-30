// `salt` changes every tile's size, position, title and colour; the actions stay the same.
export const variant = (input, k) => ({ ...input, salt: input.salt + k })
