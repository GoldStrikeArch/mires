// `salt` changes every person; the actions stay the same.
export const variant = (input, k) => ({ ...input, salt: input.salt + k })
