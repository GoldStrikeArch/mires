// `salt` changes every label and id; the actions and the table sizes stay the same.
export const variant = (input, k) => ({ ...input, salt: input.salt + k })
