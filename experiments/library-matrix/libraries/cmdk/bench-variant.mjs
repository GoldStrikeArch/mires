// `salt` changes the command names, keywords and typed text; the kinds of action stay the same.
export const variant = (input, k) => ({ ...input, salt: input.salt + k })
