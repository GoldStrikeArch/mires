// `salt` changes the typed text and the values; the edits stay the same.
export const variant = (input, k) => ({ ...input, salt: input.salt + k })
