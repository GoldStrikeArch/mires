// The salt seeds the generator of letters only: every variant makes the same edits at the same
// positions of a document with the same shape and text lengths, but with other text.
export const variant = (input, k) => ({ ...input, salt: input.salt + k })
