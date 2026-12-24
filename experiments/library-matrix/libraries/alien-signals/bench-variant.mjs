// `salt` shifts every generated value, so each call has new content and the same operations.
export const variant = (input, k) => ({ ...input, salt: input.salt + k })
