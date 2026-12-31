export const variant = (input, k) => {
  // Upstream @excalidraw/element treats seed 0 (and int32 -2147483648 after bit-masking)
  // as falsy and falls back to Math.random(). Keep generated variant seeds inside the
  // deterministic domain.
  let seed = (input.seed + k) | 0
  if (seed === 0 || seed === -2147483648) seed = (seed + 1) | 0
  return { ...input, seed }
}
