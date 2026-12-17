export function variant({ text }, k) {
  return { text: text + k.toString(36).padStart(10, '0'), seed: k >>> 0 }
}
