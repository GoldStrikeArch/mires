// ---------------------------------------------------------------------------
// Compact constant-table decoders.
//
// Pure, self-contained decoders used to compact immutable constant arrays
// (`[u8; N]`, `[[u8; k]; N]`, `[u64; N]`, and `[(lo, hi); N]` range tables).
// ---------------------------------------------------------------------------

// Decodes an even-length hex string into a Uint8Array (`[u8; N]`).
globalThis.__rt.hex_u8 = (s) => {
  const n = s.length >>> 1;
  const out = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    const a = s.charCodeAt(i * 2);
    const b = s.charCodeAt(i * 2 + 1);
    out[i] = (((a & 15) + (a > 57 ? 9 : 0)) << 4) | ((b & 15) + (b > 57 ? 9 : 0));
  }
  return out;
};

// Decodes a hex string into an Array of `k`-byte Arrays (`[[u8; k]; N]`),
// e.g. `hex_u8_tuples("14305765", 2)` -> `[[20, 48], [87, 101]]`.
globalThis.__rt.hex_u8_tuples = (s, k) => {
  if (k <= 0) return [];
  const stride = k * 2;
  const n = (s.length / stride) | 0;
  const out = new Array(n);
  for (let i = 0, p = 0; i < n; i++) {
    const row = new Array(k);
    for (let j = 0; j < k; j++, p += 2) {
      const a = s.charCodeAt(p);
      const b = s.charCodeAt(p + 1);
      row[j] = (((a & 15) + (a > 57 ? 9 : 0)) << 4) | ((b & 15) + (b > 57 ? 9 : 0));
    }
    out[i] = row;
  }
  return out;
};

// Decodes concatenated 16-hex-char big-endian unsigned 64-bit chunks into an
// Array<BigInt> (`[u64; N]`), where each 16-char slice parses as
// `BigInt("0x" + slice)` (e.g. `"0000000000000001"` -> `BigInt(1)`).
globalThis.__rt.hex_u64 = (s) => {
  const n = s.length >>> 4;
  const out = new Array(n);
  for (let i = 0; i < n; i++) {
    out[i] = BigInt("0x" + s.slice(i * 16, i * 16 + 16));
  }
  return out;
};

// Decodes a 1-byte-aligned printable ASCII-varint-46 string into
// `Array<[number, number]>` (`[[lo, hi], ...]`).
//
// Alphabet: the 92 printable ASCII chars in 0x21..=0x7E excluding `"` (0x22)
// and `\` (0x5C), mapped contiguously to 0..=91:
//   0..=45  -> terminal base-46 digit `d`
//   46..=91 -> continuation base-46 digit `d - 46` (MSB-first / big-endian)
// Each decoded unsigned varint `v` is zigzag-decoded to a signed integer delta
// (`v % 2 === 1 ? -(v + 1) / 2 : v / 2`) and accumulated sequentially across
// `(lo, hi)` pairs starting from `cur = 0`: `lo = cur += d_lo; hi = cur += d_hi`.
globalThis.__rt.av46_pairs = (s) => {
  const out = [];
  const n = s.length;
  let i = 0;
  let cur = 0;
  const next = () => {
    let v = 0;
    while (i < n) {
      let d = s.charCodeAt(i++) - 33;
      if (d > 1) d--;
      if (d > 58) d--;
      if (d < 46) {
        v = v * 46 + d;
        break;
      }
      v = v * 46 + (d - 46);
    }
    return v % 2 === 1 ? -(v + 1) / 2 : v / 2;
  };
  while (i < n) {
    const lo = (cur += next());
    const hi = (cur += next());
    out.push([lo, hi]);
  }
  return out;
};
