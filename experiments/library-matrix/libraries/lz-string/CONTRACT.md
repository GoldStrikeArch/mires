# lz-string 1.5.0

The matrix exercises the ten public compression and decompression methods in the package's five formats. The `raw`, `base64`, `utf16`, `uri` and `bytes` names select the unadorned methods and their Base64, UTF16, EncodedURIComponent and Uint8Array variants.

Inputs have an `op`, a `format` and `data`. JSON represents strings as arrays of UTF-16 code units, preserving isolated surrogates and NUL. The Uint8Array representation uses unsigned bytes in big-endian order. Results preserve every element, null result and exception. Null inputs and empty inputs have separate cases. Decoders accept the published wire format independently of the port's encoder.

`roundtrip`, the benchmark's compress-then-decompress operation, is outside the parity domain for null data. The reference adapter throws there, because it reads `.length` of the decoder's `null`. That throw comes from the adapter, not from lz-string: all ten methods accept null, as the `compress-null-*` and `decompress-null-*` cases show. Ports return an empty array for it, as they do for null data in every operation, and the corpus never passes `roundtrip` null.

The compressor uses whole UTF-16 phrases as dictionary keys and tracks pending literals separately. Prefix-code pairs change the cost of hashing and copying long phrases. Keep those implementations in separate variants.

For Base64 and URI decoding, build one reverse table per alphabet and reuse it across calls. npm initializes each table on its first lookup. Elm initializes both at module load. URI spaces map to `+`. Unknown code units contribute zero bits, as in npm's bitwise operations on `undefined`. The phrase dictionaries are fresh for each call.

The deterministic corpus includes examples from the published test suite, mixed scripts, byte-width and dictionary-width boundaries, surrogate halves, truncated streams and odd byte lengths. The timing cases use about 100,000 code units of newline-delimited JSON and an equally long seeded string of printable characters. Each case compresses to Base64, decompresses, checks every unit and returns the two lengths. The variant bijectively renames ASCII letters throughout the record while preserving its JSON syntax, length and symbol repetition pattern.

The reference uses the original UMD source published as `lz-string@1.5.0`. The harness postinstall step wraps that source as an ES module so the browser and Node use the same package code.
