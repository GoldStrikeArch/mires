const wide = 1n
let cached
cached ||= wide
cached ??= 0
globalThis.__mires_post_es2018 = cached?.toString()
