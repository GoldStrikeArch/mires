// Transform the same Rollup output that the full adapter uses. A dependency
// upgrade must trigger a review if a removed operation changes shape.
export function matched(source) {
  function replace(needle, replacement) {
    if (source.split(needle).length !== 2) throw Error('Review ProseMirror control at ' + needle)
    source = source.replace(needle, () => replacement)
  }
  replace(String.raw`const v8InternHack = (() => {
    let { stack } = new Error("/");
    if (!stack || !/\n\s*at\s/.test(stack))
        return s => s;
    let obj = Object.create(null);
    return s => { obj[s]; return s; };
})();
`, '')
  replace('return v8InternHack(this.text.slice(from, to));', 'return this.text.slice(from, to);')
  replace('this.withText(v8InternHack(this.text.slice(from, to)))', 'this.withText(this.text.slice(from, to))')
  replace('    if (!b.content.size)\n        a.type.compatibleContent(b.type);\n', '')
  replace('f(child, nodeStart + pos, parent || null, i)', 'f(child, nodeStart + pos, parent || null)')
  if (source.includes('v8InternHack')) throw Error('Unexpected ProseMirror intern call')
  return source
}
