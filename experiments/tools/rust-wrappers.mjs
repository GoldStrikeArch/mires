function toCamelCase(name) {
  return name.replace(/_([a-z0-9])/g, (_, ch) => ch.toUpperCase())
}

export function rustWrappers(source, extraRoots = []) {
  const exportManifest = parseExportManifest(source)
  const roots = [...exportManifest.map(([, root]) => root), ...extraRoots]
  const imports = roots.map((root) => {
    const exported = toCamelCase(root)
    return exported === root ? root : `${exported} as ${root}`
  })
  const wrappers = exportManifest.map(([name, root, arity, defaultAt, localName = name]) => {
    const arguments_ = ['a', 'b', 'c', 'd'].slice(0, arity)
    const parameters = arguments_.map((argument, index) =>
      index === defaultAt ? `${argument} = undefined` : argument,
    )
    return `function ${localName}(${parameters.join(', ')}) { return ${root}(${arguments_.join(', ')}) }`
  }).join('\n')
  const aliases = exportManifest
    .filter(([name, , , , localName = name]) => name !== localName)
    .map(([name, , , , localName]) => `const ${name} = ${localName}`)
    .join('\n')
  const names = exportManifest.map(([name]) => name)
  const code = [
    `import { ${imports.join(', ')} } from './program.js'`,
    '',
    wrappers,
    aliases,
  ].join('\n')
  return { code, names }
}

function parseExportManifest(source) {
  const start = source.indexOf('const PACKAGE_EXPORTS:')
  const end = source.indexOf('];', start)
  if (start < 0) throw new Error('entry.rs has no PACKAGE_EXPORTS manifest')
  if (end < 0) throw Error('Unterminated PACKAGE_EXPORTS manifest')
  const entries = []
  const tuple = /\(\s*"([^"]+)",\s*"([^"]+)",\s*(\d+),\s*(-?\d+),\s*"([^"]+)"\s*,?\s*\)/g
  for (const match of source.slice(start, end).matchAll(tuple)) {
    const [, name, root, arity, defaultAt, localName] = match
    if (Number(arity) > 4 || Number(defaultAt) < -1 || Number(defaultAt) >= Number(arity)) {
      throw Error('Invalid wrapper signature for ' + name)
    }
    entries.push([name, root, Number(arity), Number(defaultAt), localName])
  }
  if (entries.length === 0) throw new Error('entry.rs PACKAGE_EXPORTS manifest is empty')
  return entries
}
