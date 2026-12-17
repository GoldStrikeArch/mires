import MiniSearch from '../../../node_modules/minisearch/dist/es/index.js'

export function createSession(options, documents) {
  const index = new MiniSearch(options)
  for (const doc of documents) index.add(doc)
  return {
    documentCount: index.documentCount,
    termCount: index.termCount,
    search: (query, opts) => index.search(query, opts),
  }
}
