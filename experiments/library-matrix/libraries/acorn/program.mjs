// The program around `parse`: parses every source, then walks each AST.
import { Digest, Tree } from './digest.mjs'

function parseSource(parse, source, input) {
  const comments = []
  const options = {
    ecmaVersion: input.ecmaVersion,
    sourceType: input.sourceType,
    locations: input.locations,
    ranges: input.ranges,
  }
  if (input.comments) options.onComment = comments
  let program
  try {
    program = parse(source, options)
  } catch (error) {
    if (!(error instanceof SyntaxError)) throw error
    return {
      ok: false, message: error.message, pos: error.pos, line: error.loc.line, column: error.loc.column, raisedAt: error.raisedAt,
    }
  }
  const digest = new Digest()
  digest.child('program', program)
  for (const comment of comments) digest.comment(comment)
  const result = { ok: true, nodes: digest.nodes, types: digest.types(), comments: comments.length, hash: digest.hash }
  if (input.detail) {
    result.tree = Tree.of(program)
    result.commentList = comments.map(Tree.comment)
  }
  return result
}

export function createRun(parse) {
  return (input) => ({ files: input.sources.map((source) => parseSource(parse, source, input)) })
}
