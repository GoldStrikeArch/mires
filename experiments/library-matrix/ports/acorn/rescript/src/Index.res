// acorn 8.19.2's `parse`: parses every source and walks its AST.

type input = {
  sources: array<string>,
  sourceType: string,
  ecmaVersion: int,
  locations: bool,
  ranges: bool,
  comments: bool,
  detail: bool,
}

@tag("ok")
type file =
  | @as(true)
  Success({
      nodes: int,
      types: dict<int>,
      comments: int,
      hash: int,
      tree?: JSON.t,
      commentList?: array<JSON.t>,
    })
  | @as(false) Failure({message: string, pos: int, line: int, column: int, raisedAt: int})

type output = {files: array<file>}

let describe = (parser: State.t, program, ~detail) => {
  let digest = Digest.create()
  digest->Digest.mixTree(program)
  parser.comments->Array.forEach(comment => digest->Digest.mixComment(comment))
  let {nodes, hash} = digest
  let types = Digest.types(digest)
  let comments = parser.comments->Array.length
  if detail {
    let commentList = parser.comments->Array.map(Tree.ofComment)
    Success({nodes, types, comments, hash, tree: Tree.ofNode(program), commentList})
  } else {
    Success({nodes, types, comments, hash})
  }
}

let parseSource = (source, {sourceType, ecmaVersion, locations, ranges, comments, detail}) => {
  let options: State.options = {
    // Years count as the editions they brought.
    ecmaVersion: ecmaVersion >= 2015 ? ecmaVersion - 2009 : ecmaVersion,
    inModule: sourceType == "module",
    locations,
    ranges,
    comments,
  }
  let parser = Parser.create(options, source)
  switch Parser.parse(parser) {
  | program => describe(parser, program, ~detail)
  | exception State.SyntaxError({message, pos, loc: {line, column}, raisedAt}) =>
    Failure({message, pos, line, column, raisedAt})
  }
}

let run = (input: input): output => {
  files: input.sources->Array.map(source => parseSource(source, input)),
}
