// A scope: what surrounds it, and the names it declares.

type t = {
  flags: int,
  variables: array<string>,
  lexical: array<string>,
  functions: array<string>,
}

let top = 1
let func = 2
let async = 4
let generator = 8
let arrow = 16
let simpleCatch = 32
let super = 64
let directSuper = 128
let classStaticBlock = 256
let classFieldInit = 512
let switchBody = 1024
let var = top ||| func ||| classStaticBlock

let functionFlags = (~isAsync, ~isGenerator) =>
  func ||| (isAsync ? async : 0) ||| (isGenerator ? generator : 0)

let create = flags => {
  flags,
  variables: [],
  lexical: [],
  functions: [],
}

let has = (scope, flags) => (scope.flags &&& flags) != 0
let declares = (names, name) => names->Array.includes(name)

// How a name is bound. `Outside` is a function's name as seen inside the function, which declares
// nothing.
type binding = Var | Lexical | Function | SimpleCatch | Outside
