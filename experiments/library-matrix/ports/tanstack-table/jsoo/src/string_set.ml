module Table = Hashtbl.Make (String)

type t = unit Table.t

let create () : t = Table.create 16
let mem = Table.mem
let add set text = Table.replace set text ()
