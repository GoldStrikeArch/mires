(* A set of defined and undefined values with the equality of a JS [Set], for [uniqueCount]. *)

module Table = Hashtbl.Make (struct
  type t = Cell.t

  let equal (a : t) (b : t) =
    match (a, b) with
    | Text a, Text b -> String.equal a b
    | Number a, Number b -> Float.equal a b
    | Undefined, Undefined -> true
    | _ -> false

  let hash : t -> int = function
    | Text text -> Hashtbl.hash text
    | Number number -> Hashtbl.hash number
    | Undefined | Unset -> 0
end)

type t = unit Table.t

let create () : t = Table.create 16
let add set value = Table.replace set value ()
let size : t -> int = Table.length
