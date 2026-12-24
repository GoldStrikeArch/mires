(* Hash.js of Immutable.js 5.2.1 for the two key kinds of the contract. *)

(* [smi]: copies the sign bit into bit 30, so every hash is a 31-bit small integer. *)
let smi i32 = (i32 lsr 1) land 0x40000000 lor (i32 land lnot 0x40000000)

(* What the map needs of a key: [hash], [hashCollisionKey] and [is]. [@u] makes Melange call a
   functor argument's functions directly; js_of_ocaml ignores it. *)
module type S = sig
  type t

  val hash : (t -> int[@u])

  (* The secondary hash that indexes a large collision node. *)
  val hash_collision : (t -> int[@u])
  val equal : (t -> t -> bool[@u])
end

let polynomial base text =
  let hashed = ref 0 in
  for i = 0 to String.length text - 1 do
    hashed := (base * !hashed) + Char.code (String.unsafe_get text i)
  done;
  !hashed

module Text : S with type t = string = struct
  type t = string

  (* [hashString], the JVM's string hash. *)
  let hash = fun [@u] text -> smi (polynomial 31 text)

  (* Immutable draws an odd base at random per process. This is the fallback of its formula. *)
  let hash_collision = fun [@u] text -> polynomial 0x9e37 text
  let equal = fun [@u] a b -> String.equal a b
end

module Number : S with type t = int = struct
  type t = int

  (* [hashNumber] of an int32. *)
  let hash = fun [@u] n -> smi n
  let hash_collision = fun [@u] n -> smi n
  let equal = fun [@u] a b -> Int.equal a b
end
