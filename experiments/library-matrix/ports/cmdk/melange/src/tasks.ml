(* Work by kind, in the order in which the kinds came. [forEach] also visits the kinds that a task adds. *)
type 'kind t = ('kind, unit -> unit) Js.Map.t

let create () : 'kind t = Js.Map.make ()
let set (tasks : 'kind t) key run = ignore (Js.Map.set ~key ~value:run tasks)
let run (tasks : 'kind t) = Js.Map.forEach ~f:(fun run _ _ -> run ()) tasks
