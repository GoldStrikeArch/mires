(* Work by kind, in the order in which the kinds came. A [Hashtbl] has no order, so a queue holds the
   kinds that are still to run. *)
type 'kind t = { runs : ('kind, unit -> unit) Hashtbl.t; order : 'kind Queue.t }

let create () = { runs = Hashtbl.create 8; order = Queue.create () }

let set { runs; order } kind run =
  if not (Hashtbl.mem runs kind) then Queue.add kind order;
  Hashtbl.replace runs kind run

(* Also runs the kinds that a task adds. *)
let rec run ({ runs; order } as tasks) =
  match Queue.take_opt order with
  | None -> ()
  | Some kind ->
    (Hashtbl.find runs kind) ();
    run tasks
