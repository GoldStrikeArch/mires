(* The effects, lifecycles and refs that the driver reports. *)
let entries : string Queue.t = Queue.create ()
let record entry = Queue.add entry entries
