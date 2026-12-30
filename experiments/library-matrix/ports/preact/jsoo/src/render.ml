(* render.js *)
open Vnode

(* A container and the tree last rendered into it, which Preact keeps in a field of the container. *)
type root = { container : Host.node; mutable tree : Vnode.t option }

let create_root container = { container; tree = None }

let render child ({ container; tree } as root) =
  options.on_root child container;
  let vnode = create (Fragment (List [| child |])) in
  root.tree <- Some vnode;
  let commit = Diff.new_commit () in
  let start = match tree with Some old -> old.dom | None -> Host.first_child container in
  ignore (Diff.diff container vnode tree Int_map.empty (Props.namespace_of container) commit start);
  Diff.commit_root commit vnode;
  (* The live children are tracked on [children] after diffing. *)
  vnode.kind <- Fragment Empty
