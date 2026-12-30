(* create-context.js *)
open Vnode

type 'a props = { value : 'a; content : child }
type 'a t = { id : int; default : 'a; props : 'a props Type.Id.t; definition : definition }

let last_id = ref 0

let value_of { props; _ } (provider : component) =
  let { value; _ } = Dynamic.project props provider.props in
  value

(* The provider's instance hands itself to the subtree and forces its subscribers when [value]
   changes. *)
let install props id component =
  let subscribers = ref Int_map.empty and last_subscription = ref 0 in
  component.child_context <- Some (id, component);
  component.own_should_update <-
    Some
      (fun this next_props _ ->
        let { value; _ } = Dynamic.project props this.props in
        let { value = next; _ } = Dynamic.project props next_props in
        if value <> next then
          Int_map.iter
            (fun _ subscriber ->
              subscriber.force <- true;
              Component.enqueue_render subscriber)
            !subscribers;
        true);
  component.subscribe <-
    Some
      (fun subscriber ->
        incr last_subscription;
        let subscription = !last_subscription in
        subscribers := Int_map.add subscription subscriber !subscribers;
        let old = subscriber.own_will_unmount in
        subscriber.own_will_unmount <-
          Some
            (fun this ->
              subscribers := Int_map.remove subscription !subscribers;
              Option.iter (fun old -> old this) old))

let make default =
  incr last_id;
  let id = !last_id and props = Type.Id.make () in
  let render (this : component) =
    if Option.is_none this.child_context then install props id this;
    let { content; _ } = Dynamic.project props this.props in
    content
  in
  { id; default; props; definition = { Diff.fragment_definition with initial_state = Fun.const Diff.nothing; render } }

let provider { props; definition; _ } value children =
  Node (create (Component { definition; props = Dynamic (props, { value; content = List children }) }))
