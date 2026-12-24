(* `useVirtualizer` of @tanstack/react-virtual. Direct DOM updates are off, as by default. *)
open Js_of_ocaml

type direct = { mutable enabled : bool }
type measuring = { mutable from_ref : bool }

exception Direct_dom_updates

let count_renders = React.any (Js.wrap_callback (fun (renders : int) -> renders + 1))
let apply_direct_styles direct = if (React.current direct).enabled then raise Direct_dom_updates

let use_virtualizer ?(use_flush_sync = true) ?(direct_dom_updates = false) (config : Virtualizer.config) =
  let _, dispatch = React.use_reducer count_renders 0 in
  let rerender : unit React.dispatch = React.current (React.use_ref dispatch) in
  let direct = React.use_ref { enabled = direct_dom_updates } in
  (React.current direct).enabled <- direct_dom_updates;
  let measuring = React.use_ref { from_ref = false } in
  let on_change instance sync =
    apply_direct_styles direct;
    if use_flush_sync && sync && not (React.current measuring).from_ref then React.flush_signal rerender
    else React.signal rerender;
    match config.on_change with Some on_change -> on_change instance sync | None -> ()
  in
  let resolved = { config with on_change = Some on_change } in
  let instance, _ = React.use_state (fun () -> Virtualizer.make resolved) in
  Virtualizer.set_options instance resolved;
  React.use_mount_effect (fun () -> Virtualizer.did_mount instance);
  React.use_layout_effect (fun () ->
      apply_direct_styles direct;
      Virtualizer.will_update instance);
  React.use_layout_effect (fun () -> apply_direct_styles direct);
  instance
