(* `useVirtualizer` of @tanstack/react-virtual. Direct DOM updates are off, as by default. *)
type direct = { mutable enabled : bool }

exception Direct_dom_updates

let apply_direct_styles (direct : direct React.ref) = if direct.current.enabled then raise Direct_dom_updates

let use_virtualizer ?(use_flush_sync = true) ?(direct_dom_updates = false) (config : Virtualizer.config) =
  let _, dispatch = React.use_counter (fun [@u] renders -> renders + 1) 0 in
  let rerender = (React.use_ref dispatch).current in
  let direct = React.use_ref { enabled = direct_dom_updates } in
  direct.current.enabled <- direct_dom_updates;
  let measuring_from_ref = React.use_ref false in
  let resolved =
    { config with
      on_change =
        Some
          (fun [@u] instance sync ->
            apply_direct_styles direct;
            if use_flush_sync && sync && not measuring_from_ref.current then React.Dom.flush_sync rerender
            else rerender () [@u];
            match config.on_change with Some on_change -> on_change instance sync [@u] | None -> ()) }
  in
  let instance, _ = React.use_state (fun () -> Virtualizer.make resolved) in
  Virtualizer.set_options instance resolved;
  React.use_layout_effect_once (fun () -> Some (Virtualizer.did_mount instance));
  React.use_layout_effect (fun () ->
      apply_direct_styles direct;
      Virtualizer.will_update instance;
      None);
  React.use_layout_effect (fun () ->
      apply_direct_styles direct;
      None);
  instance
