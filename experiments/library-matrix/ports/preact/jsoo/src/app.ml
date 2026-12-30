open Vnode

type props = { size : int; depth : int; breadth : int; hint : string }
type theme = Light | Dark

let theme_name = function Light -> "light" | Dark -> "dark"
let theme_slot = Hooks.slot ()
let table_slot = Hooks.slot ()
let toggle_slot = Hooks.slot ()
let toolbar_slot = Hooks.slot ()

let app =
  Component.functional (fun { size; depth; breadth; hint } ->
      let theme, set_theme = Hooks.use_state theme_slot Light in
      let { Store.rows; selected }, dispatch =
        Hooks.use_reducer table_slot Store.reduce { rows = [||]; selected = 0 }
      in
      let toggle_theme =
        Hooks.use_memo toggle_slot [] (fun () () ->
            set_theme (function Light -> Dark | Dark -> Light))
      in
      let toolbar =
        Hooks.use_memo toolbar_slot [ Int size ] (fun () -> Table.toolbar { size; dispatch; toggle_theme })
      in
      let row (item : Store.row) =
        Table.row ~key:(Id item.id) { item; selected = item.id = selected; dispatch }
      in
      let guarded kind = Widgets.(boundary ~key:(Name (fuse_name kind)) (fuse kind)) in
      let stats = h "p" [] (Table.stats (Array.length rows, selected)) in
      let table =
        h "table"
          [ class_name "table table-hover table-striped test-data" ]
          (h "tbody" [] (List (Array.map row rows)))
      in
      let tree = h "ul" [ class_name "tree" ] (Widgets.branch { path = "0"; depth; breadth }) in
      let form = Widgets.form hint in
      let groups = Table.groups () in
      let fuses = List (Array.map guarded [| Widgets.Render; Layout; Effect |]) in
      Context.provider Widgets.theme (theme_name theme)
        [| h "div" [ class_name "container" ] (List [| toolbar; stats; table; tree; form; groups; fuses |]) |])
