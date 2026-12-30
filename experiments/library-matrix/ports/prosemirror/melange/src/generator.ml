(* Makes the random content of the program: [random] shapes it and [letters] fills in the text. *)

type t = { schema : Model.schema; random : Random.t; letters : Random.t }

let alphabet = Text.of_string {js|etaoinshrdlucmfwypvbgkjqxzéßя語|js}
let astral = Array.map Text.of_string [| {js|😀|js}; {js|🎉|js}; {js|𝒳|js}; {js|🦀|js} |]
let attr name value = Name_map.of_list [ (name, value) ]
let level n = attr "level" (Json.Number n)
let order n = attr "order" (Json.Number n)
let node_type generator name = Schema.node_type generator.schema name
let mark ?attrs generator name = Mark.create (Schema.mark_type generator.schema name) ?attrs
let link generator n = mark generator "link" ~attrs:(attr "href" (Json.string (Printf.sprintf "/%d" (n mod 7))))
let comment generator n = mark generator "comment" ~attrs:(attr "id" (Json.Number (n mod 5)))
let below generator n = Random.below generator.random n

let write ?(lines = false) generator count =
  let unit i =
    if i mod 6 = 5 then Text.of_string (if lines && i mod 4 = 1 then "\n" else " ")
    else if (i + count) mod 17 = 3 then astral.(Random.below generator.letters (Array.length astral))
    else
      let letter = Random.below generator.letters (Text.length alphabet) in
      Text.slice alphabet letter (letter + 1)
  in
  Text.concat Text.empty (Array.init count unit)

let some count make =
  let made = Dynarray.create () in
  for _ = 1 to count do
    Dynarray.add_last made (make ())
  done;
  Dynarray.to_array made

let node ?attrs generator name children = Schema.node generator.schema name ?attrs ~content:(Fragment.of_nodes children)
let text ?marks generator content = Schema.text generator.schema content ?marks

let random_marks generator =
  match below generator 16 with
  | 0 -> [| mark generator "em" |]
  | 1 -> [| mark generator "strong" |]
  | 2 -> [| mark generator "strong"; link generator 2 |]
  | 3 -> [| link generator 3 |]
  | 4 -> [| mark generator "code" |]
  | 5 -> [| comment generator 1; comment generator 2 |]
  | _ -> Model.no_marks

let image generator =
  let src = Json.string (Printf.sprintf "/%d" (below generator 9)) in
  let alt = if below generator 2 = 1 then Json.String (write generator 4) else Null in
  Node_type.create (node_type generator "image") ~attrs:(Name_map.of_list [ ("src", src); ("alt", alt) ])

let random_inline generator () =
  match below generator 12 with
  | 0 -> image generator
  | 1 -> Node_type.create (node_type generator "hard_break")
  | _ ->
      let content = write generator (2 + below generator 24) in
      let marks = random_marks generator in
      text generator content ~marks

let random_paragraph generator () =
  node generator "paragraph" (some (1 + below generator 4) (random_inline generator))

let random_row generator () =
  let cell () = node generator "table_cell" [| random_paragraph generator () |] in
  node generator "table_row" (some 2 cell)

let rec random_block generator depth () =
  let some_of most make = some (1 + below generator most) make in
  match below generator (if depth < 2 then 12 else 6) with
  | 0 | 1 | 2 | 3 -> random_paragraph generator ()
  | 4 ->
      let attrs = level (1 + below generator 3) in
      node generator "heading" ~attrs [| text generator (write generator (3 + below generator 12)) |]
  | 5 -> node generator "code_block" [| text generator (write generator (8 + below generator 30) ~lines:true) |]
  | 6 -> node generator "horizontal_rule" [||]
  | 7 -> node generator "blockquote" (some_of 2 (random_block generator (depth + 1)))
  | 8 | 9 -> node generator "bullet_list" (some_of 4 (random_list_item generator depth))
  | 10 ->
      let attrs = order (1 + below generator 9) in
      node generator "ordered_list" ~attrs (some_of 4 (random_list_item generator depth))
  | _ -> node generator "table" (some_of 2 (random_row generator))

and random_list_item generator depth () =
  let first = random_paragraph generator () in
  let rest = if below generator 4 = 0 then [| random_block generator (depth + 1) () |] else [||] in
  node generator "list_item" (Array.append [| first |] rest)

let document generator blocks =
  if blocks = 0 then Option.get (Node_type.create_and_fill generator.schema.top_type)
  else node generator "doc" (some blocks (random_block generator 0))
