(* The commands of the palette and their generator. *)
type kind = Text_child | Explicit_value | Element_child
type heading_style = Missing | Element | Title

type command = {
  id : string;
  name : Text.t;
  kind : kind;
  keywords : Text.t array;
  shortcut : string;
  disabled : bool;
}

type group = { id : string; title : Text.t; style : heading_style; pinned : bool; commands : command array }
type t = { loose : command array; groups : group array }

let filter keep values = Array.of_list (List.filter keep (Array.to_list values))
let add value values = Array.append values [| value |]
let commands { loose; groups } = Array.concat (loose :: List.map (fun group -> group.commands) (Array.to_list groups))
let has id commands = Array.exists (fun (command : command) -> String.equal command.id id) commands

(* Changes the list that has the command. The other groups stay the same records. *)
let change_commands { loose; groups } id change =
  let change_group group = if has id group.commands then { group with commands = change group.commands } else group in
  { loose = (if has id loose then change loose else loose); groups = Array.map change_group groups }

let without_command catalog id =
  change_commands catalog id (filter (fun (command : command) -> not (String.equal command.id id)))

let replace_command catalog (command : command) =
  change_commands catalog command.id
    (Array.map (fun (old : command) -> if String.equal old.id command.id then command else old))

(* [place] 0 is the list outside the groups, [place] n the n-th group. *)
let with_command { loose; groups } place command =
  if place = 0 then { loose = add command loose; groups }
  else
    let add_to n group = if n = place - 1 then { group with commands = add command group.commands } else group in
    { loose; groups = Array.mapi add_to groups }

let with_group catalog group = { catalog with groups = add group catalog.groups }

let without_group catalog id =
  { catalog with groups = filter (fun (group : group) -> not (String.equal group.id id)) catalog.groups }

type generator = {
  pick : int -> int;
  distinct : int;
  disabled_share : int;
  blank : bool;
  pin_first : bool;
  mutable next_command : int;
  mutable next_group : int;
}

let generator ~pick ~distinct ~disabled ~blank ~pinned =
  { pick; distinct; disabled_share = disabled; blank; pin_first = pinned; next_command = 0; next_group = 0 }

let choose { pick; _ } values = values.(pick (Array.length values))

let command_number generator =
  let n = generator.next_command in
  generator.next_command <- n + 1;
  n

let name_for generator n =
  let verb = choose generator Words.verbs in
  let noun = choose generator Words.nouns in
  Text.concat [ verb; Text.space; noun; Text.space; Text.of_string (string_of_int (n mod generator.distinct)) ]

let new_name generator = name_for generator (command_number generator)

(* The order of the random numbers matters, so they are taken in [let]s and by [Array.init]. *)
let new_command generator =
  let n = command_number generator in
  let kind = choose generator [| Text_child; Explicit_value; Element_child |] in
  let name = if generator.blank && n = 0 then Text.empty else name_for generator n in
  let count = generator.pick 4 in
  let keywords = Array.init count (fun _ -> choose generator Words.keywords) in
  let letter = Char.chr (Char.code 'A' + generator.pick 26) in
  let disabled = generator.pick 100 < generator.disabled_share in
  { id = "c" ^ string_of_int n; name; kind; keywords; shortcut = "Ctrl+" ^ String.make 1 letter; disabled }

let new_group generator size =
  let n = generator.next_group in
  generator.next_group <- n + 1;
  let heading = choose generator Words.headings in
  { id = "g" ^ string_of_int n;
    title = Text.concat [ heading; Text.space; Text.of_string (string_of_int n) ];
    style = (match n mod 4 with 3 -> Missing | 1 -> Element | _ -> Title);
    pinned = generator.pin_first && n = 0;
    commands = Array.init size (fun _ -> new_command generator) }

let make generator ~commands ~groups =
  let share = commands / (groups + 1) in
  let loose = Array.init (commands - (share * groups)) (fun _ -> new_command generator) in
  { loose; groups = Array.init groups (fun _ -> new_group generator share) }
