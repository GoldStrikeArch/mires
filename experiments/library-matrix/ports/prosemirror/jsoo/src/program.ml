(* The seeded program of libraries/prosemirror/program.mjs. *)

let leaf_text = Text.of_unit 0xfffc

let describe doc =
  Node.check doc;
  let content = Model.content doc in
  let text =
    Fragment.text_between content ~from:0 ~upto:content.size ~block_separator:(Text.of_string "\n") ~leaf_text
  in
  [| content.size; Fragment.child_count content; Hash.node 0 doc; Hash.text 0 text |]

let difference a b =
  let a = Model.content a and b = Model.content b in
  match (Diff.find_start a b 0, Diff.find_end a b a.size b.size) with
  | Some start, Some (end_a, end_b) -> Some [| start; end_a; end_b |]
  | _ -> None

let ints values = Host.array (Array.map Host.int values)
let texts values = Host.array (Array.map Host.text values)

let steps values =
  Host.array (Array.map (fun step -> Host.json (Step_json.to_json step)) (Dynarray.to_array values))

let node doc = Host.json (Fragment.node_to_json doc)

let round { Collaboration.first; sent; second; rebased; cursor; doc; equal } =
  let counts = [| first; sent; second; Dynarray.length rebased; cursor |] in
  Host.array (Array.append (Array.map Host.int (Array.append counts (describe doc))) [| Host.bool equal |])

let run input =
  let schema = Schema.create ~nodes:Specs.nodes ~marks:Specs.marks ~top_node:"doc" in
  let seed = Host.seed input in
  let letters = Random.create (seed + Host.salt input) in
  let generator = { Generator.schema; random = Random.create seed; letters } in
  let editing = Editing.create generator in
  let parse source =
    Probes.message (fun () -> Text.of_string (Content_match.to_text (Content_match.parse source schema.node_types)))
  in
  let expressions = Array.map parse (Host.expressions input) in
  let start = Generator.document generator (Host.blocks input) in
  let probes = if Host.probe input then Probes.run generator start else [||] in

  let author = Author.create start in
  for _ = 1 to Host.edits input do
    Editing.edit editing author
  done;
  let edited = author.doc in
  let saved = Node.of_json schema (Fragment.node_to_json edited) in

  let tr = Transform.create edited in
  let undone = Author.replay tr author.undoable (Host.undo input) Author.inverse_of in
  let middle = tr.doc in
  let redone = Author.replay tr undone (Dynarray.length undone) Author.step_of in

  let rounds = Dynarray.create () in
  let shared = ref tr.doc in
  for _ = 1 to Host.rounds input do
    let round = Collaboration.collaborate schema editing !shared (Host.burst input) in
    Dynarray.add_last rounds round;
    shared := round.doc
  done;
  let rounds = Dynarray.to_array rounds and shared = !shared in
  let history = Collaboration.compress author.log in

  let tally { Editing.applied; idle; rejected } = ints [| applied; idle; rejected |] in
  let difference a b = Option.fold (difference a b) ~none:Host.null ~some:ints in
  let equal a b = Host.bool (Fragment.equal_node a b) in
  let detail () =
    Host.obj
      [
        ("start", node start);
        ("steps", steps history);
        ("rejections", texts (Dynarray.to_array editing.rejections));
        ("edited", node edited);
        ("middle", Host.text (Fragment.node_to_text middle));
        ("rebased", Host.array (Array.map (fun { Collaboration.rebased; _ } -> steps rebased) rounds));
        ("shared", node shared);
      ]
  in
  Host.obj
    ([
       ("expressions", texts expressions);
       ("probes", texts probes);
       ("phases", Host.array (Array.map (fun doc -> ints (describe doc)) [| start; edited; middle |]));
       ("operations", Host.array (Array.map tally editing.tallies));
       ( "steps",
         ints
           [|
             Dynarray.length author.log;
             Dynarray.length history;
             Dynarray.length author.undoable;
             Dynarray.length redone;
           |] );
       ( "differences",
         Host.array [| difference start edited; difference edited middle; difference edited shared |] );
       ("restored", Host.array [| equal saved edited; equal tr.doc edited |]);
       ("rounds", Host.array (Array.map round rounds));
       ("hash", Host.int editing.hash);
     ]
    @ if Host.detail input then [ ("detail", detail ()) ] else [])
