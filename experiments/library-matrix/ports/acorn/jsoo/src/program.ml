(* acorn 8.19.2's [parse]: parses every source and walks its AST. *)

type request = {
  sources : string list;
  options : State.options;
  detail : bool;  (** Whether to return the ESTree JSON too. *)
}

(* Years count as the editions they brought. *)
let ecma_version year = if year >= 2015 then year - 2009 else year

let describe_error message pos (loc : Ast.position) raised_at =
  Json.obj
    [
      ("ok", Json.bool false);
      ("message", Json.string message);
      ("pos", Json.int pos);
      ("line", Json.int loc.line);
      ("column", Json.int loc.column);
      ("raisedAt", Json.int raised_at);
    ]

let describe_program (parser : State.t) program ~detail =
  let comments = Dynarray.to_list parser.comments in
  let digest = Digest.create parser.offsets in
  Digest.mix_tree digest program;
  List.iter (Digest.mix_comment digest) comments;
  let types = List.map (fun (name, count) -> (name, Json.int count)) (Digest.types digest) in
  let tree () =
    [
      ("tree", Tree.of_node parser.offsets program);
      ("commentList", Json.arr (List.map (Tree.of_comment parser.offsets) comments));
    ]
  in
  Json.obj
    ([
       ("ok", Json.bool true);
       ("nodes", Json.int digest.nodes);
       ("types", Json.obj types);
       ("comments", Json.int (List.length comments));
       ("hash", Json.int digest.hash);
     ]
    @ if detail then tree () else [])

let parse_source { options; detail; _ } source =
  let parser = Parser.create options source in
  match Parser.parse parser with
  | program -> describe_program parser program ~detail
  | exception State.Syntax_error { message; pos; loc; raised_at } ->
      describe_error message pos loc raised_at

let run request = Json.obj [ ("files", Json.arr (List.map (parse_source request) request.sources)) ]
