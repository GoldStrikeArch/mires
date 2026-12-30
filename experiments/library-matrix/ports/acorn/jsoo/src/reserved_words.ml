(* The words that cannot be names, by edition. *)

let es5_keywords =
  Word_set.of_text
    "break case catch continue debugger default do else finally for function if return switch throw try \
     var while with null true false instanceof typeof void delete new in this"

let es5_module_keywords = Word_set.union es5_keywords (Word_set.of_text "export import")

let es6_keywords =
  Word_set.union es5_keywords (Word_set.of_text "const class extends export import super")

let keywords ~ecma_version ~in_module =
  if ecma_version >= 6 then es6_keywords else if in_module then es5_module_keywords else es5_keywords

(* Words that cannot name a variable although they are no keywords of the edition. *)
type t = {
  sloppy : Word_set.t;
  strict : Word_set.t;
  strict_bind : Word_set.t;  (** The words that strict mode forbids to bind or assign to. *)
}

let create ~ecma_version ~in_module =
  let words =
    (* acorn allows reserved words in ES3 unless it is told otherwise. *)
    if ecma_version < 5 then Word_set.empty
    else if ecma_version = 5 then Word_set.of_text "class enum extends super const export import"
    else Word_set.singleton "enum"
  in
  let sloppy = if in_module && ecma_version >= 5 then Word_set.add "await" words else words in
  let strict =
    Word_set.union sloppy
      (Word_set.of_text "implements interface let package private protected public static yield")
  in
  { sloppy; strict; strict_bind = Word_set.union strict (Word_set.of_text "eval arguments") }

let mem t ~strict word = Word_set.mem word (if strict then t.strict else t.sloppy)
