(* Issues, payloads, checks and schemas. *)

type path_key = Index of float | Name of string

type bound = {
  origin : string;
  limit : float;
  inclusive : bool;
  exact : bool;
  note : string option;
}

type format =
  (* A format with a name in the messages; [url] has no pattern. *)
  | Named of { format : string; label : string; pattern : string option }
  | Regex of string
  | Includes of string
  | Starts_with of string
  | Ends_with of string

type details =
  | Invalid_type of { expected : string; received : string option; format : string option }
  | Invalid_value of Value.t array
  | Too_big of bound
  | Too_small of bound
  | Invalid_format of format
  | Not_multiple_of of float
  | Unrecognized_keys of string array
  | Invalid_key of zod_issue array
  | Invalid_union of zod_issue array array
  | No_matching_discriminator of { discriminator : string; options : Value.t array }
  | Custom

(* An issue as [safeParse] reports it. *)
and zod_issue = { details : details; path : path_key array; message : string }

(* What the user passed to a schema or a check. *)
type params = { error : string option; abort : bool }

(* An issue on its way out of the parsers. [inst] raised it, and [schema] is the schema [inst]
   belongs to if that is a check. [resume] is Zod's [continue]: a missing one aborts too, but only
   [false] stops the length checks. *)
type issue = {
  details : details;
  input : Value.t;
  mutable path : path_key array option;
  message : string option;
  inst : params option;
  mutable schema : params option;
  mutable resume : bool option;
}

type payload = {
  mutable value : Value.t;
  issues : issue array;
  mutable aborted : bool;
  (* The value is a container that is still being parsed further up. *)
  mutable memo : bool;
}

type check = {
  run : payload -> unit;
  (* The length checks run even after an issue, on any value this accepts. *)
  applies : (payload -> bool) option;
  (* The length a container may have at most, for the length checks that say so. *)
  cap : float option;
}

(* What a schema makes of an absent key. *)
type optin = Required | Optional | Defaulted

type schema = {
  params : params;
  checks : check array;
  parts : parts;
  mutable parse : parser;
  mutable run : parser;
  optin : optin Lazy_prop.t;
  (* [optout === "optional"]: the output may lack the key. *)
  optional_out : bool Lazy_prop.t;
  (* Every value the schema accepts, when that is a finite list. *)
  values : Value.t Js.Set.t option Lazy_prop.t;
  (* The finite lists of values of an object's fields, for discriminators. *)
  prop_values : (string, Value.t Js.Set.t) Js.Map.t option Lazy_prop.t;
}

and parser = payload -> context -> payload

and parts =
  | Leaf
  | Never
  | Shape of schema Js.Dict.t * schema option
  | Schemas of schema array
  | Lazy of { getter : unit -> schema; mutable cached : schema option }

(* What one [safeParse] call shares: Zod's [ctx] with the memoizer's state on it. *)
and context = {
  mutable buckets : (schema, bucket) Weak.Map.t option;
  mutable back_edges : Value.t Weak.Set.t option;
}

and bucket = (Value.t, entry) Weak.Map.t

(* [finished] is [None] until the container is. *)
and entry = { output : Value.t; mutable finished : issue array option }
