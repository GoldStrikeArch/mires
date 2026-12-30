(* The bytes generated so far, as a pty would hold them. *)

open Host

type t = { mutable bytes : U8.t; mutable length : int }

let create () = { bytes = U8.create 65536; length = 0 }

let reserve out count =
  if out.length + count > U8.length out.bytes then begin
    let grown = U8.create (2 * U8.length out.bytes) in
    U8.blit out.bytes grown 0;
    out.bytes <- grown
  end

let add_byte out value =
  reserve out 1;
  U8.set out.bytes out.length value;
  out.length <- out.length + 1

let add_string out text =
  reserve out (String.length text);
  for i = 0 to String.length text - 1 do
    U8.set out.bytes (out.length + i) (Char.code text.[i])
  done;
  out.length <- out.length + String.length text

let rec add_int out value =
  if value >= 10 then add_int out (value / 10);
  add_byte out (Char.code '0' + (value mod 10))

(** CSI with one or two numbers and whatever follows them. *)
let add_csi out value final =
  add_string out "\x1b[";
  add_int out value;
  add_string out final

let add_csi2 out first second final =
  add_string out "\x1b[";
  add_int out first;
  add_string out ";";
  add_int out second;
  add_string out final

let view out first last = U8.view out.bytes first last

let drop out count =
  U8.blit (view out count out.length) out.bytes 0;
  out.length <- out.length - count
