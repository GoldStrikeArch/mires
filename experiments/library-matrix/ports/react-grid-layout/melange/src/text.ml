(* Text in UTF-16, as JavaScript hashes it: a Melange string is one already. *)
type t = string

let of_string (text : string) : t = text

let titles =
  [| "Revenue"; {js|Größe|js}; {js|売上|js}; {js|Traffic 📈|js}; {js|Обзор|js}; "Errors & <alerts>"; "Latency"; {js|Café|js} |]
