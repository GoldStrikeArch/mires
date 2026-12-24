(* JavaScript's [Math.min], [Math.max] and [toLowerCase]. *)

external min : float -> float -> float = "min" [@@mel.scope "Math"]
external max : float -> float -> float = "max" [@@mel.scope "Math"]
external lowercase : string -> string = "toLowerCase" [@@mel.send]
