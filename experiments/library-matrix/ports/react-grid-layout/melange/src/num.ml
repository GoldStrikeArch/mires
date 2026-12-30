(* JavaScript's rounding, extrema and number formatting. *)
external round : float -> float = "round" [@@mel.scope "Math"]
external max : float -> float -> float = "max" [@@mel.scope "Math"]
external min : float -> float -> float = "min" [@@mel.scope "Math"]
external log2 : float -> float = "log2" [@@mel.scope "Math"]
external hypot : float -> float -> float = "hypot" [@@mel.scope "Math"]

let text value = Js.Float.toString value
