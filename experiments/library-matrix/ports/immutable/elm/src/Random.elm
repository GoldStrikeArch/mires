module Random exposing (advance, draw, imul)

{-| mulberry32, a seeded generator of [0, 1): `draw (advance state)` is the number after `state`.
-}

import Bitwise exposing (and, or, shiftLeftBy, shiftRightZfBy)


advance : Int -> Int
advance state =
    or 0 (state + 0x6D2B79F5)


draw : Int -> Float
draw s =
    let
        t =
            imul (Bitwise.xor s (shiftRightZfBy 15 s)) (or 1 s)

        u =
            Bitwise.xor (t + imul (Bitwise.xor t (shiftRightZfBy 7 t)) (or 61 t)) t
    in
    toFloat (shiftRightZfBy 0 (Bitwise.xor u (shiftRightZfBy 14 u))) / 4294967296


{-| Math.imul, by half-words: a full product would round above 2^53.
-}
imul : Int -> Int -> Int
imul a b =
    or 0
        (and 0xFFFF a
            * and 0xFFFF b
            + shiftLeftBy 16 (shiftRightZfBy 16 a * and 0xFFFF b + and 0xFFFF a * shiftRightZfBy 16 b)
        )
