module Random exposing (advance, hashString, int, output)

{-| mulberry32 as a state step and an output function of the state, and the driver's hash.
-}

import Bitwise


advance : Int -> Int
advance state =
    Bitwise.or 0 (state + 0x6D2B79F5)


output : Int -> Float
output state =
    let
        s =
            imul (Bitwise.xor state (Bitwise.shiftRightZfBy 15 state)) (Bitwise.or 1 state)

        t =
            Bitwise.xor s (s + imul (Bitwise.xor s (Bitwise.shiftRightZfBy 7 s)) (Bitwise.or 61 s))
    in
    toFloat (Bitwise.shiftRightZfBy 0 (Bitwise.xor t (Bitwise.shiftRightZfBy 14 t))) / 4294967296


{-| A whole number below `limit`, of a state that has just been advanced.
-}
int : Float -> Int -> Int
int limit state =
    floor (output state * limit)


{-| Math.imul in two 16-bit halves.
-}
imul : Int -> Int -> Int
imul a b =
    Bitwise.or 0
        (Bitwise.and 0xFFFF a
            * Bitwise.and 0xFFFF b
            + Bitwise.shiftLeftBy 16 (Bitwise.shiftRightZfBy 16 a * Bitwise.and 0xFFFF b + Bitwise.and 0xFFFF a * Bitwise.shiftRightZfBy 16 b)
        )


hashString : String -> Int -> Int
hashString text hash =
    String.foldl (\char h -> Bitwise.or 0 (h * 31 + Char.toCode char)) hash text
