module Program.Random exposing (Seed, below, seed)

{-| The mulberry32 generator.
-}

import Bitwise


type Seed
    = Seed Int


seed : Int -> Seed
seed =
    Seed


{-| A whole number below the limit.
-}
below : Int -> Seed -> ( Int, Seed )
below limit (Seed previous) =
    let
        state =
            Bitwise.or 0 (previous + 0x6D2B79F5)
    in
    ( floor (output state * toFloat limit), Seed state )


output : Int -> Float
output state =
    let
        s =
            imul (Bitwise.xor state (Bitwise.shiftRightZfBy 15 state)) (Bitwise.or 1 state)

        t =
            Bitwise.xor s (s + imul (Bitwise.xor s (Bitwise.shiftRightZfBy 7 s)) (Bitwise.or 61 s))
    in
    toFloat (Bitwise.shiftRightZfBy 0 (Bitwise.xor t (Bitwise.shiftRightZfBy 14 t))) / 4294967296


{-| The low 32 bits of a product, in two halves because larger numbers lose precision.
-}
imul : Int -> Int -> Int
imul a b =
    let
        low =
            Bitwise.and 0xFFFF

        high =
            Bitwise.shiftRightZfBy 16
    in
    Bitwise.or 0 (low a * low b + Bitwise.shiftLeftBy 16 (high a * low b + low a * high b))
