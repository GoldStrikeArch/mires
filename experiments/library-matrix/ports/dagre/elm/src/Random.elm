module Random exposing (int)

{-| The driver's mulberry32. The original is a closure over a mutable state; here the state is
threaded, so a draw is a step from one state to the next and a function from that state to its number.
-}

import Bitwise


{-| Math.imul: Elm multiplies doubles, so the 32-bit product is split.
-}
imul : Int -> Int -> Int
imul a b =
    let
        high =
            Bitwise.and 0xFFFF (Bitwise.shiftRightZfBy 16 a * b)
    in
    Bitwise.or 0 (Bitwise.and 0xFFFF a * b + Bitwise.shiftLeftBy 16 high)


mulberry32 : Int -> Int
mulberry32 state =
    Bitwise.or 0 (state + 0x6D2B79F5)


mulberryValue : Int -> Float
mulberryValue s =
    let
        t =
            imul (Bitwise.xor s (Bitwise.shiftRightZfBy 15 s)) (Bitwise.or 1 s)

        u =
            Bitwise.xor (t + imul (Bitwise.xor t (Bitwise.shiftRightZfBy 7 t)) (Bitwise.or 61 t)) t
    in
    toFloat (Bitwise.shiftRightZfBy 0 (Bitwise.xor u (Bitwise.shiftRightZfBy 14 u))) / 4294967296


{-| A number below `n` and the next state.
-}
int : Int -> Int -> ( Int, Int )
int n state =
    let
        next =
            mulberry32 state
    in
    ( floor (mulberryValue next * toFloat n), next )
