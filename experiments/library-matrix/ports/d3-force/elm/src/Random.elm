module Random exposing (fraction, jiggle, lcg, lcgStart, mulberry32, mulberryValue)

{-| The random sources: lcg.js and jiggle.js of d3-force, and the driver's mulberry32. d3's sources
are closures over a mutable state; here the state is threaded, so each source is a step from one
state to the next and a function from a state to the number it stands for.
-}

import Bitwise


lcgStart : Int
lcgStart =
    1


{-| The next state of lcg.js. The product stays below 2^53, so it is exact.
-}
lcg : Int -> Int
lcg s =
    remainderBy 4294967296 (1664525 * s + 1013904223)


fraction : Int -> Float
fraction s =
    toFloat s / 4294967296


{-| jiggle.js, for the state that the call of `random()` leaves.
-}
jiggle : Int -> Float
jiggle s =
    (fraction s - 0.5) * 1.0e-6


{-| Math.imul: Elm multiplies doubles, so the 32-bit product is split.
-}
imul : Int -> Int -> Int
imul a b =
    let
        high =
            Bitwise.and 0xFFFF (Bitwise.shiftRightZfBy 16 a * b)
    in
    Bitwise.or 0 (Bitwise.and 0xFFFF a * b + Bitwise.shiftLeftBy 16 high)


{-| The next state of mulberry32.
-}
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
    fraction (Bitwise.shiftRightZfBy 0 (Bitwise.xor u (Bitwise.shiftRightZfBy 14 u)))
