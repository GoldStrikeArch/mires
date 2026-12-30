module Random exposing (Seed, below, hash, seed)

{-| mulberry32, and the hash of the driver.
-}

import Bitwise


type Seed
    = Seed Int


seed : Int -> Seed
seed =
    Seed


{-| A whole number below `limit`.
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


{-| Math.imul in two 16-bit halves.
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


{-| Over the UTF-16 code units, of which a `Char` can be two.
-}
hash : String -> Int -> Int
hash text start =
    let
        unit code sum =
            Bitwise.or 0 (sum * 31 + code)

        add char sum =
            let
                code =
                    Char.toCode char
            in
            if code > 0xFFFF then
                sum
                    |> unit (0xD800 + (code - 0x00010000) // 0x0400)
                    |> unit (0xDC00 + modBy 0x0400 (code - 0x00010000))

            else
                unit code sum
    in
    String.foldl add start text
