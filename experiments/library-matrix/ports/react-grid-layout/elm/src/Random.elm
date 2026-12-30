module Random exposing (Generator, below, float, hash, hashLayout, hashPlace, hashText)

{-| The generator and the hash of program.mjs. A generator is a step from one state to the next.
-}

import Array
import Bitwise
import Model exposing (Layout)
import Numbers exposing (isFinite)


type alias Generator a =
    Int -> ( a, Int )


{-| mulberry32.
-}
float : Generator Float
float state =
    let
        next =
            Bitwise.or 0 (state + 0x6D2B79F5)

        s =
            imul (Bitwise.xor next (Bitwise.shiftRightZfBy 15 next)) (Bitwise.or 1 next)

        t =
            Bitwise.xor s (s + imul (Bitwise.xor s (Bitwise.shiftRightZfBy 7 s)) (Bitwise.or 61 s))
    in
    ( toFloat (Bitwise.shiftRightZfBy 0 (Bitwise.xor t (Bitwise.shiftRightZfBy 14 t))) / 4294967296, next )


{-| A whole number below `limit`.
-}
below : Int -> Generator Int
below limit state =
    float state |> Tuple.mapFirst (\value -> floor (value * toFloat limit))


{-| Math.imul in two 16-bit halves.
-}
imul : Int -> Int -> Int
imul a b =
    Bitwise.or 0
        (Bitwise.and 0xFFFF a
            * Bitwise.and 0xFFFF b
            + Bitwise.shiftLeftBy 16
                (Bitwise.shiftRightZfBy 16 a * Bitwise.and 0xFFFF b + Bitwise.and 0xFFFF a * Bitwise.shiftRightZfBy 16 b)
        )


hash : Int -> Int -> Int
hash value current =
    Bitwise.or 0 (current * 31 + value)


{-| Hashes UTF-16 units: a character past U+FFFF is two of them.
-}
hashText : String -> Int -> Int
hashText text start =
    String.foldl
        (\char current ->
            let
                code =
                    Char.toCode char
            in
            if code > 0xFFFF then
                current
                    |> hash (0xD800 + (code - 0x00010000) // 1024)
                    |> hash (0xDC00 + modBy 1024 (code - 0x00010000))

            else
                hash code current
        )
        start
        text


{-| Grid units are whole numbers or quarters.
-}
hashPlace : Maybe { a | x : Float, y : Float, w : Float, h : Float } -> Int -> Int
hashPlace place current =
    case place of
        Just { x, y, w, h } ->
            List.foldl (\units -> hash (quarters units)) current [ x, y, w, h ]

        Nothing ->
            hash -1 current


quarters : Float -> Int
quarters units =
    if isFinite units then
        truncate (units * 4)

    else
        0


hashLayout : Layout -> Int -> Int
hashLayout layout start =
    Array.foldl
        (\item current ->
            current
                |> hashText item.i
                |> hashPlace (Just item)
                |> hash (flag 2 item.isStatic + flag 1 item.moved)
        )
        start
        layout


flag : Int -> Bool -> Int
flag bit isSet =
    if isSet then
        bit

    else
        0
