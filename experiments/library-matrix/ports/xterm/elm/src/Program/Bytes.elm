module Program.Bytes exposing (Bytes, encode)

import Bitwise


type alias Bytes =
    List Int


{-| The UTF-8 bytes of a text without lone surrogates.
-}
encode : String -> Bytes
encode text =
    String.foldr (\char bytes -> encodeCodePoint (Char.toCode char) ++ bytes) [] text


encodeCodePoint : Int -> Bytes
encodeCodePoint code =
    if code < 0x80 then
        [ code ]

    else if code < 0x0800 then
        [ 0xC0 + Bitwise.shiftRightZfBy 6 code, continuation 0 code ]

    else if code < 0x00010000 then
        [ 0xE0 + Bitwise.shiftRightZfBy 12 code, continuation 6 code, continuation 0 code ]

    else
        [ 0xF0 + Bitwise.shiftRightZfBy 18 code, continuation 12 code, continuation 6 code, continuation 0 code ]


continuation : Int -> Int -> Int
continuation shift code =
    0x80 + Bitwise.and 0x3F (Bitwise.shiftRightZfBy shift code)
