module Hash exposing (placements, scene)

{-| A running hash of the scene, in 32 bits.
-}

import Bitwise
import Element exposing (Element)
import Point exposing (Point)


int : Int -> Int -> Int
int value hash =
    Bitwise.or 0 (hash * 31 + value)


number : Float -> Int -> Int
number value =
    int (floor (value * 256))


{-| Adds UTF-16 units. A character beyond them is a surrogate pair.
-}
character : Char -> Int -> Int
character char hash =
    let
        code =
            Char.toCode char
    in
    if code < 0x00010000 then
        int code hash

    else
        hash
            |> int (0xD800 + (code - 0x00010000) // 0x0400)
            |> int (0xDC00 + modBy 0x0400 code)


text : String -> Int -> Int
text string hash =
    String.foldl character hash string


placement : Element -> Int -> Int
placement element hash =
    hash
        |> text element.id
        |> number element.x
        |> number element.y
        |> number element.width
        |> number element.height
        |> number element.angle
        |> int element.version


placements : List Element -> Int
placements elements =
    List.foldl placement 17 elements


scene : List Element -> Int
scene elements =
    List.foldl whole 17 elements


whole : Element -> Int -> Int
whole element hash =
    let
        state =
            placement element hash
                |> text (Maybe.withDefault "" element.index)
                |> int element.versionNonce
                |> int
                    (if element.isDeleted then
                        1

                     else
                        0
                    )
                |> int element.strokeWidth
                |> int (Element.roundnessCode element.roundness)
                |> text element.backgroundColor
    in
    List.foldl point (List.foldl text state element.groupIds) element.points


point : Point -> Int -> Int
point { x, y } hash =
    hash |> number x |> number y
