module Digest exposing (Digest, digest)

{-| The digest: node counts by type and a hash over everything the walk reports.
-}

import Array exposing (Array)
import Ast exposing (Field(..), Literal(..), Node, RegExp)
import Bitwise
import State exposing (Comment, Config)
import Text


type alias Digest =
    { hash : Int, nodes : Int, counts : Array Int }


digest : Config -> (RegExp -> Bool) -> Node -> List Comment -> Digest
digest config isValid tree comments =
    let
        walked =
            addNode isValid
                tree
                { hash = -2128831035, nodes = 0, counts = Array.repeat (Array.length Ast.typeNames) 0 }
    in
    { walked | hash = List.foldl (mixComment config) walked.hash comments }


{-| One step of FNV-1a. The product by 0x01000193 is taken apart, because it could exceed 2^53.
-}
mix : Int -> Int -> Int
mix value hash =
    let
        mixed =
            Bitwise.xor hash value
    in
    Bitwise.or 0 (Bitwise.shiftLeftBy 24 mixed + mixed * 0x0193)


addNode : (RegExp -> Bool) -> Node -> Digest -> Digest
addNode isValid node { hash, nodes, counts } =
    let
        ordinal =
            Ast.ordinal node.data

        count =
            Maybe.withDefault 0 (Array.get ordinal counts)
    in
    List.foldl (\( _, field ) -> addField isValid field)
        { hash = hash |> mix (ordinal + 1) |> mixSpan node
        , nodes = nodes + 1
        , counts = Array.set ordinal (count + 1) counts
        }
        (Ast.fields node.data)


addField : (RegExp -> Bool) -> Field -> Digest -> Digest
addField isValid field result =
    case field of
        Child node ->
            addNode isValid node result

        OptionalChild node ->
            addOptionalNode isValid node result

        Children nodes ->
            List.foldl (addNode isValid) (mixInto result (mix (List.length nodes))) nodes

        OptionalChildren nodes ->
            List.foldl (addOptionalNode isValid) (mixInto result (mix (List.length nodes))) nodes

        Text text ->
            mixInto result (mixText text)

        OptionalText text ->
            mixInto result (Maybe.map mixText text |> Maybe.withDefault (mix 0))

        Flag value ->
            mixInto result (mixFlag value)

        Value literal ->
            mixInto result (mixLiteral isValid literal)


addOptionalNode : (RegExp -> Bool) -> Maybe Node -> Digest -> Digest
addOptionalNode isValid optional result =
    case optional of
        Just node ->
            addNode isValid node result

        Nothing ->
            mixInto result (mix 0)


mixInto : Digest -> (Int -> Int) -> Digest
mixInto { hash, nodes, counts } change =
    { hash = change hash, nodes = nodes, counts = counts }



-- VALUES


mixSpan : { a | start : Int, end : Int, loc : Maybe Ast.Location, range : Maybe ( Int, Int ) } -> Int -> Int
mixSpan { start, end, loc, range } hash =
    let
        mixLocation afterSpan =
            case loc of
                Just location ->
                    afterSpan
                        |> mix location.start.line
                        |> mix location.start.column
                        |> mix location.end.line
                        |> mix location.end.column

                Nothing ->
                    afterSpan

        mixRange afterLocation =
            case range of
                Just ( first, last ) ->
                    afterLocation |> mix first |> mix last

                Nothing ->
                    afterLocation
    in
    hash |> mix start |> mix end |> mixLocation |> mixRange


mixText : String -> Int -> Int
mixText text hash =
    mix (String.length text + 1) (String.foldl mixChar hash text)


mixChar : Char -> Int -> Int
mixChar char hash =
    List.foldl mix hash (Text.units char)


mixFlag : Bool -> Int -> Int
mixFlag value =
    mix
        (if value then
            1

         else
            0
        )


mixLiteral : (RegExp -> Bool) -> Literal -> Int -> Int
mixLiteral isValid literal hash =
    case literal of
        NullLiteral ->
            mix 0 hash

        BooleanLiteral value ->
            hash |> mix 1 |> mixFlag value

        NumberLiteral value ->
            hash |> mix 2 |> mixNumber value

        StringLiteral value ->
            hash |> mix 3 |> mixText value

        BigIntLiteral digits ->
            hash |> mix 4 |> mixText digits

        RegExpLiteral regExp ->
            hash |> mix 5 |> mixText regExp.pattern |> mixText regExp.flags |> mixFlag (isValid regExp)


mixComment : Config -> Comment -> Int -> Int
mixComment config comment hash =
    hash |> mixFlag comment.block |> mixSpan (State.commentSpan config comment) |> mixText comment.text



-- NUMBERS


two32 : Int
two32 =
    0x0000000100000000


{-| Mixes a power-of-two scale, then 32-bit pieces: exact for every number a literal can be.
-}
mixNumber : Float -> Int -> Int
mixNumber value hash =
    if isInfinite value then
        mix -1 hash

    else
        let
            ( scaled, scale ) =
                normalize value 0

            whole =
                floor scaled

            rest =
                scaled - toFloat whole

            mixWhole =
                hash |> mix scale |> mix (whole // two32) |> mix (modBy two32 whole)
        in
        if rest == 0 then
            mixWhole

        else
            mixFraction (rest * toFloat two32) mixWhole


mixFraction : Float -> Int -> Int
mixFraction high hash =
    let
        whole =
            floor high
    in
    hash |> mix whole |> mix (floor ((high - toFloat whole) * toFloat two32))


normalize : Float -> Int -> ( Float, Int )
normalize value scale =
    if value >= 0x0020000000000000 then
        normalize (value / toFloat two32) (scale + 1)

    else if value /= 0 && value < 1 then
        normalize (value * toFloat two32) (scale - 1)

    else
        ( value, scale )
