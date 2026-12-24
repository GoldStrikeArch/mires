port module Main exposing (main)

{-| The seeded program of libraries/immutable/reference.mjs. The JS host (js/index.js) sends the
input through the `request` port and returns what comes back through `response`.
-}

import Bitwise
import ImmutableList as List_ exposing (ImmutableList)
import ImmutableMap as Map exposing (Map)
import Json.Decode as D
import Json.Encode as E
import Platform
import Random


port request : (D.Value -> msg) -> Sub msg


port response : E.Value -> Cmd msg


type alias Input =
    { seed : Int
    , salt : Int
    , keyStyle : String
    , stride : Int
    , keys : Int
    , mapOps : Int
    , listOps : Int
    , keep : Int
    , detail : Bool
    }


decoder : D.Decoder Input
decoder =
    let
        field name fieldDecoder =
            D.map2 (|>) (D.field name fieldDecoder)
    in
    D.succeed Input
        |> field "seed" D.int
        |> field "salt" D.int
        |> field "keyStyle" D.string
        |> field "stride" D.int
        |> field "keys" D.int
        |> field "mapOps" D.int
        |> field "listOps" D.int
        |> field "keep" D.int
        |> field "detail" D.bool


{-| The rows in reverse order, and the state of the random generator.
-}
type alias Output =
    { seed : Int, rows : List E.Value }


row : List Int -> E.Value
row numbers =
    E.list E.int numbers


mix : Int -> Int -> Int
mix hash value =
    Bitwise.or 0 (hash * 31 + value)


textHash : String -> Int
textHash text =
    String.foldl (\char hash -> mix hash (Char.toCode char)) 0 text


{-| The random integer below n that the state stands for.
-}
drawInt : Int -> Int -> Int
drawInt seed n =
    floor (Random.draw seed * toFloat n)


isKept : Input -> Int -> Bool
isKept input i =
    input.keep > 0 && modBy input.keep i == 0



-- THE MAP


{-| How a run makes its keys, and how it hashes them for the result.
-}
type alias Keys key =
    { make : Int -> key, hash : key -> Int }


type alias MapState key =
    { seed : Int, map : Map key, found : Int }


runMap : Input -> Keys key -> Map key -> Output -> Output
runMap input keys empty output =
    mapOps input keys 0 { seed = output.seed, map = empty, found = 0 } [] output.rows


mapOps : Input -> Keys key -> Int -> MapState key -> List (Map key) -> List E.Value -> Output
mapOps input keys i state versions rows =
    if i - input.mapOps < 0 then
        let
            next =
                mapOp input keys i state
        in
        mapOps input
            keys
            (i + 1)
            next
            (if isKept input i then
                next.map :: versions

             else
                versions
            )
            (if input.detail then
                row [ Map.size next.map, next.found ] :: rows

             else
                rows
            )

    else
        let
            output =
                sampleMaps input keys (List.reverse (state.map :: versions)) state.seed rows

            order =
                Map.foldl (\key value hash -> mix (mix hash (keys.hash key)) value) 0 state.map
        in
        { seed = output.seed, rows = row [ Map.size state.map, state.found, order ] :: output.rows }


mapOp : Input -> Keys key -> Int -> MapState key -> MapState key
mapOp input keys i state =
    let
        choice =
            Random.advance state.seed

        r =
            Random.draw choice
    in
    if r < 0.99 then
        let
            seed =
                Random.advance choice

            key =
                keys.make (drawInt seed input.keys)
        in
        if r < 0.6 then
            { seed = seed, map = Map.insert key i state.map, found = state.found }

        else if r < 0.8 then
            { seed = seed, map = Map.remove key state.map, found = state.found }

        else if r < 0.95 then
            let
                ( value, indexed ) =
                    Map.get key -1 state.map
            in
            { seed = seed, map = indexed, found = mix state.found value }

        else
            { seed = seed, map = Map.update key 0 (\value -> Bitwise.or 0 (value + 1)) state.map, found = state.found }

    else
        mapSession input keys i 0 choice state.map state.found


{-| The `withMutations` session: 32 changes from j on.
-}
mapSession : Input -> Keys key -> Int -> Int -> Int -> Map key -> Int -> MapState key
mapSession input keys i j previous draft found =
    if j == 32 then
        { seed = previous, map = draft, found = found }

    else
        let
            seed =
                Random.advance previous

            key =
                keys.make (drawInt seed input.keys)
        in
        mapSession input
            keys
            i
            (j + 1)
            seed
            (if Bitwise.and 3 j == 3 then
                Map.remove key draft

             else
                Map.insert key (i + j) draft
            )
            found


sampleMaps : Input -> Keys key -> List (Map key) -> Int -> List E.Value -> Output
sampleMaps input keys versions seed rows =
    case versions of
        version :: rest ->
            let
                sample =
                    countHits input keys version 0 seed 0
            in
            sampleMaps input keys rest sample.seed (row [ Map.size version, sample.result ] :: rows)

        [] ->
            { seed = seed, rows = rows }


type alias Sample =
    { seed : Int, result : Int }


countHits : Input -> Keys key -> Map key -> Int -> Int -> Int -> Sample
countHits input keys version j previous hits =
    if j == 16 then
        { seed = previous, result = hits }

    else
        let
            seed =
                Random.advance previous

            ( present, indexed ) =
                Map.has (keys.make (drawInt seed input.keys)) version
        in
        countHits input
            keys
            indexed
            (j + 1)
            seed
            (if present then
                hits + 1

             else
                hits
            )



-- THE LIST


type alias ListState =
    { seed : Int, list : ImmutableList, found : Int }


runList : Input -> Output -> Output
runList input output =
    listOps input 0 { seed = output.seed, list = List_.empty, found = 0 } [] output.rows


listOps : Input -> Int -> ListState -> List ImmutableList -> List E.Value -> Output
listOps input i state versions rows =
    if i - input.listOps < 0 then
        let
            next =
                listOp input i state
        in
        listOps input
            (i + 1)
            next
            (if isKept input i then
                next.list :: versions

             else
                versions
            )
            (if input.detail then
                row [ List_.size next.list, next.found ] :: rows

             else
                rows
            )

    else
        let
            output =
                sampleLists (List.reverse (state.list :: versions)) state.seed rows

            order =
                List_.foldl (\value hash -> mix hash value) 0 state.list
        in
        { seed = output.seed, rows = row [ List_.size state.list, state.found, order ] :: output.rows }


listOp : Input -> Int -> ListState -> ListState
listOp input i state =
    let
        choice =
            Random.advance state.seed

        r =
            Random.draw choice

        list =
            state.list

        size =
            List_.size list
    in
    if r < 0.5 then
        { seed = choice, list = List_.push (Bitwise.or 0 (i + input.salt)) list, found = state.found }

    else if r < 0.75 then
        if size > 0 then
            let
                seed =
                    Random.advance choice
            in
            { seed = seed
            , list = List_.set (drawInt seed size) (Bitwise.or 0 (i - input.salt)) list
            , found = state.found
            }

        else
            { seed = choice, list = list, found = state.found }

    else if r < 0.9 then
        let
            sample =
                mixValue list choice state.found
        in
        { seed = sample.seed, list = list, found = sample.result }

    else if r < 0.94 then
        { seed = choice, list = List_.pop list, found = state.found }

    else if r < 0.97 then
        { seed = choice, list = List_.unshift (Bitwise.or 0 (-i - input.salt)) list, found = state.found }

    else if r < 0.99 then
        { seed = choice, list = List_.shift list, found = state.found }

    else if r < 0.995 then
        let
            first =
                Random.advance choice

            second =
                Random.advance first
        in
        { seed = second
        , list = List_.slice (drawInt first 3) (size - drawInt second 3) list
        , found = state.found
        }

    else
        { seed = choice, list = listSession i 0 list, found = state.found }


{-| The `withMutations` session: 32 pushes from j on.
-}
listSession : Int -> Int -> ImmutableList -> ImmutableList
listSession i j draft =
    if j == 32 then
        draft

    else
        listSession i (j + 1) (List_.push (i + j) draft)


{-| Mixes a random value of the list, or -1 if it has none.
-}
mixValue : ImmutableList -> Int -> Int -> Sample
mixValue list previous hash =
    let
        size =
            List_.size list
    in
    if size > 0 then
        let
            seed =
                Random.advance previous
        in
        { seed = seed, result = mix hash (List_.get (drawInt seed size) -1 list) }

    else
        { seed = previous, result = mix hash -1 }


sampleLists : List ImmutableList -> Int -> List E.Value -> Output
sampleLists versions seed rows =
    case versions of
        version :: rest ->
            let
                sample =
                    sampleValues version 0 { seed = seed, result = 0 }
            in
            sampleLists rest sample.seed (row [ List_.size version, sample.result ] :: rows)

        [] ->
            { seed = seed, rows = rows }


sampleValues : ImmutableList -> Int -> Sample -> Sample
sampleValues version j sample =
    if j == 16 then
        sample

    else
        sampleValues version (j + 1) (mixValue version sample.seed sample.result)



-- THE PROGRAM


{-| Every key has the same length and the same hash: "Aa" and "BB" hash alike.
-}
collidingKey : Int -> Int -> String
collidingKey salt n =
    collidingBits n 0 ("s" ++ String.fromInt salt ++ "-")


collidingBits : Int -> Int -> String -> String
collidingBits n bit text =
    if bit == 8 then
        text

    else
        collidingBits n
            (bit + 1)
            (if Bitwise.and 1 (Bitwise.shiftRightBy bit n) == 1 then
                text ++ "BB"

             else
                text ++ "Aa"
            )


run : Input -> E.Value
run input =
    let
        start =
            { seed = input.seed, rows = [] }

        output =
            case input.keyStyle of
                "int" ->
                    runMap input
                        { make = \n -> Bitwise.or 0 (Random.imul n input.stride + input.salt), hash = identity }
                        (Map.empty Map.hashInt)
                        start

                "collide" ->
                    runMap input
                        { make = collidingKey input.salt, hash = textHash }
                        (Map.empty Map.hashText)
                        start

                _ ->
                    runMap input
                        { make = \n -> "k" ++ String.fromInt (n + input.salt), hash = textHash }
                        (Map.empty Map.hashText)
                        start
    in
    E.list identity (List.reverse (runList input output).rows)


handle : D.Value -> E.Value
handle value =
    case D.decodeValue decoder value of
        Ok input ->
            E.object [ ( "ok", run input ) ]

        Err error ->
            E.object [ ( "error", E.string (D.errorToString error) ) ]


main : Program () () D.Value
main =
    Platform.worker
        { init = \_ -> ( (), Cmd.none )
        , update = \value model -> ( model, response (handle value) )
        , subscriptions = \_ -> request identity
        }
