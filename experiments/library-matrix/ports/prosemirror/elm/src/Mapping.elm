module Mapping exposing (Mapping, appendMap, empty, invert, map, mapResult, setMirror, sliceFrom)

{-| Pipelines of step maps. A mirror records that one map undoes another: a position deleted by the first is
then recovered at the second.
-}

import Array exposing (Array)
import Arrays
import StepMap exposing (Assoc, Deletion, MapResult, StepMap)


{-| The maps before `from` are not part of the pipeline.
-}
type alias Mapping =
    { maps : Array StepMap, mirrors : Array ( Int, Int ), from : Int }


empty : Mapping
empty =
    { maps = Array.empty, mirrors = Array.empty, from = 0 }


sliceFrom : Int -> Mapping -> Mapping
sliceFrom from mapping =
    { mapping | from = from }


appendMap : StepMap -> Mapping -> Mapping
appendMap stepMap mapping =
    { mapping | maps = Array.push stepMap mapping.maps }


{-| Records that the maps at two indices undo each other.
-}
setMirror : Int -> Int -> Mapping -> Mapping
setMirror a b mapping =
    { mapping | mirrors = Array.push ( a, b ) mapping.mirrors }


{-| The later map that undoes the map at an index.
-}
mirrorAhead : Int -> Mapping -> Maybe Int
mirrorAhead index mapping =
    let
        isAhead mirror =
            mirror > index && mirror < Array.length mapping.maps

        other ( a, b ) =
            if a == index then
                b

            else
                a
    in
    case Maybe.map other (Arrays.find (\( a, b ) -> a == index || b == index) mapping.mirrors) of
        Just mirror ->
            if isAhead mirror then
                Just mirror

            else
                Nothing

        Nothing ->
            Nothing


invert : Mapping -> Mapping
invert mapping =
    let
        total =
            Array.length mapping.maps - mapping.from

        add index inverse =
            let
                appended =
                    appendInverted index inverse
            in
            case mirrorAhead index mapping of
                Just mirror ->
                    setMirror (Array.length appended.maps - 1) (total - (mirror - mapping.from) - 1) appended

                Nothing ->
                    appended

        appendInverted index inverse =
            case Array.get index mapping.maps of
                Just stepMap ->
                    appendMap (StepMap.invert stepMap) inverse

                Nothing ->
                    inverse
    in
    List.foldr add empty (List.range mapping.from (Array.length mapping.maps - 1))


map : Assoc -> Int -> Mapping -> Int
map assoc pos mapping =
    if Array.isEmpty mapping.mirrors then
        mapFrom assoc mapping.from pos mapping.maps

    else
        (mapResult assoc pos mapping).pos


mapFrom : Assoc -> Int -> Int -> Array StepMap -> Int
mapFrom assoc index pos maps =
    case Array.get index maps of
        Just stepMap ->
            mapFrom assoc (index + 1) (StepMap.map assoc pos stepMap) maps

        Nothing ->
            pos


mapResult : Assoc -> Int -> Mapping -> MapResult
mapResult assoc pos mapping =
    mapResultFrom assoc mapping mapping.from pos { before = False, after = False, across = False, side = False }


mapResultFrom : Assoc -> Mapping -> Int -> Int -> Deletion -> MapResult
mapResultFrom assoc mapping index pos deletion =
    case Array.get index mapping.maps of
        Nothing ->
            { pos = pos, deletion = deletion, recovery = Nothing }

        Just stepMap ->
            let
                result =
                    StepMap.mapResult assoc pos stepMap

                recovered =
                    Maybe.andThen (recover mapping index) result.recovery
            in
            case recovered of
                Just ( mirror, at ) ->
                    mapResultFrom assoc mapping (mirror + 1) at deletion

                Nothing ->
                    mapResultFrom assoc mapping (index + 1) result.pos (merge deletion result.deletion)


merge : Deletion -> Deletion -> Deletion
merge a b =
    { before = a.before || b.before
    , after = a.after || b.after
    , across = a.across || b.across
    , side = a.side || b.side
    }


{-| The map that undoes the one at an index, and the position that it recovers.
-}
recover : Mapping -> Int -> StepMap.Recovery -> Maybe ( Int, Int )
recover mapping index recovery =
    mirrorAhead index mapping
        |> Maybe.andThen
            (\mirror ->
                Array.get mirror mapping.maps
                    |> Maybe.map (\stepMap -> ( mirror, StepMap.recover recovery stepMap ))
            )
