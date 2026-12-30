module Author exposing (Author, Direction(..), Entry, commit, latest, open, replay)

{-| One user's copy of the document, with a log of all steps and a history of what can be undone and redone.
-}

import Array exposing (Array)
import Arrays
import Error exposing (Error)
import Hash
import Mapping
import Model exposing (Node)
import Node exposing (Walk(..))
import NodeType
import Step exposing (Step)
import StepMap exposing (Assoc(..))
import Transform exposing (Transform)


{-| A step with the step that undoes it.
-}
type alias Entry =
    { step : Step, inverted : Step }


type alias Author =
    { doc : Node
    , cursor : Int
    , anchors : Array Int
    , log : Array Entry
    , done : Array Entry
    , undone : Array Entry
    }


open : Node -> Author
open doc =
    { doc = doc, cursor = 0, anchors = Array.repeat 4 0, log = Array.empty, done = Array.empty, undone = Array.empty }


type Direction
    = Backward
    | Forward


{-| Up to the given number of entries from the top of a history, the latest first.
-}
latest : Int -> Array Entry -> Array Entry
latest count history =
    Arrays.reverse (Array.slice (max 0 (Array.length history - count)) (Array.length history) history)


{-| Applies entries in their order.
-}
replay : Direction -> Array Entry -> Transform -> Result Error Transform
replay direction entries tr =
    let
        stepOf entry =
            case direction of
                Backward ->
                    entry.inverted

                Forward ->
                    entry.step
    in
    Arrays.foldResult (\entry -> Transform.step (stepOf entry)) tr entries


{-| Checks the content of all nodes in a range. Upstream checks the nodes along the edges of a replacement
only: when it closes an open node of a slice, the result can have invalid content, and undoing that step would
fail later.
-}
validate : Transform -> { from : Int, to : Int } -> Result Error ()
validate tr { from, to } =
    let
        visit { node } result =
            case result of
                Ok () ->
                    Enter (NodeType.checkContent tr.schema (Model.content node) node.type_)

                Err _ ->
                    Skip result
    in
    Node.foldBetween visit (Ok ()) from to tr.doc


invertAll : Transform -> Result Error (Array Entry)
invertAll tr =
    let
        entryAt ( index, step ) =
            Array.get index tr.docs
                |> Maybe.withDefault tr.doc
                |> (\doc -> Step.invert doc step)
                |> Result.map (\inverted -> { step = step, inverted = inverted })
    in
    Arrays.traverse entryAt (Array.indexedMap Tuple.pair tr.steps)


{-| Makes the changes of a transform, which began at `from`, those of the author. Returns the new entries, and
a hash that all of it was added to.
-}
commit : Int -> Transform -> Int -> Author -> Result Error ( Author, Array Entry, Int )
commit from tr hash author =
    let
        range =
            Transform.changedRange tr

        cursor =
            Maybe.withDefault from (Maybe.map .to range)

        ( anchors, anchorHash ) =
            mapAnchors from tr author.anchors

        finish entries =
            ( { author | doc = tr.doc, cursor = cursor, anchors = anchors, log = Array.append author.log entries }
            , entries
            , Array.foldl (\{ step, inverted } -> Hash.step step >> Hash.step inverted) hash entries
                |> hashMaps tr
                |> anchorHash
                |> Hash.ints
                    [ Mapping.map Before cursor (Mapping.invert tr.mapping)
                    , (Model.content tr.doc).size
                    ]
            )
    in
    Maybe.withDefault (Ok ()) (Maybe.map (validate tr) range)
        |> Result.andThen (\_ -> invertAll tr)
        |> Result.map finish


hashMaps : Transform -> Int -> Int
hashMaps tr hash =
    let
        composed =
            Array.foldl (\stepMap before -> StepMap.compose before stepMap) StepMap.empty tr.mapping.maps
    in
    StepMap.foldChanged
        (\{ oldStart, oldEnd, newStart, newEnd } -> Hash.ints [ oldStart, oldEnd, newStart, newEnd ])
        hash
        composed


{-| Maps the anchors, which stay before and after inserted content in turn. One whose surroundings were deleted
moves to `from`.
-}
mapAnchors : Int -> Transform -> Array Int -> ( Array Int, Int -> Int )
mapAnchors from tr anchors =
    let
        mapAnchor index anchor =
            Mapping.mapResult
                (if modBy 2 index == 1 then
                    After

                 else
                    Before
                )
                anchor
                tr.mapping

        results =
            Array.indexedMap mapAnchor anchors

        moved { pos, deletion } =
            if deletion.side then
                from

            else
                pos
    in
    ( Array.map moved results
    , \hash -> Array.foldl (\{ pos, deletion } -> Hash.ints [ pos, deletionFlags deletion ]) hash results
    )


deletionFlags : StepMap.Deletion -> Int
deletionFlags { before, after, across, side } =
    let
        flag value isSet =
            if isSet then
                value

            else
                0
    in
    flag 1 side + flag 2 (before || across) + flag 4 (after || across) + flag 8 across
