module Transform exposing
    ( Transform
    , addNodeMark
    , changedRange
    , delete
    , docChanged
    , fromDoc
    , insert
    , mapAfter
    , mapBefore
    , maybeStep
    , removeNodeMark
    , removeNodeMarkType
    , replace
    , replaceWith
    , setDocAttribute
    , setNodeAttribute
    , step
    , stepCount
    )

{-| A document with the steps that made it from an earlier one.
-}

import Array exposing (Array)
import Arrays
import Error exposing (Error(..))
import Fitter
import Fragment
import Mapping exposing (Mapping)
import Mark
import Model exposing (Mark, MarkType, Node, Schema, Slice)
import Node
import Slice
import Step exposing (MarkChange(..), Outcome(..), Step(..))
import StepMap exposing (Assoc(..))
import Value exposing (Value)


type alias Transform =
    { schema : Schema
    , doc : Node
    , steps : Array Step
    , docs : Array Node -- The documents before the steps.
    , mapping : Mapping
    }


fromDoc : Schema -> Node -> Transform
fromDoc schema doc =
    { schema = schema, doc = doc, steps = Array.empty, docs = Array.empty, mapping = Mapping.empty }


docChanged : Transform -> Bool
docChanged tr =
    not (Array.isEmpty tr.steps)


stepCount : Transform -> Int
stepCount tr =
    Array.length tr.mapping.maps


{-| Maps a position in the document before the step with the given number to the current one. It stays after
inserted content.
-}
mapAfter : Int -> Int -> Transform -> Int
mapAfter fromStep pos tr =
    Mapping.map After pos (Mapping.sliceFrom fromStep tr.mapping)


{-| `mapAfter` for a position that stays before inserted content.
-}
mapBefore : Int -> Int -> Transform -> Int
mapBefore fromStep pos tr =
    Mapping.map Before pos (Mapping.sliceFrom fromStep tr.mapping)


{-| Applies a step that must not fail.
-}
step : Step -> Transform -> Result Error Transform
step next tr =
    case Step.apply tr.schema tr.doc next of
        Ok (Applied doc) ->
            Ok (addStep next doc tr)

        Ok (Failed message) ->
            Err (TransformError message)

        Err error ->
            Err error


{-| Applies a step, unless it fails.
-}
maybeStep : Step -> Transform -> Result Error (Maybe Transform)
maybeStep next tr =
    Step.apply tr.schema tr.doc next
        |> Result.map
            (\outcome ->
                case outcome of
                    Applied doc ->
                        Just (addStep next doc tr)

                    Failed _ ->
                        Nothing
            )


addStep : Step -> Node -> Transform -> Transform
addStep next doc tr =
    { tr
        | doc = doc
        , steps = Array.push next tr.steps
        , docs = Array.push tr.doc tr.docs
        , mapping = Mapping.appendMap (Step.stepMap next) tr.mapping
    }


{-| The smallest range of the current document that covers all changes.
-}
changedRange : Transform -> Maybe { from : Int, to : Int }
changedRange tr =
    let
        addMap stepMap range =
            StepMap.foldChanged addChanged
                (Maybe.map
                    (\{ from, to } -> { from = StepMap.map After from stepMap, to = StepMap.map Before to stepMap })
                    range
                )
                stepMap

        addChanged changed range =
            case range of
                Just { from, to } ->
                    Just { from = min from changed.newStart, to = max to changed.newEnd }

                Nothing ->
                    Just { from = changed.newStart, to = changed.newEnd }
    in
    Array.foldl addMap Nothing tr.mapping.maps


{-| Replaces a range by the parts of a slice that fit there.
-}
replace : Int -> Int -> Slice -> Transform -> Result Error Transform
replace from to slice tr =
    Fitter.replaceStep tr.schema tr.doc from to slice
        |> Result.andThen (Maybe.map (\fitted -> step fitted tr) >> Maybe.withDefault (Ok tr))


replaceWith : Int -> Int -> Node -> Transform -> Result Error Transform
replaceWith from to node =
    replace from to (Slice.closed (Fragment.singleton node))


delete : Int -> Int -> Transform -> Result Error Transform
delete from to =
    replace from to Slice.empty


insert : Int -> Node -> Transform -> Result Error Transform
insert pos =
    replaceWith pos pos


setNodeAttribute : Int -> String -> Value -> Transform -> Result Error Transform
setNodeAttribute pos attr value =
    step (SetAttr { pos = pos, attr = attr, value = value })


setDocAttribute : String -> Value -> Transform -> Result Error Transform
setDocAttribute attr value =
    step (SetDocAttr { attr = attr, value = value })


addNodeMark : Int -> Mark -> Transform -> Result Error Transform
addNodeMark pos mark =
    step (ChangeNodeMark { change = AddMark, pos = pos, mark = mark })


removeNodeMark : Int -> Mark -> Transform -> Result Error Transform
removeNodeMark pos mark tr =
    marksAt pos tr
        |> Result.andThen
            (\marks ->
                if Arrays.member mark marks then
                    stepRemoveNodeMark pos mark tr

                else
                    Ok tr
            )


{-| Removes all marks of a type from a node, the last first.
-}
removeNodeMarkType : Int -> MarkType -> Transform -> Result Error Transform
removeNodeMarkType pos type_ tr =
    marksAt pos tr
        |> Result.map (Array.filter (\mark -> mark.type_.rank == type_.rank))
        |> Result.andThen (Array.foldr (\mark -> Result.andThen (stepRemoveNodeMark pos mark)) (Ok tr))


stepRemoveNodeMark : Int -> Mark -> Transform -> Result Error Transform
stepRemoveNodeMark pos mark =
    step (ChangeNodeMark { change = RemoveMark, pos = pos, mark = mark })


marksAt : Int -> Transform -> Result Error (Array Mark)
marksAt pos tr =
    Node.nodeAt pos tr.doc
        |> Result.andThen
            (Maybe.map .marks >> Result.fromMaybe (RangeError ("No node at position " ++ String.fromInt pos)))
