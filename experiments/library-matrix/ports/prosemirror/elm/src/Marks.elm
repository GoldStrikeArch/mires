module Marks exposing (addMark, clearIncompatible, removeAllMarks, removeMark, removeMarkType)

{-| Marks on ranges, and the removal of what a node cannot hold.
-}

import Array exposing (Array)
import Arrays
import ContentMatch
import Error exposing (Error)
import Fragment
import Model exposing (ContentMatch, Mark, MarkType, Node, NodeType)
import Node exposing (Walk(..))
import NodeType
import Schema
import Slice
import Step exposing (MarkChange(..), MarkStep, Step(..))
import Text
import Transform exposing (Transform)


{-| Adds a mark to the inline content of a range.
-}
addMark : Int -> Int -> Mark -> Transform -> Result Error Transform
addMark from to mark tr =
    let
        visit { node, pos, parent } steps =
            if Model.isInline node.type_ && not (Arrays.member mark node.marks) && NodeType.allowsMark mark.type_ parent.type_ then
                Enter
                    (Step.pushMarkStep
                        { change = AddMark
                        , from = max pos from
                        , to = min (pos + Fragment.nodeSize node) to
                        , mark = mark
                        }
                        steps
                    )

            else
                Enter steps
    in
    applyAll (Array.map ChangeMark (Node.foldBetween visit Array.empty from to tr.doc)) tr


applyAll : Array Step -> Transform -> Result Error Transform
applyAll steps tr =
    Arrays.foldResult Transform.step tr steps


removeMark : Int -> Int -> Mark -> Transform -> Result Error Transform
removeMark from to mark =
    removeMarks (Array.filter ((==) mark)) from to


removeMarkType : Int -> Int -> MarkType -> Transform -> Result Error Transform
removeMarkType from to type_ =
    removeMarks (Array.filter (\mark -> mark.type_.rank == type_.rank)) from to


removeAllMarks : Int -> Int -> Transform -> Result Error Transform
removeAllMarks =
    removeMarks identity


{-| A run of nodes with the same mark. `last` is the number of its last node.
-}
type alias Run =
    { step : MarkStep, last : Int }


{-| Removes the selected marks of each node. A run of nodes with the same mark makes one step.
-}
removeMarks : (Array Mark -> Array Mark) -> Int -> Int -> Transform -> Result Error Transform
removeMarks select from to tr =
    let
        visit { node, pos } ( runs, count ) =
            if Model.isInline node.type_ && Model.isAtom node.type_ then
                let
                    addTo =
                        extendRun (count + 1) (max pos from) (min (pos + Fragment.nodeSize node) to)
                in
                Enter ( Array.foldl addTo runs (select node.marks), count + 1 )

            else
                Enter ( runs, count )

        ( found, _ ) =
            Node.foldBetween visit ( Array.empty, 0 ) from to tr.doc
    in
    applyAll (Array.map (.step >> ChangeMark) found) tr


{-| A mark that the node before did not have starts a new one.
-}
extendRun : Int -> Int -> Int -> Mark -> Array Run -> Array Run
extendRun count from to mark runs =
    let
        extend ({ step } as run) =
            if run.last == count - 1 && step.mark == mark then
                { step = { step | to = to }, last = count }

            else
                run
    in
    if Arrays.any (\run -> run.last == count - 1 && run.step.mark == mark) runs then
        Array.map extend runs

    else
        Array.push { step = { change = RemoveMark, from = from, to = to, mark = mark }, last = count } runs


{-| Where the scan of a node's children is, and the replacements to make after it.
-}
type alias Scan =
    { match : ContentMatch, start : Int, tr : Transform, replacements : Array Step }


{-| Removes what a node of a type cannot hold from the node at a position, whose content is to match from the
given state on.
-}
clearIncompatible : { newlines : Bool } -> Int -> NodeType -> ContentMatch -> Transform -> Result Error Transform
clearIncompatible { newlines } pos type_ match tr =
    Node.nodeAt pos tr.doc
        |> Result.andThen
            (Maybe.map (Model.content >> .nodes)
                >> Maybe.withDefault Array.empty
                >> Arrays.foldResult (scanChild { newlines = newlines } type_)
                    { match = match, start = pos + 1, tr = tr, replacements = Array.empty }
            )
        |> Result.andThen
            (\scan ->
                Result.andThen (applyAll (Arrays.reverse scan.replacements)) (fillEnd scan)
            )


fillEnd : Scan -> Result Error Transform
fillEnd { match, start, tr } =
    if match.validEnd then
        Ok tr

    else
        case ContentMatch.fillBefore tr.schema { toEnd = True, start = 0 } Fragment.empty match of
            Just needed ->
                Transform.replace start start (Slice.closed needed) tr

            Nothing ->
                Ok tr


scanChild : { newlines : Bool } -> NodeType -> Node -> Scan -> Result Error Scan
scanChild { newlines } type_ child scan =
    let
        end =
            scan.start + Fragment.nodeSize child

        remove mark tr =
            if NodeType.allowsMark mark.type_ type_ then
                Ok tr

            else
                Transform.step (ChangeMark { change = RemoveMark, from = scan.start, to = end, mark = mark }) tr
    in
    case ContentMatch.matchType scan.tr.schema child.type_ scan.match of
        Nothing ->
            Ok
                { scan
                    | start = end
                    , replacements = Array.push (Step.replaceStep scan.start end Slice.empty) scan.replacements
                }

        Just next ->
            Result.map
                (\tr ->
                    { match = next
                    , start = end
                    , tr = tr
                    , replacements =
                        if newlines && not (Model.keepsNewlines type_) then
                            replaceLineBreaks tr type_ scan.start child scan.replacements

                        else
                            scan.replacements
                    }
                )
                (Arrays.foldResult remove scan.tr child.marks)


{-| Adds steps that replace each line break in a text node by a space, with CR LF as one.
-}
replaceLineBreaks : Transform -> NodeType -> Int -> Node -> Array Step -> Array Step
replaceLineBreaks tr type_ start child replacements =
    let
        text =
            Model.textOf child

        space =
            Schema.text tr.schema (NodeType.allowedMarks child.marks type_) " "
                |> Result.map (Fragment.singleton >> Slice.closed)
                |> Result.withDefault Slice.empty

        add offset steps =
            if String.slice (offset - 1) (offset + 1) text == "\u{000D}\n" then
                Array.set (Array.length steps - 1)
                    (Step.replaceStep (start + offset - 1) (start + offset + 1) space)
                    steps

            else
                Array.push (Step.replaceStep (start + offset) (start + offset + 1) space) steps
    in
    List.foldl add replacements (Text.newlineOffsets text)
