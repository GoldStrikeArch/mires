module Step exposing
    ( MarkChange(..)
    , MarkStep
    , Outcome(..)
    , Step(..)
    , apply
    , id
    , invert
    , map
    , merge
    , pushMarkStep
    , replaceStep
    , stepMap
    )

{-| Atomic changes of a document that can be inverted, and mapped through other changes.
-}

import Array exposing (Array)
import Arrays
import Error exposing (Error(..))
import Fragment
import Mapping exposing (Mapping)
import Mark
import Model exposing (Body(..), Fragment, Mark, Node, Schema, Slice)
import Named
import Node exposing (Walk(..))
import NodeType
import Replace
import ResolvedPos
import Slice
import StepMap exposing (Assoc(..), StepMap)
import Value exposing (Value)


{-| With `structure`, a replacement fails when it would overwrite content, rather than only open and close
tokens. `ReplaceAround` keeps the part between `gapFrom` and `gapTo`, which moves to `insert` in the slice.
The node steps change the node after `pos`.
-}
type Step
    = Replace { from : Int, to : Int, slice : Slice, structure : Bool }
    | ReplaceAround
        { from : Int
        , to : Int
        , gapFrom : Int
        , gapTo : Int
        , slice : Slice
        , insert : Int
        , structure : Bool
        }
    | ChangeMark MarkStep
    | ChangeMarks (Array MarkStep)
    | ChangeNodeMark { change : MarkChange, pos : Int, mark : Mark }
    | SetAttr { pos : Int, attr : String, value : Value }
    | SetDocAttr { attr : String, value : Value }


type MarkChange
    = AddMark
    | RemoveMark


{-| Changes one mark on the inline content of a range.
-}
type alias MarkStep =
    { change : MarkChange, from : Int, to : Int, mark : Mark }


replaceStep : Int -> Int -> Slice -> Step
replaceStep from to slice =
    Replace { from = from, to = to, slice = slice, structure = False }


{-| Names the kind of the step in its JSON form.
-}
id : Step -> String
id step =
    case step of
        Replace _ ->
            "replace"

        ReplaceAround _ ->
            "replaceAround"

        ChangeMark { change } ->
            case change of
                AddMark ->
                    "addMark"

                RemoveMark ->
                    "removeMark"

        ChangeMarks _ ->
            "markSet"

        ChangeNodeMark { change } ->
            case change of
                AddMark ->
                    "addNodeMark"

                RemoveMark ->
                    "removeNodeMark"

        SetAttr _ ->
            "attr"

        SetDocAttr _ ->
            "docAttr"


{-| The ranges that the step replaces.
-}
stepMap : Step -> StepMap
stepMap step =
    case step of
        Replace { from, to, slice } ->
            StepMap.fromRanges (Array.fromList [ { start = from, oldSize = to - from, newSize = Slice.size slice } ])

        ReplaceAround { from, to, gapFrom, gapTo, slice, insert } ->
            StepMap.fromRanges
                (Array.fromList
                    [ { start = from, oldSize = gapFrom - from, newSize = insert }
                    , { start = gapTo, oldSize = to - gapTo, newSize = Slice.size slice - insert }
                    ]
                )

        _ ->
            StepMap.empty



-- APPLY


{-| The new document, or why the step does not apply.
-}
type Outcome
    = Applied Node
    | Failed String


failed : String -> Result Error Outcome
failed message =
    Ok (Failed message)


{-| There is an error only for steps that do not belong to the document.
-}
apply : Schema -> Node -> Step -> Result Error Outcome
apply schema doc step =
    case step of
        Replace { from, to, slice, structure } ->
            unlessOverwrites structure [ ( from, to ) ] doc "Structure replace would overwrite content" <|
                \_ -> applyReplace schema from to slice doc

        ReplaceAround { from, to, gapFrom, gapTo, slice, insert, structure } ->
            unlessOverwrites structure [ ( from, gapFrom ), ( gapTo, to ) ] doc "Structure gap-replace would overwrite content" <|
                \_ ->
                    Node.slice False gapFrom gapTo doc
                        |> Result.andThen
                            (\gap ->
                                if gap.openStart > 0 || gap.openEnd > 0 then
                                    failed "Gap is not a flat range"

                                else
                                    Slice.insertAt schema insert gap.content slice
                                        |> Result.andThen
                                            (Maybe.map (\inserted -> applyReplace schema from to inserted doc)
                                                >> Maybe.withDefault (failed "Content does not fit in gap")
                                            )
                            )

        ChangeMark markStep ->
            applyMarkStep schema markStep doc

        ChangeMarks markSteps ->
            Arrays.foldResult (applyNext schema) (Applied doc) markSteps

        ChangeNodeMark { change, pos, mark } ->
            replaceNodeAt schema pos "No node at mark step's position" doc <|
                \node -> NodeType.create (Just node.attrs) Fragment.empty (changeMarks change mark node.marks) node.type_

        SetAttr { pos, attr, value } ->
            replaceNodeAt schema pos "No node at attribute step's position" doc <|
                withAttr attr value Fragment.empty

        SetDocAttr { attr, value } ->
            withAttr attr value (Model.content doc) doc
                |> Result.map Applied
                |> recoverFailure


{-| Reports the errors that only say that a step does not fit as a failure.
-}
recoverFailure : Result Error Outcome -> Result Error Outcome
recoverFailure result =
    case result of
        Err (ReplaceError message) ->
            failed message

        Err (ValidationError message) ->
            failed message

        _ ->
            result


applyReplace : Schema -> Int -> Int -> Slice -> Node -> Result Error Outcome
applyReplace schema from to slice doc =
    recoverFailure (Result.map Applied (Replace.replace schema from to slice doc))


applyNext : Schema -> MarkStep -> Outcome -> Result Error Outcome
applyNext schema markStep outcome =
    case outcome of
        Applied doc ->
            applyMarkStep schema markStep doc

        Failed _ ->
            Ok outcome


applyMarkStep : Schema -> MarkStep -> Node -> Result Error Outcome
applyMarkStep schema markStep doc =
    Result.map2 Tuple.pair (Node.slice False markStep.from markStep.to doc) (ResolvedPos.resolve doc markStep.from)
        |> Result.andThen
            (\( old, start ) ->
                let
                    parent =
                        ResolvedPos.node (ResolvedPos.sharedDepth markStep.to start) start
                in
                applyReplace schema
                    markStep.from
                    markStep.to
                    { old | content = changeInline markStep parent old.content }
                    doc
            )


changeMarks : MarkChange -> Mark -> Array Mark -> Array Mark
changeMarks change mark set =
    case change of
        AddMark ->
            Mark.addToSet set mark

        RemoveMark ->
            Mark.removeFromSet set mark


{-| Changes the marks of the inline nodes at any depth.
-}
changeInline : MarkStep -> Node -> Fragment -> Fragment
changeInline markStep parent fragment =
    let
        changeNode node =
            let
                content =
                    Model.content node

                updated =
                    if content.size > 0 then
                        Node.copy (changeInline markStep node content) node

                    else
                        node
            in
            if Model.isInline node.type_ && appliesTo node then
                Fragment.withMarks (changeMarks markStep.change markStep.mark node.marks) updated

            else
                updated

        appliesTo node =
            case markStep.change of
                AddMark ->
                    Model.isAtom node.type_ && NodeType.allowsMark markStep.mark.type_ parent.type_

                RemoveMark ->
                    True
    in
    Fragment.fromArray (Array.map changeNode fragment.nodes)


withAttr : String -> Value -> Fragment -> Node -> Result Error Node
withAttr attr value content node =
    NodeType.create (Just (Named.set attr value node.attrs)) content node.marks node.type_


{-| Replaces the node after a position by an updated one without content. The content stays, as the open end
of the slice.
-}
replaceNodeAt : Schema -> Int -> String -> Node -> (Node -> Result Error Node) -> Result Error Outcome
replaceNodeAt schema pos missing doc update =
    Node.nodeAt pos doc
        |> Result.andThen
            (\found ->
                case found of
                    Just node ->
                        update node
                            |> Result.andThen
                                (\updated ->
                                    applyReplace schema
                                        pos
                                        (pos + 1)
                                        { content = Fragment.singleton updated
                                        , openStart = 0
                                        , openEnd =
                                            if Model.isLeaf node.type_ then
                                                0

                                            else
                                                1
                                        }
                                        doc
                                )
                            |> recoverFailure

                    Nothing ->
                        failed missing
            )


unlessOverwrites : Bool -> List ( Int, Int ) -> Node -> String -> (() -> Result Error Outcome) -> Result Error Outcome
unlessOverwrites structure ranges doc message continue =
    if not structure then
        continue ()

    else
        case ranges of
            [] ->
                continue ()

            ( from, to ) :: rest ->
                hasContentBetween from to doc
                    |> Result.andThen
                        (\overwrites ->
                            if overwrites then
                                failed message

                            else
                                unlessOverwrites structure rest doc message continue
                        )


{-| Whether there is more than closing and opening tokens between two positions.
-}
hasContentBetween : Int -> Int -> Node -> Result Error Bool
hasContentBetween from to doc =
    let
        isAtEnd start depth =
            ResolvedPos.indexAfter depth start == Fragment.childCount (Model.content (ResolvedPos.node depth start))

        leave start depth distance =
            if distance > 0 && depth > 0 && isAtEnd start depth then
                leave start (depth - 1) (distance - 1)

            else
                enter distance
                    (Fragment.child (ResolvedPos.indexAfter depth start) (Model.content (ResolvedPos.node depth start)))

        enter distance next =
            if distance <= 0 then
                False

            else
                case next of
                    Just node ->
                        Model.isLeaf node.type_ || enter (distance - 1) (Fragment.firstChild (Model.content node))

                    Nothing ->
                        True
    in
    Result.map (\start -> leave start (ResolvedPos.depth start) (to - from)) (ResolvedPos.resolve doc from)



-- INVERT


{-| The step that undoes a step. `doc` is the document before it.
-}
invert : Node -> Step -> Result Error Step
invert doc step =
    case step of
        Replace { from, to, slice } ->
            Node.slice False from to doc
                |> Result.map (replaceStep from (from + Slice.size slice))

        ReplaceAround { from, to, gapFrom, gapTo, slice, insert, structure } ->
            Node.slice False from to doc
                |> Result.andThen (Slice.removeBetween (gapFrom - from) (gapTo - from))
                |> Result.map
                    (\old ->
                        ReplaceAround
                            { from = from
                            , to = from + Slice.size slice + (gapTo - gapFrom)
                            , gapFrom = from + insert
                            , gapTo = from + insert + (gapTo - gapFrom)
                            , slice = old
                            , insert = gapFrom - from
                            , structure = structure
                            }
                    )

        ChangeMark markStep ->
            let
                steps =
                    invertMarkStep doc markStep
            in
            case ( Array.length steps, Array.get 0 steps ) of
                ( 1, Just only ) ->
                    Ok (ChangeMark only)

                _ ->
                    Ok (ChangeMarks steps)

        ChangeMarks markSteps ->
            Ok (ChangeMarks (Arrays.concatMap (invertMarkStep doc) markSteps))

        ChangeNodeMark { change, pos, mark } ->
            Node.nodeAt pos doc
                |> Result.map (Maybe.map .marks >> Maybe.withDefault Array.empty >> invertNodeMark change pos mark)

        SetAttr { pos, attr } ->
            Node.nodeAt pos doc
                |> Result.map (\node -> SetAttr { pos = pos, attr = attr, value = attrOf attr node })

        SetDocAttr { attr } ->
            Ok (SetDocAttr { attr = attr, value = attrOf attr (Just doc) })


attrOf : String -> Maybe Node -> Value
attrOf attr node =
    Maybe.withDefault Value.Null (Maybe.andThen (.attrs >> Named.get attr) node)


invertNodeMark : MarkChange -> Int -> Mark -> Array Mark -> Step
invertNodeMark change pos mark set =
    let
        step changeBack changed =
            ChangeNodeMark { change = changeBack, pos = pos, mark = changed }
    in
    case change of
        RemoveMark ->
            if Arrays.member mark set then
                step AddMark mark

            else
                step RemoveMark mark

        AddMark ->
            let
                added =
                    Mark.addToSet set mark
            in
            if Array.length added /= Array.length set then
                step RemoveMark mark

            else
                case Arrays.find (\old -> not (Arrays.member old added)) set of
                    Just replaced ->
                        step AddMark replaced

                    Nothing ->
                        step AddMark mark


invertMarkStep : Node -> MarkStep -> Array MarkStep
invertMarkStep doc { change, from, to, mark } =
    let
        visit { node, pos } steps =
            if not (Model.isInline node.type_ && Model.isAtom node.type_) then
                Enter steps

            else
                let
                    push changeBack changed =
                        pushMarkStep
                            { change = changeBack
                            , from = max from pos
                            , to = min to (pos + Fragment.nodeSize node)
                            , mark = changed
                            }

                    added =
                        Mark.addToSet node.marks mark
                in
                case change of
                    RemoveMark ->
                        if Arrays.member mark node.marks then
                            Enter (push AddMark mark steps)

                        else
                            Enter steps

                    AddMark ->
                        if added == node.marks then
                            Enter steps

                        else
                            Array.filter (\old -> not (Arrays.member old added)) node.marks
                                |> Array.foldl (push AddMark) (push RemoveMark mark steps)
                                |> Enter
    in
    Node.foldBetween visit Array.empty from to doc


{-| Adds a step, or extends the last one when the new one is of the same kind and starts at its end.
-}
pushMarkStep : MarkStep -> Array MarkStep -> Array MarkStep
pushMarkStep step steps =
    case Arrays.last steps of
        Just last ->
            if last.change == step.change && last.to == step.from && last.mark == step.mark then
                Array.set (Array.length steps - 1) { last | to = step.to } steps

            else
                Array.push step steps

        Nothing ->
            Array.push step steps



-- MAP


{-| The step with its positions mapped, unless its content was deleted.
-}
map : Mapping -> Step -> Maybe Step
map mapping step =
    case step of
        Replace replaced ->
            let
                from =
                    Mapping.mapResult After replaced.from mapping

                to =
                    Mapping.mapResult Before replaced.to mapping
            in
            if from.deletion.across && to.deletion.across then
                Nothing

            else
                Just (Replace { replaced | from = from.pos, to = max from.pos to.pos })

        ReplaceAround replaced ->
            let
                from =
                    Mapping.mapResult After replaced.from mapping

                to =
                    Mapping.mapResult Before replaced.to mapping

                gapFrom =
                    if replaced.from == replaced.gapFrom then
                        from.pos

                    else
                        Mapping.map Before replaced.gapFrom mapping

                gapTo =
                    if replaced.to == replaced.gapTo then
                        to.pos

                    else
                        Mapping.map After replaced.gapTo mapping
            in
            if (from.deletion.across && to.deletion.across) || gapFrom < from.pos || gapTo > to.pos || gapFrom > gapTo then
                Nothing

            else
                Just (ReplaceAround { replaced | from = from.pos, to = to.pos, gapFrom = gapFrom, gapTo = gapTo })

        ChangeMark markStep ->
            Maybe.map ChangeMark (mapMarkStep mapping markStep)

        ChangeMarks markSteps ->
            let
                mapped =
                    Arrays.filterMap (mapMarkStep mapping) markSteps
            in
            if Array.isEmpty mapped then
                Nothing

            else
                Just (ChangeMarks mapped)

        ChangeNodeMark change ->
            Maybe.map (\pos -> ChangeNodeMark { change | pos = pos }) (mapNodePos mapping change.pos)

        SetAttr change ->
            Maybe.map (\pos -> SetAttr { change | pos = pos }) (mapNodePos mapping change.pos)

        SetDocAttr _ ->
            Just step


mapMarkStep : Mapping -> MarkStep -> Maybe MarkStep
mapMarkStep mapping markStep =
    let
        from =
            Mapping.map After markStep.from mapping

        to =
            Mapping.map Before markStep.to mapping
    in
    if from >= to then
        Nothing

    else
        Just { markStep | from = from, to = to }


{-| Maps the position before a node, unless that node was deleted.
-}
mapNodePos : Mapping -> Int -> Maybe Int
mapNodePos mapping pos =
    let
        result =
            Mapping.mapResult After pos mapping
    in
    if result.deletion.after || result.deletion.across then
        Nothing

    else
        Just result.pos



-- MERGE


{-| One step with the effect of two, one after the other, if that is simple.
-}
merge : Step -> Step -> Maybe Step
merge first second =
    case ( first, second ) of
        ( Replace a, Replace b ) ->
            if a.structure || b.structure then
                Nothing

            else if a.from + Slice.size a.slice == b.from && a.slice.openEnd == 0 && b.slice.openStart == 0 then
                Just (replaceStep a.from (a.to + (b.to - b.from)) (joinSlices a.slice b.slice))

            else if b.to == a.from && a.slice.openStart == 0 && b.slice.openEnd == 0 then
                Just (replaceStep b.from a.to (joinSlices b.slice a.slice))

            else
                Nothing

        ( ChangeMark a, ChangeMark b ) ->
            if a.change == b.change && a.mark == b.mark && a.from <= b.to && a.to >= b.from then
                Just (ChangeMark { a | from = min a.from b.from, to = max a.to b.to })

            else
                Nothing

        _ ->
            Nothing


joinSlices : Slice -> Slice -> Slice
joinSlices before after =
    if Slice.size before + Slice.size after == 0 then
        Slice.empty

    else
        { content = Fragment.append before.content after.content
        , openStart = before.openStart
        , openEnd = after.openEnd
        }
