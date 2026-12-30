module Commands exposing (Choice, Command(..), after, anywhere, run, settle)

{-| What the user does. Each command edits the transform, or leaves it alone when it does not apply.
-}

import Array exposing (Array)
import Arrays
import Content
import ContentMatch
import Error exposing (Error(..))
import Fragment
import Kit exposing (Kit)
import LineBreaks
import Marks
import Model exposing (Node, Slice)
import Named
import Node exposing (Walk(..))
import NodeType
import Random exposing (Generator)
import ReplaceRange
import ResolvedPos
import Schema
import Slice
import Step exposing (Step(..))
import Structure
import Text
import Transform exposing (Transform)
import Value exposing (Attrs, Value(..))


type Command
    = TypeText
    | Backspace
    | DeleteRange
    | ToggleMark
    | Split
    | Join
    | Wrap
    | Lift
    | SetBlockType
    | Paste
    | InsertNode
    | SetAttrs
    | ToggleNodeMark
    | Move
    | Raw


{-| The random choices of one edit.
-}
type alias Choice =
    { from : Int, to : Int, span : Float, far : Float, pick : Int }


type alias Edit =
    Result Error Transform


run : Kit -> Command -> Choice -> Transform -> Generator Transform
run kit command choice tr =
    case command of
        TypeText ->
            typeText kit choice tr

        Backspace ->
            Random.fromResult (Transform.delete choice.from choice.to tr)

        DeleteRange ->
            after tr.doc choice.to (choice.far * choice.far * 120)
                |> Result.andThen (\to -> ReplaceRange.deleteRange choice.from to tr)
                |> Random.fromResult

        ToggleMark ->
            Random.fromResult (toggleMark kit choice tr)

        Split ->
            Random.fromResult (split kit choice tr)

        Join ->
            Random.fromResult (join choice tr)

        Wrap ->
            Random.fromResult (wrap kit choice tr)

        Lift ->
            Random.fromResult (lift kit choice tr)

        SetBlockType ->
            Random.fromResult (setBlockType kit choice tr)

        Paste ->
            Random.fromResult (paste choice tr)

        InsertNode ->
            insertNode kit choice tr

        SetAttrs ->
            Random.fromResult (setAttrs kit choice tr)

        ToggleNodeMark ->
            Random.fromResult (toggleNodeMark kit choice tr)

        Move ->
            Random.fromResult (move choice tr)

        Raw ->
            Random.fromResult (raw kit choice tr)


hasBit : Int -> Choice -> Bool
hasBit bit choice =
    modBy 2 (choice.pick // bit) == 1



-- POSITIONS


{-| Never splits a surrogate pair, like the selections an editor gets from the browser.
-}
settle : Node -> Int -> Result Error Int
settle doc pos =
    ResolvedPos.resolve doc pos
        |> Result.map
            (\at ->
                let
                    offset =
                        ResolvedPos.textOffset at

                    text =
                        Fragment.child (ResolvedPos.index (ResolvedPos.depth at) at) (Model.content (ResolvedPos.parent at))
                            |> Maybe.map Model.textOf
                            |> Maybe.withDefault ""
                in
                if offset > 0 && Text.isLowSurrogateAt offset text then
                    pos - 1

                else
                    pos
            )


after : Node -> Int -> Float -> Result Error Int
after doc from distance =
    settle doc (min (Model.content doc).size (from + floor distance))


anywhere : Node -> Float -> Result Error Int
anywhere doc at =
    settle doc (floor (at * toFloat ((Model.content doc).size + 1)))


{-| Copies nothing unless the range starts and ends in textblocks, as a text selection does.
-}
copy : Bool -> Int -> Int -> Node -> Result Error Slice
copy includeParents from to doc =
    let
        isInTextblock pos =
            Result.map (\at -> (ResolvedPos.parent at).type_.inlineContent) (ResolvedPos.resolve doc pos)
    in
    Result.map2 (&&) (isInTextblock from) (isInTextblock to)
        |> Result.andThen
            (\areInTextblocks ->
                if areInTextblocks then
                    Node.slice includeParents from to doc

                else
                    Ok Slice.empty
            )



-- COMMANDS


typeText : Kit -> Choice -> Transform -> Generator Transform
typeText kit { from, to, pick } tr =
    let
        end =
            if modBy 4 pick == 0 then
                to

            else
                from

        insertAt at string =
            if (ResolvedPos.parent at).type_.inlineContent then
                Schema.text kit.schema (ResolvedPos.marks at) string
                    |> Result.andThen (\node -> Transform.replaceWith from end node tr)

            else
                Schema.text kit.schema Array.empty string
                    |> Result.andThen (\node -> Content.node kit kit.paragraph Nothing (Array.fromList [ node ]))
                    |> Result.andThen (\node -> Transform.insert from node tr)
    in
    Random.fromResult (ResolvedPos.resolve tr.doc from)
        |> Random.andThen
            (\at ->
                Content.write { lines = (ResolvedPos.parent at).type_.spec.code } (1 + modBy 20 pick)
                    |> Random.andThen (insertAt at >> Random.fromResult)
            )


toggleMark : Kit -> Choice -> Transform -> Edit
toggleMark kit ({ from, to, pick } as choice) tr =
    let
        toggle mark =
            if not (Node.rangeHasMark from to mark.type_ tr.doc) then
                Marks.addMark from to mark tr

            else if hasBit 64 choice then
                Marks.removeMarkType from to mark.type_ tr

            else
                Marks.removeMark from to mark tr
    in
    case modBy 6 pick of
        0 ->
            Result.andThen toggle (Kit.link kit pick)

        1 ->
            Result.andThen toggle (Kit.comment kit pick)

        2 ->
            toggle kit.em

        3 ->
            toggle kit.strong

        4 ->
            toggle kit.code

        _ ->
            Marks.removeAllMarks from to tr


split : Kit -> Choice -> Transform -> Edit
split kit { from, pick } tr =
    let
        levels =
            1 + modBy 2 pick

        typesAfter at =
            let
                parent =
                    ResolvedPos.parent at

                atEnd =
                    at.parentOffset == (Model.content parent).size
            in
            if atEnd && parent.type_.id == kit.heading.id then
                Array.push (Just { type_ = kit.paragraph, attrs = Nothing }) (Array.repeat (levels - 1) Nothing)

            else
                Array.empty
        splitWith types =
            Structure.canSplit kit.schema tr.doc from levels types
                |> andThenIf (Structure.split from levels types) tr
    in
    ResolvedPos.resolve tr.doc from
        |> Result.andThen (typesAfter >> splitWith)


{-| Edits the transform when a check says so.
-}
andThenIf : (Transform -> Edit) -> Transform -> Result Error Bool -> Edit
andThenIf edit tr =
    Result.andThen
        (\applies ->
            if applies then
                edit tr

            else
                Ok tr
        )


{-| Edits the transform when there is something to do it with.
-}
withFound : Transform -> (a -> Edit) -> Maybe a -> Edit
withFound tr edit found =
    Maybe.withDefault (Ok tr) (Maybe.map edit found)


join : Choice -> Transform -> Edit
join ({ from, pick } as choice) tr =
    let
        joinBefore at =
            if ResolvedPos.depth at == 0 then
                Ok tr

            else
                let
                    before =
                        ResolvedPos.beforeNode (ResolvedPos.depth at) at
                in
                Structure.canJoin tr.schema tr.doc before
                    |> andThenIf (Structure.join before) tr
    in
    if modBy 3 pick /= 0 then
        Structure.joinPoint tr.schema { after = hasBit 8 choice } tr.doc from
            |> Result.andThen (withFound tr (\point -> Structure.join point tr))

    else
        Result.andThen joinBefore (ResolvedPos.resolve tr.doc from)


number : String -> Int -> Attrs
number name value =
    Named.fromList [ ( name, Number value ) ]


blockRange : (Node -> Bool) -> Choice -> Transform -> Result Error (Maybe ResolvedPos.NodeRange)
blockRange accept { from, to } tr =
    Result.map2 (ResolvedPos.blockRange accept)
        (ResolvedPos.resolve tr.doc to)
        (ResolvedPos.resolve tr.doc from)


wrap : Kit -> Choice -> Transform -> Edit
wrap kit ({ pick } as choice) tr =
    let
        specifier =
            case modBy 3 pick of
                0 ->
                    { type_ = kit.blockquote, attrs = Nothing }

                1 ->
                    { type_ = kit.bulletList, attrs = Nothing }

                _ ->
                    { type_ = kit.orderedList, attrs = Just (number "order" (1 + modBy 9 pick)) }

        wrapRange range =
            Structure.findWrapping tr.schema range specifier
                |> withFound tr (\wrappers -> Structure.wrap range wrappers tr)
    in
    Result.andThen (withFound tr wrapRange) (blockRange (always True) choice tr)


lift : Kit -> Choice -> Transform -> Edit
lift kit choice tr =
    let
        accept node =
            (modBy 4 choice.pick /= 0)
                || (Maybe.map (.type_ >> .id) (Fragment.firstChild (Model.content node)) == Just kit.listItem.id)

        liftRange range =
            Structure.liftTarget tr.schema range
                |> withFound tr (\target -> Structure.lift range target tr)
    in
    Result.andThen (withFound tr liftRange) (blockRange accept choice tr)


setBlockType : Kit -> Choice -> Transform -> Edit
setBlockType kit { from, to, pick } =
    case modBy 3 pick of
        0 ->
            LineBreaks.setBlockType from to kit.paragraph Nothing

        1 ->
            LineBreaks.setBlockType from to kit.heading (Just (number "level" (1 + modBy 4 pick)))

        _ ->
            LineBreaks.setBlockType from to kit.codeBlock Nothing


paste : Choice -> Transform -> Edit
paste ({ from, to, span, far, pick } as choice) tr =
    anywhere tr.doc far
        |> Result.andThen
            (\start ->
                after tr.doc start (span * 160)
                    |> Result.andThen (\end -> copy (modBy 8 pick == 0) start end tr.doc)
            )
        |> Result.andThen
            (\slice ->
                if Slice.size slice == 0 then
                    Ok tr

                else if hasBit 16 choice then
                    Transform.replace from to slice tr

                else
                    ReplaceRange.replaceRange from to slice tr
            )


insertNode : Kit -> Choice -> Transform -> Generator Transform
insertNode kit ({ from, to, pick } as choice) tr =
    let
        node =
            case modBy 4 pick of
                0 ->
                    Random.fromResult (Content.node kit kit.horizontalRule Nothing Array.empty)

                1 ->
                    Content.image kit

                2 ->
                    ContentMatch.createAndFill kit.schema kit.table
                        |> Result.fromMaybe (RangeError "A table cannot be filled")
                        |> Random.fromResult

                _ ->
                    Content.write { lines = False } 5
                        |> Random.andThen (Schema.text kit.schema Array.empty >> Random.fromResult)
                        |> Random.andThen
                            (\text ->
                                Random.fromResult (Content.node kit kit.heading (Just (number "level" 2)) (Array.fromList [ text ]))
                            )

        end =
            if hasBit 16 choice then
                to

            else
                from
    in
    Random.andThen (\inserted -> Random.fromResult (ReplaceRange.replaceRangeWith from end inserted tr)) node


setAttrs : Kit -> Choice -> Transform -> Edit
setAttrs kit ({ from, pick } as choice) tr =
    let
        value =
            1 + modBy 9 pick

        change name other pos =
            if hasBit 16 choice then
                Transform.setNodeAttribute pos name (Number value) tr

            else
                Structure.setNodeMarkup pos { type_ = other, attrs = Nothing } tr

        search depth at =
            let
                type_ =
                    (ResolvedPos.node depth at).type_
            in
            if depth == 0 then
                setOutside at

            else if type_.id == kit.heading.id then
                change "level" kit.paragraph (ResolvedPos.beforeNode depth at)

            else if type_.id == kit.orderedList.id then
                change "order" kit.bulletList (ResolvedPos.beforeNode depth at)

            else
                search (depth - 1) at

        setOutside at =
            if ResolvedPos.depth at > 0 && hasBit 32 choice then
                Structure.setNodeMarkup (ResolvedPos.beforeNode (ResolvedPos.depth at) at)
                    { type_ = kit.heading, attrs = Just (number "level" value) }
                    tr

            else if hasBit 64 choice then
                Transform.setDocAttribute "version" (Number value) tr

            else
                Transform.setDocAttribute "version" (String ("x" ++ String.fromInt value)) tr
    in
    ResolvedPos.resolve tr.doc from
        |> Result.andThen (\at -> search (ResolvedPos.depth at) at)


{-| The position of the first image in the 400 positions from the given one on, and its marks.
-}
findImage : Kit -> Int -> Node -> Maybe ( Int, Array Model.Mark )
findImage kit from doc =
    let
        visit { node, pos } found =
            if found /= Nothing then
                Skip found

            else if pos >= from && node.type_.id == kit.image.id then
                Skip (Just ( pos, node.marks ))

            else
                Enter found
    in
    Node.foldBetween visit Nothing from (min (Model.content doc).size (from + 400)) doc


toggleNodeMark : Kit -> Choice -> Transform -> Edit
toggleNodeMark kit ({ from, pick } as choice) tr =
    let
        toggle ( pos, marks ) mark =
            if not (Arrays.member mark marks) then
                Transform.addNodeMark pos mark tr

            else if hasBit 64 choice then
                Transform.removeNodeMarkType pos mark.type_ tr

            else
                Transform.removeNodeMark pos mark tr

        chosen =
            if modBy 3 pick == 0 then
                Ok kit.em

            else
                Kit.comment kit pick
    in
    findImage kit from tr.doc
        |> withFound tr (\image -> Result.andThen (toggle image) chosen)


move : Choice -> Transform -> Edit
move { from, to, far } tr =
    let
        insertAt slice pos deleted =
            case ( slice.openStart + slice.openEnd, Fragment.children slice.content ) of
                ( 0, [ only ] ) ->
                    ReplaceRange.replaceRangeWith pos pos only deleted

                _ ->
                    ReplaceRange.replaceRange pos pos slice deleted

        moveTo ( slice, target ) =
            if Slice.size slice == 0 then
                Ok tr

            else
                Result.map2 Tuple.pair
                    (Structure.dropPoint tr.schema tr.doc target slice)
                    (ReplaceRange.deleteRange from to tr)
                    |> Result.andThen
                        (\( point, deleted ) ->
                            insertAt slice (Transform.mapAfter 0 (Maybe.withDefault target point) deleted) deleted
                        )
    in
    Result.map2 Tuple.pair (copy False from to tr.doc) (anywhere tr.doc far)
        |> Result.andThen moveTo


{-| Applies steps that no command has checked, as a faulty or malicious peer would send them.
-}
raw : Kit -> Choice -> Transform -> Edit
raw kit ({ from, to, far, pick } as choice) tr =
    case modBy 4 pick of
        0 ->
            anywhere tr.doc far
                |> Result.andThen
                    (\start ->
                        after tr.doc start 30
                            |> Result.andThen (\end -> Node.slice False start end tr.doc)
                    )
                |> Result.andThen
                    (\slice ->
                        Transform.step (Replace { from = from, to = to, slice = slice, structure = hasBit 16 choice }) tr
                    )

        1 ->
            Result.map2
                (\end quote ->
                    ReplaceAround
                        { from = from
                        , to = end
                        , gapFrom = from
                        , gapTo = to
                        , slice = Slice.closed (Fragment.singleton quote)
                        , insert = 1
                        , structure = hasBit 16 choice
                        }
                )
                (after tr.doc to (far * 40))
                (NodeType.create Nothing Fragment.empty Array.empty kit.blockquote)
                |> Result.andThen (\step -> Transform.step step tr)

        2 ->
            ResolvedPos.resolve tr.doc from
                |> Result.andThen
                    (\at -> Structure.split from (min (ResolvedPos.depth at) (1 + modBy 3 (pick // 16))) Array.empty tr)

        _ ->
            Node.nodeAt from tr.doc
                |> Result.andThen
                    (\found ->
                        let
                            applies =
                                Maybe.withDefault True
                                    (Maybe.map (\node -> Model.isText node || node.type_.id == kit.heading.id) found)
                        in
                        if applies then
                            Transform.setNodeAttribute from "level" (String "x") tr

                        else
                            Ok tr
                    )
