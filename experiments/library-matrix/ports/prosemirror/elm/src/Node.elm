module Node exposing
    ( Visit
    , Walk(..)
    , canReplace
    , canReplaceWith
    , check
    , contentMatchAt
    , copy
    , foldBetween
    , hasMarkup
    , nodeAt
    , rangeHasMark
    , slice
    , textBetween
    )

{-| Operations on a node and what is below it.
-}

import Array exposing (Array)
import Arrays
import Attributes
import ContentMatch
import Error exposing (Error(..))
import Fragment
import Mark
import Model exposing (Body(..), ContentMatch, Fragment, Mark, MarkType, Node, NodeType, Schema, Slice)
import Named
import NodeType
import ResolvedPos
import Value exposing (Attrs)


{-| The node with other content.
-}
copy : Fragment -> Node -> Node
copy content node =
    { node | body = Children content }


{-| Compares with the default attributes when there are none.
-}
hasMarkup : NodeType -> Maybe Attrs -> Array Mark -> Node -> Bool
hasMarkup type_ given marks node =
    let
        attrs =
            case given of
                Just values ->
                    values

                Nothing ->
                    Maybe.withDefault Named.empty type_.defaultAttrs
    in
    node.type_.id == type_.id && node.attrs == attrs && node.marks == marks


{-| Cuts out the part of the document between two positions.
-}
slice : Bool -> Int -> Int -> Node -> Result Error Slice
slice includeParents from to node =
    if from == to then
        Ok { content = Fragment.empty, openStart = 0, openEnd = 0 }

    else
        Result.map2
            (\start end ->
                let
                    depth =
                        if includeParents then
                            0

                        else
                            ResolvedPos.sharedDepth to start

                    offset =
                        ResolvedPos.start depth start
                in
                { content = Fragment.cut (from - offset) (to - offset) (Model.content (ResolvedPos.node depth start))
                , openStart = ResolvedPos.depth start - depth
                , openEnd = ResolvedPos.depth end - depth
                }
            )
            (ResolvedPos.resolve node from)
            (ResolvedPos.resolve node to)


{-| The node after a position.
-}
nodeAt : Int -> Node -> Result Error (Maybe Node)
nodeAt pos node =
    case Fragment.findIndex pos (Model.content node) of
        Err error ->
            Err error

        Ok { index, offset } ->
            case Fragment.child index (Model.content node) of
                Nothing ->
                    Ok Nothing

                Just child ->
                    if offset == pos || Model.isText child then
                        Ok (Just child)

                    else
                        nodeAt (pos - offset - 1) child


type alias Visit =
    { node : Node, pos : Int, parent : Node }


{-| The state after a visit, and whether to go on with the children of the visited node.
-}
type Walk a
    = Enter a
    | Skip a


{-| Folds over the descendants between two positions, parents before their children.
-}
foldBetween : (Visit -> a -> Walk a) -> a -> Int -> Int -> Node -> a
foldBetween visit initial from to node =
    walk visit { parent = node, content = Model.content node, from = from, to = to, start = 0 } 0 0 initial


{-| The children that are being walked. `from` and `to` are relative to `start`.
-}
type alias Siblings =
    { parent : Node, content : Fragment, from : Int, to : Int, start : Int }


walk : (Visit -> a -> Walk a) -> Siblings -> Int -> Int -> a -> a
walk visit siblings index pos state =
    case Fragment.child index siblings.content of
        Just node ->
            let
                end =
                    pos + Fragment.nodeSize node
            in
            if pos >= siblings.to then
                state

            else if end <= siblings.from then
                walk visit siblings (index + 1) end state

            else
                walk visit siblings (index + 1) end (walkNode visit siblings node pos state)

        Nothing ->
            state


walkNode : (Visit -> a -> Walk a) -> Siblings -> Node -> Int -> a -> a
walkNode visit siblings node pos state =
    case visit { node = node, pos = siblings.start + pos, parent = siblings.parent } state of
        Skip next ->
            next

        Enter next ->
            let
                content =
                    Model.content node
            in
            walk visit
                { parent = node
                , content = content
                , from = max 0 (siblings.from - pos - 1)
                , to = min content.size (siblings.to - pos - 1)
                , start = siblings.start + pos + 1
                }
                0
                0
                next


rangeHasMark : Int -> Int -> MarkType -> Node -> Bool
rangeHasMark from to type_ root =
    let
        visit { node } found =
            if found || Mark.hasType type_ node.marks then
                Skip True

            else
                Enter False
    in
    to > from && foldBetween visit False from to root


{-| Collects the text in a range, with a separator between blocks and a stand-in for leaves.
-}
textBetween : { blockSeparator : String, leafText : String } -> Int -> Int -> Node -> String
textBetween { blockSeparator, leafText } from to root =
    let
        visit { node, pos } ( text, isFirst ) =
            let
                part =
                    case node.body of
                        Text string ->
                            String.slice (max from pos - pos) (to - pos) string

                        Children _ ->
                            if Model.isLeaf node.type_ then
                                leafText

                            else
                                ""

                startsBlock =
                    not (Model.isInline node.type_)
                        && ((Model.isLeaf node.type_ && part /= "") || Model.isTextblock node.type_)
                        && (blockSeparator /= "")
            in
            if startsBlock && not isFirst then
                Enter ( text ++ blockSeparator ++ part, False )

            else
                Enter ( text ++ part, isFirst && not startsBlock )
    in
    Tuple.first (foldBetween visit ( "", True ) from to root)


{-| The state of the content match after the first children.
-}
contentMatchAt : Schema -> Int -> Node -> Maybe ContentMatch
contentMatchAt schema index node =
    ContentMatch.matchFragment schema 0 index (Model.content node) node.type_.contentMatch


{-| Whether the children between two indices can be replaced.
-}
canReplace : Schema -> Int -> Int -> Fragment -> Node -> Bool
canReplace schema from to replacement node =
    let
        endsValidly match =
            matchesToEnd schema to node match
                && Arrays.all (\child -> NodeType.allowsMarks child.marks node.type_) replacement.nodes
    in
    contentMatchAt schema from node
        |> Maybe.andThen (ContentMatch.matchFragment schema 0 (Fragment.childCount replacement) replacement)
        |> Maybe.map endsValidly
        |> Maybe.withDefault False


{-| `canReplace` for a node of the given type.
-}
canReplaceWith : Schema -> Int -> Int -> NodeType -> Array Mark -> Node -> Bool
canReplaceWith schema from to type_ marks node =
    NodeType.allowsMarks marks node.type_
        && (contentMatchAt schema from node
                |> Maybe.andThen (ContentMatch.matchType schema type_)
                |> Maybe.map (matchesToEnd schema to node)
                |> Maybe.withDefault False
           )


{-| Whether the children from an index on lead from a state to a valid end.
-}
matchesToEnd : Schema -> Int -> Node -> ContentMatch -> Bool
matchesToEnd schema index node match =
    let
        content =
            Model.content node
    in
    ContentMatch.matchFragment schema index (Fragment.childCount content) content match
        |> Maybe.map .validEnd
        |> Maybe.withDefault False


{-| Looks for a node that breaks the schema, here or below.
-}
check : Schema -> Node -> Result Error ()
check schema node =
    let
        checkMark mark =
            Result.andThen (\set -> Result.map (\_ -> Mark.addToSet set mark) (Mark.check mark))

        checkSet set =
            if set == node.marks then
                Ok ()

            else
                Err
                    (RangeError
                        ("Invalid collection of marks for node "
                            ++ node.type_.name
                            ++ ": "
                            ++ String.join "," (List.map (\mark -> mark.type_.name) (Array.toList node.marks))
                        )
                    )
    in
    NodeType.checkContent schema (Model.content node) node.type_
        |> Result.andThen (\_ -> Attributes.check "node" node.type_.name node.type_.attributes node.attrs)
        |> Result.andThen (\_ -> Array.foldl checkMark (Ok Array.empty) node.marks)
        |> Result.andThen checkSet
        |> Result.andThen
            (\_ ->
                List.foldl (\child -> Result.andThen (\_ -> check schema child))
                    (Ok ())
                    (Fragment.children (Model.content node))
            )
