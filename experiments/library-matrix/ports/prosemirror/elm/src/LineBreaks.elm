module LineBreaks exposing (LineBreaks(..), into, newlinesToNodes, nodesToNewlines, replaceMarkup, setBlockType)

{-| Changes of the block type, and what happens to line breaks when content moves between nodes that write
them as newlines and nodes that have a node for them.
-}

import Array
import ContentMatch
import Error exposing (Error(..))
import Fragment
import Marks
import Model exposing (Node, NodeType, Schema)
import Node exposing (Walk(..))
import NodeType
import ResolvedPos
import Schema
import Slice
import Step exposing (Step(..))
import Text
import Transform exposing (Transform)
import Value exposing (Attrs)


type LineBreaks
    = Keep
    | NodesToNewlines
    | NewlinesToNodes


{-| What to do with line breaks in content that moves into a node of a type.
-}
into : Schema -> NodeType -> LineBreaks
into schema type_ =
    case schema.linebreakReplacement of
        Nothing ->
            Keep

        Just replacement ->
            case ( Model.keepsNewlines type_, ContentMatch.matchType schema replacement type_.contentMatch ) of
                ( True, Nothing ) ->
                    NodesToNewlines

                ( False, Just _ ) ->
                    NewlinesToNodes

                _ ->
                    Keep


{-| Changes the textblocks in a range to another type of textblock.
-}
setBlockType : Int -> Int -> NodeType -> Maybe Attrs -> Transform -> Result Error Transform
setBlockType from to type_ attrs tr =
    let
        mapFrom =
            Transform.stepCount tr

        visit { node, pos } result =
            case result of
                Err _ ->
                    Skip result

                Ok current ->
                    if not (Model.isTextblock node.type_) || Node.hasMarkup type_ attrs Array.empty node then
                        Enter result

                    else
                        case canChangeType current.schema current.doc (Transform.mapAfter mapFrom pos current) type_ of
                            Ok True ->
                                Skip (changeBlockType mapFrom type_ attrs pos node current)

                            Ok False ->
                                Enter result

                            Err error ->
                                Skip (Err error)
    in
    if Model.isTextblock type_ then
        Node.foldBetween visit (Ok tr) from to tr.doc

    else
        Err (RangeError "Type given to setBlockType should be a textblock")


canChangeType : Schema -> Node -> Int -> NodeType -> Result Error Bool
canChangeType schema doc pos type_ =
    ResolvedPos.resolve doc pos
        |> Result.map
            (\at ->
                let
                    index =
                        ResolvedPos.index (ResolvedPos.depth at) at
                in
                Node.canReplaceWith schema index (index + 1) type_ Array.empty (ResolvedPos.parent at)
            )


changeBlockType : Int -> NodeType -> Maybe Attrs -> Int -> Node -> Transform -> Result Error Transform
changeBlockType mapFrom type_ attrs pos node tr =
    let
        lineBreaks =
            into tr.schema type_

        when wanted convert current =
            if lineBreaks == wanted then
                convert mapFrom pos node current

            else
                Ok current

        clear current =
            Marks.clearIncompatible { newlines = lineBreaks == Keep }
                (Transform.mapAfter mapFrom pos current)
                type_
                type_.contentMatch
                current

        change updated current =
            replaceMarkup (Transform.mapAfter mapFrom pos current)
                (Transform.mapAfter mapFrom (pos + Fragment.nodeSize node) current)
                updated
                current
    in
    when NodesToNewlines nodesToNewlines tr
        |> Result.andThen clear
        |> Result.andThen
            (\current ->
                NodeType.create attrs Fragment.empty node.marks type_
                    |> Result.andThen (\updated -> change updated current)
            )
        |> Result.andThen (when NewlinesToNodes newlinesToNodes)


{-| Puts the content between two positions in an updated node, instead of in the one that it is in.
-}
replaceMarkup : Int -> Int -> Node -> Transform -> Result Error Transform
replaceMarkup start end updated =
    Transform.step
        (ReplaceAround
            { from = start
            , to = end
            , gapFrom = start + 1
            , gapTo = end - 1
            , slice = Slice.closed (Fragment.singleton updated)
            , insert = 1
            , structure = True
            }
        )


{-| The children of the node at a position, each with the position where it starts.
-}
childrenWithPositions : Int -> Node -> List ( Int, Node )
childrenWithPositions pos node =
    List.foldl
        (\child ( start, placed ) -> ( start + Fragment.nodeSize child, ( start, child ) :: placed ))
        ( pos + 1, [] )
        (Fragment.children (Model.content node))
        |> Tuple.second
        |> List.reverse


{-| Puts line break nodes in place of the newlines in a node, which was at the position before the steps from
`mapFrom` on.
-}
newlinesToNodes : Int -> Int -> Node -> Transform -> Result Error Transform
newlinesToNodes mapFrom pos node tr =
    let
        newlinesOf ( start, child ) =
            List.map ((+) start) (Text.newlineOffsets (Model.textOf child))
    in
    case tr.schema.linebreakReplacement of
        Just lineBreak ->
            NodeType.create Nothing Fragment.empty Array.empty lineBreak
                |> Result.andThen
                    (\replacement ->
                        replaceEach mapFrom
                            replacement
                            (List.concatMap newlinesOf (childrenWithPositions pos node))
                            tr
                    )

        Nothing ->
            Ok tr


{-| Puts newlines in place of the line break nodes in a node.
-}
nodesToNewlines : Int -> Int -> Node -> Transform -> Result Error Transform
nodesToNewlines mapFrom pos node tr =
    let
        isLineBreak ( _, child ) =
            Just child.type_.id == Maybe.map .id tr.schema.linebreakReplacement
    in
    Schema.text tr.schema Array.empty "\n"
        |> Result.andThen
            (\replacement ->
                replaceEach mapFrom
                    replacement
                    (List.map Tuple.first (List.filter isLineBreak (childrenWithPositions pos node)))
                    tr
            )


{-| Replaces the content of size one after each position.
-}
replaceEach : Int -> Node -> List Int -> Transform -> Result Error Transform
replaceEach mapFrom replacement positions tr =
    let
        replaceAt pos current =
            let
                start =
                    Transform.mapAfter mapFrom pos current
            in
            Transform.replaceWith start (start + 1) replacement current
    in
    List.foldl (\pos -> Result.andThen (replaceAt pos)) (Ok tr) positions
