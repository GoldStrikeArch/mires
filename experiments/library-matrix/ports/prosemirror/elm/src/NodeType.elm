module NodeType exposing
    ( allowedMarks
    , allowsMark
    , allowsMarks
    , checkContent
    , compatibleContent
    , create
    , createChecked
    , validContent
    )

{-| What nodes of a type can hold, and how to make them.
-}

import Array exposing (Array)
import Arrays
import Attributes
import ContentMatch
import Error exposing (Error(..))
import Fragment
import Mark
import Model exposing (Body(..), Fragment, Mark, MarkFilter(..), MarkType, Node, NodeType, Schema)
import Value exposing (Attrs)


{-| Whether some content fits in both types.
-}
compatibleContent : NodeType -> NodeType -> Bool
compatibleContent a b =
    a.id == b.id || ContentMatch.compatible a.contentMatch b.contentMatch


allowsMark : MarkType -> NodeType -> Bool
allowsMark mark type_ =
    case type_.allowedMarks of
        AllMarks ->
            True

        OnlyMarks ranks ->
            Arrays.member mark.rank ranks


allowsMarks : Array Mark -> NodeType -> Bool
allowsMarks marks type_ =
    allowsAllMarks type_ || Arrays.all (\mark -> allowsMark mark.type_ type_) marks


allowsAllMarks : NodeType -> Bool
allowsAllMarks type_ =
    case type_.allowedMarks of
        AllMarks ->
            True

        OnlyMarks _ ->
            False


allowedMarks : Array Mark -> NodeType -> Array Mark
allowedMarks marks type_ =
    Array.filter (\mark -> allowsMark mark.type_ type_) marks


validContent : Schema -> Fragment -> NodeType -> Bool
validContent schema content type_ =
    case ContentMatch.matchFragment schema 0 (Fragment.childCount content) content type_.contentMatch of
        Just match ->
            match.validEnd
                && (allowsAllMarks type_ || Arrays.all (\node -> allowsMarks node.marks type_) content.nodes)

        Nothing ->
            False


checkContent : Schema -> Fragment -> NodeType -> Result Error ()
checkContent schema content type_ =
    if validContent schema content type_ then
        Ok ()

    else
        Err
            (RangeError
                ("Invalid content for node " ++ type_.name ++ ": " ++ String.left 50 (Fragment.toString content))
            )


{-| Makes a node without a check of its content. Without attributes it gets the defaults.
-}
create : Maybe Attrs -> Fragment -> Array Mark -> NodeType -> Result Error Node
create attrs content marks type_ =
    if type_.name == "text" then
        Err (RangeError "NodeType.create can't construct text nodes")

    else
        computeAttrs attrs type_
            |> Result.map (\computed -> { type_ = type_, attrs = computed, marks = Mark.sort marks, body = Children content })


{-| `create` for content that has to be valid.
-}
createChecked : Schema -> Maybe Attrs -> Fragment -> NodeType -> Result Error Node
createChecked schema attrs content type_ =
    checkContent schema content type_
        |> Result.andThen (\_ -> create attrs content Array.empty type_)


computeAttrs : Maybe Attrs -> NodeType -> Result Error Attrs
computeAttrs attrs type_ =
    case ( attrs, type_.defaultAttrs ) of
        ( Nothing, Just defaults ) ->
            Ok defaults

        _ ->
            Attributes.compute type_.name type_.attributes attrs
