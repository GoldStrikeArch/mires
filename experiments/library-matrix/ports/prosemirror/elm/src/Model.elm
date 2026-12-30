module Model exposing
    ( Attribute
    , Body(..)
    , ContentMatch
    , Edge
    , Fragment
    , Mark
    , MarkFilter(..)
    , MarkType
    , Node
    , NodeType
    , NodeTypes
    , Schema
    , Slice
    , content
    , isAtom
    , isInline
    , isLeaf
    , isText
    , isTextblock
    , keepsNewlines
    , nodeTypeNamed
    , textOf
    )

{-| The types of documents and schemas, and what can be read off them.

Types, marks and the states of content matches refer to each other in circles, which Elm data cannot
hold. They refer to each other by number instead, and `Schema` has the tables to look them up in.

-}

import Array exposing (Array)
import Dict exposing (Dict)
import Named exposing (Named)
import Spec exposing (MarkSpec, NodeSpec, Whitespace(..))
import Value exposing (Attrs, Value)


type alias Node =
    { type_ : NodeType, attrs : Attrs, marks : Array Mark, body : Body }


type Body
    = Text String
    | Children Fragment


{-| The list of a node's children. `size` counts the positions in it.
-}
type alias Fragment =
    { nodes : Array Node, size : Int }


{-| A piece cut out of a document. The nodes on its edges are open to the given depths.
-}
type alias Slice =
    { content : Fragment, openStart : Int, openEnd : Int }


type alias Mark =
    { type_ : MarkType, attrs : Attrs }


type alias Attribute =
    { default : Maybe Value, validate : Array String }


type alias NodeType =
    { id : Int
    , name : String
    , spec : NodeSpec
    , attributes : Named Attribute
    , defaultAttrs : Maybe Attrs -- Nothing when an attribute is required.
    , groups : Array String
    , contentMatch : ContentMatch
    , inlineContent : Bool
    , allowedMarks : MarkFilter
    }


type alias MarkType =
    { rank : Int -- The position in the schema, which marks in a set are sorted by.
    , name : String
    , spec : MarkSpec
    , attributes : Named Attribute
    , defaultAttrs : Maybe Attrs
    , excluded : Array Int -- The ranks of the excluded types.
    }


type MarkFilter
    = AllMarks
    | OnlyMarks (Array Int)


{-| A state of the automaton that a content expression compiles to. Number 0 is the state of all types
without content.
-}
type alias ContentMatch =
    { id : Int, validEnd : Bool, edges : Array Edge }


{-| A node of the type `accepts` leads to the state `next`.
-}
type alias Edge =
    { accepts : Int, next : Int }


{-| The node types by number, and their numbers by name.
-}
type alias NodeTypes =
    { list : Array NodeType, ids : Dict String Int }


nodeTypeNamed : String -> NodeTypes -> Maybe NodeType
nodeTypeNamed name types =
    Dict.get name types.ids |> Maybe.andThen (\id -> Array.get id types.list)


type alias Schema =
    { nodeTypes : NodeTypes
    , markTypes : Named MarkType
    , matches : Array ContentMatch
    , textType : NodeType
    , linebreakReplacement : Maybe NodeType -- The inline leaf that stands for a line break in nodes that do not keep newlines.
    }


isText : Node -> Bool
isText node =
    case node.body of
        Text _ ->
            True

        Children _ ->
            False


textOf : Node -> String
textOf node =
    case node.body of
        Text text ->
            text

        Children _ ->
            ""


content : Node -> Fragment
content node =
    case node.body of
        Children fragment ->
            fragment

        Text _ ->
            { nodes = Array.empty, size = 0 }


isInline : NodeType -> Bool
isInline type_ =
    type_.spec.inline


isTextblock : NodeType -> Bool
isTextblock type_ =
    type_.inlineContent && not type_.spec.inline


isLeaf : NodeType -> Bool
isLeaf type_ =
    type_.contentMatch.id == 0


isAtom : NodeType -> Bool
isAtom type_ =
    type_.spec.atom || isLeaf type_


{-| Whether line breaks are content.
-}
keepsNewlines : NodeType -> Bool
keepsNewlines type_ =
    case type_.spec.whitespace of
        Just whitespace ->
            whitespace == Pre

        Nothing ->
            type_.spec.code
