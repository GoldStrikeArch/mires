module Probes exposing (probe)

{-| Invalid calls, slices and JSON, and the values or messages they end with.
-}

import Array
import Content
import Error exposing (Error)
import Fragment
import Json
import Json.Encode as Encode
import Kit exposing (Kit)
import LineBreaks
import Model exposing (Node)
import Named
import Node
import NodeType
import Replace
import ResolvedPos
import Schema
import Slice
import Step exposing (Step(..))
import StepJson
import Structure
import Transform
import Value exposing (Value(..))


probe : Kit -> Node -> Result Error (List String)
probe kit doc =
    let
        paragraph =
            Schema.text kit.schema Array.empty "a\"b\n😀"
                |> Result.andThen (\text -> Content.node kit kit.paragraph Nothing (Array.fromList [ text ]))
    in
    Result.map4 (probeWith kit doc)
        paragraph
        (Result.andThen (\inner -> Content.node kit kit.blockquote Nothing (Array.fromList [ inner ])) paragraph)
        (Schema.text kit.schema (Array.fromList [ kit.em ]) "x")
        (Schema.text kit.schema Array.empty "y")


probeWith : Kit -> Node -> Node -> Node -> Node -> Node -> List String
probeWith kit doc paragraph quote marked unmarked =
    let
        schema =
            kit.schema

        size =
            (Model.content doc).size

        deep =
            { content = Fragment.singleton quote, openStart = 2, openEnd = 2 }

        node name children =
            outcome Fragment.nodeToString (Schema.node schema name Nothing (Fragment.fromArray (Array.fromList children)))

        create type_ attrs =
            outcome Fragment.nodeToString (NodeType.create attrs Fragment.empty Array.empty type_)

        atStart position =
            outcome String.fromInt (Result.andThen (position 0) (ResolvedPos.resolve doc 0))

        nodeAt pos =
            outcome (Maybe.map Fragment.nodeToString >> Maybe.withDefault "null") (Node.nodeAt pos doc)

        replace slice =
            outcome Fragment.nodeToString (Replace.replace schema 0 0 slice doc)

        transformed run =
            outcome (.doc >> Fragment.nodeToString) (run (Transform.fromDoc schema doc))

        isSameAfterJson =
            Result.map ((==) deep) (Json.decodeSlice schema (Just (Json.encodeSlice deep)))
    in
    [ node "nope" []
    , outcome Fragment.nodeToString (Schema.text schema Array.empty "")
    , create schema.textType Nothing
    , create kit.image Nothing
    , create kit.image (Just (Named.fromList [ ( "src", Number 5 ) ]))
    , create kit.image (Just (Named.fromList [ ( "src", String "/" ), ( "alt", Bool False ) ]))
    , outcome (.type_ >> .name) (Schema.mark schema "comment" (Just Named.empty))
    , node "paragraph" [ paragraph ]
    , node "code_block" [ marked, unmarked ]
    , outcome ResolvedPos.toString (ResolvedPos.resolve doc (size + 1))
    , outcome ResolvedPos.toString (ResolvedPos.resolve doc size)
    , atStart ResolvedPos.before
    , atStart ResolvedPos.after
    , nodeAt (size + 3)
    , replace deep
    , replace { content = Fragment.singleton paragraph, openStart = 0, openEnd = 1 }
    , Slice.toString deep
    , outcome boolToString isSameAfterJson
    , Slice.toString (Slice.maxOpen deep.content)
    , transformed (LineBreaks.setBlockType 0 size kit.blockquote Nothing)
    , transformed (Structure.setNodeMarkup 0 { type_ = kit.table, attrs = Nothing })
    , transformed (Transform.step (Replace { from = 0, to = size, slice = Slice.empty, structure = False }))
    ]
        ++ List.map (Json.decodeNode schema >> outcome Fragment.nodeToString) invalidNodes
        ++ List.map (StepJson.decode schema >> outcome Step.id) invalidSteps


outcome : (a -> String) -> Result Error a -> String
outcome describe result =
    case result of
        Ok value ->
            describe value

        Err error ->
            Error.message error


boolToString : Bool -> String
boolToString value =
    if value then
        "true"

    else
        "false"


typed : String -> List ( String, Encode.Value ) -> Encode.Value
typed name fields =
    Encode.object (( "type", Encode.string name ) :: fields)


invalidNodes : List Encode.Value
invalidNodes =
    let
        x =
            Encode.string "x"

        level value =
            ( "attrs", Encode.object [ ( "level", value ) ] )
    in
    [ Encode.null
    , typed "text" []
    , typed "nope" []
    , typed "paragraph" [ ( "content", x ) ]
    , typed "paragraph" [ ( "marks", x ) ]
    , typed "text" [ ( "text", x ), ( "marks", Encode.list identity [ typed "nope" [] ] ) ]
    , typed "heading" [ level (Encode.string "1") ]
    , typed "heading" [ level (Encode.int 4), ( "content", Encode.list identity [ typed "text" [ ( "text", x ) ] ] ) ]
    ]


invalidSteps : List Encode.Value
invalidSteps =
    let
        step name fields =
            Encode.object (( "stepType", Encode.string name ) :: fields)

        ( one, two ) =
            ( Encode.int 1, Encode.int 2 )
    in
    [ Encode.object []
    , step "nope" []
    , step "replace" [ ( "from", Encode.string "1" ), ( "to", two ) ]
    , step "replaceAround" [ ( "from", one ), ( "to", two ) ]
    , step "addMark" [ ( "from", one ) ]
    , step "attr" [ ( "pos", one ) ]
    , step "markSet" [ ( "steps", Encode.list identity [ step "attr" [] ] ) ]
    ]
