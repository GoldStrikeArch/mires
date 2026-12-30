module Kit exposing (Kit, build, comment, link)

{-| The basic schema with lists and tables, and its types by name.
-}

import Error exposing (Error)
import Model exposing (Mark, NodeType, Schema)
import Named exposing (Named)
import Schema
import Spec exposing (AttributeSpec, MarkSpec, NodeSpec)
import Value exposing (Value(..))


{-| A block node type.
-}
block : String -> String -> NodeSpec
block name content =
    let
        spec =
            Spec.node name
    in
    { spec | content = content, group = "block" }


inline : String -> NodeSpec
inline name =
    let
        spec =
            Spec.node name
    in
    { spec | inline = True, group = "inline" }


part : String -> String -> NodeSpec
part name content =
    let
        spec =
            Spec.node name
    in
    { spec | content = content }


defining : NodeSpec -> NodeSpec
defining spec =
    { spec | definingAsContext = True, definingForContent = True }


isolating : NodeSpec -> NodeSpec
isolating spec =
    { spec | isolating = True }


withAttrs : List ( String, AttributeSpec ) -> { spec | attrs : Named AttributeSpec } -> { spec | attrs : Named AttributeSpec }
withAttrs attrs spec =
    { spec | attrs = Named.fromList attrs }


nodeSpecs : List NodeSpec
nodeSpecs =
    let
        codeBlock =
            defining (block "code_block" "text*")

        hardBreak =
            inline "hard_break"
    in
    [ part "doc" "block+" |> withAttrs [ Spec.optional "version" (Number 0) [ "number" ] ]
    , block "paragraph" "inline*"
    , defining (block "blockquote" "block+")
    , block "horizontal_rule" ""
    , defining (block "heading" "(text | image)*") |> withAttrs [ Spec.optional "level" (Number 1) [ "number" ] ]
    , { codeBlock | marks = Just "", code = True }
    , inline "text"
    , inline "image"
        |> withAttrs [ Spec.required "src" [ "string" ], Spec.optional "alt" Null [ "string", "null" ] ]
    , { hardBreak | linebreakReplacement = True }
    , block "ordered_list" "list_item+" |> withAttrs [ Spec.optional "order" (Number 1) [ "number" ] ]
    , block "bullet_list" "list_item+"
    , defining (part "list_item" "paragraph block*")
    , isolating (block "table" "table_row+")
    , part "table_row" "table_cell{2,3}"
    , isolating (part "table_cell" "block+")
    ]


markSpecs : List MarkSpec
markSpecs =
    let
        linkSpec =
            Spec.mark "link"

        format name =
            let
                spec =
                    Spec.mark name
            in
            { spec | group = "format" }

        codeSpec =
            Spec.mark "code"

        commentSpec =
            Spec.mark "comment"
    in
    [ { linkSpec | inclusive = False }
        |> withAttrs [ Spec.required "href" [ "string" ], Spec.optional "title" Null [ "string", "null" ] ]
    , format "em"
    , format "strong"
    , { codeSpec | excludes = Just "code format" }
    , { commentSpec | excludes = Just "", inclusive = False } |> withAttrs [ Spec.required "id" [ "number" ] ]
    ]


type alias Kit =
    { schema : Schema
    , doc : NodeType
    , paragraph : NodeType
    , blockquote : NodeType
    , horizontalRule : NodeType
    , heading : NodeType
    , codeBlock : NodeType
    , image : NodeType
    , hardBreak : NodeType
    , orderedList : NodeType
    , bulletList : NodeType
    , listItem : NodeType
    , table : NodeType
    , tableRow : NodeType
    , tableCell : NodeType
    , em : Mark
    , strong : Mark
    , code : Mark
    }


build : Result Error Kit
build =
    Result.andThen fromSchema (Schema.build nodeSpecs markSpecs)


fromSchema : Schema -> Result Error Kit
fromSchema schema =
    let
        with =
            Result.map2 (|>)

        node name =
            with (Schema.nodeType schema name)

        mark name =
            with (Schema.mark schema name Nothing)
    in
    Ok (Kit schema)
        |> node "doc"
        |> node "paragraph"
        |> node "blockquote"
        |> node "horizontal_rule"
        |> node "heading"
        |> node "code_block"
        |> node "image"
        |> node "hard_break"
        |> node "ordered_list"
        |> node "bullet_list"
        |> node "list_item"
        |> node "table"
        |> node "table_row"
        |> node "table_cell"
        |> mark "em"
        |> mark "strong"
        |> mark "code"


link : Kit -> Int -> Result Error Mark
link kit n =
    Schema.mark kit.schema "link" (Just (Named.fromList [ ( "href", String ("/" ++ String.fromInt (modBy 7 n)) ) ]))


comment : Kit -> Int -> Result Error Mark
comment kit n =
    Schema.mark kit.schema "comment" (Just (Named.fromList [ ( "id", Number (modBy 5 n) ) ]))
