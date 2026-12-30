module Schema exposing (build, mark, node, nodeType, text)

{-| Schemas are made from the specs of their types.
-}

import Array exposing (Array)
import Arrays
import Attributes
import Compiler
import Dict exposing (Dict)
import Error exposing (Error(..))
import Mark
import Model exposing (Body(..), ContentMatch, Fragment, Mark, MarkFilter(..), MarkType, Node, NodeType, NodeTypes, Schema)
import Named exposing (Named)
import NodeType
import Spec exposing (MarkSpec, NodeSpec)
import Value exposing (Attrs)


build : List NodeSpec -> List MarkSpec -> Result Error Schema
build nodeSpecs markSpecs =
    let
        nodeTypes =
            { list = Array.fromList (List.indexedMap declareNodeType nodeSpecs)
            , ids = Dict.fromList (List.indexedMap (\id spec -> ( spec.name, id )) nodeSpecs)
            }

        markTypes =
            Named.fromList (List.indexedMap (\rank spec -> ( spec.name, declareMarkType rank spec )) markSpecs)
    in
    Result.map2 Tuple.pair (resolveExcluded markTypes) (compileAll nodeTypes)
        |> Result.andThen
            (\( marks, automata ) ->
                Arrays.traverse (finishNodeType nodeTypes marks automata) nodeTypes.list
                    |> Result.andThen (\types -> assemble marks automata.matches { nodeTypes | list = types })
            )


assemble : Named MarkType -> Array ContentMatch -> NodeTypes -> Result Error Schema
assemble markTypes matches types =
    case Model.nodeTypeNamed "text" types of
        Just textType ->
            Ok
                { nodeTypes = types
                , markTypes = markTypes
                , matches = matches
                , textType = textType
                , linebreakReplacement = Arrays.find (\type_ -> type_.spec.linebreakReplacement) types.list
                }

        Nothing ->
            Err (RangeError "Every schema needs a 'text' type")


declareNodeType : Int -> NodeSpec -> NodeType
declareNodeType id spec =
    let
        attributes =
            Attributes.fromSpecs spec.attrs
    in
    { id = id
    , name = spec.name
    , spec = { spec | inline = spec.inline || spec.name == "text" }
    , attributes = attributes
    , defaultAttrs = Attributes.defaults attributes
    , groups = Array.fromList (String.words spec.group)
    , contentMatch = Compiler.emptyMatch
    , inlineContent = False
    , allowedMarks = OnlyMarks Array.empty
    }


declareMarkType : Int -> MarkSpec -> MarkType
declareMarkType rank spec =
    let
        attributes =
            Attributes.fromSpecs spec.attrs
    in
    { rank = rank
    , name = spec.name
    , spec = spec
    , attributes = attributes
    , defaultAttrs = Attributes.defaults attributes
    , excluded = Array.fromList [ rank ]
    }


resolveExcluded : Named MarkType -> Result Error (Named MarkType)
resolveExcluded types =
    let
        excludedBy type_ =
            case type_.spec.excludes of
                Nothing ->
                    Ok type_.excluded

                Just "" ->
                    Ok Array.empty

                Just names ->
                    gatherMarks types names

        resolve name type_ =
            Result.andThen
                (\resolved ->
                    Result.map (\excluded -> Named.set name { type_ | excluded = excluded } resolved) (excludedBy type_)
                )
    in
    Named.foldl resolve (Ok types) types


{-| Resolves the names of marks and groups, or `_` for all.
-}
gatherMarks : Named MarkType -> String -> Result Error (Array Int)
gatherMarks types names =
    let
        addMatch name _ type_ found =
            if name == "_" || List.member name (String.words type_.spec.group) then
                Array.push type_.rank found

            else
                found

        gather name found =
            case Named.get name types of
                Just type_ ->
                    Ok (Array.push type_.rank found)

                Nothing ->
                    let
                        withGroup =
                            Named.foldl (addMatch name) found types
                    in
                    if Array.length withGroup == Array.length found then
                        Err (RangeError ("Unknown mark type: '" ++ name ++ "'"))

                    else
                        Ok withGroup
    in
    Arrays.foldResult gather Array.empty (Array.fromList (String.split " " names))


{-| The table of matches, and the number of the first state of each expression.
-}
type alias Automata =
    { matches : Array ContentMatch, starts : Dict String Int }


{-| Types with the same content expression share its automaton.
-}
compileAll : NodeTypes -> Result Error Automata
compileAll types =
    let
        add type_ automata =
            if Dict.member type_.spec.content automata.starts then
                Ok automata

            else
                Compiler.compile types type_.spec.content automata.matches
                    |> Result.map
                        (\( start, matches ) ->
                            { matches = matches
                            , starts = Dict.insert type_.spec.content start automata.starts
                            }
                        )
    in
    Arrays.foldResult add { matches = Array.fromList [ Compiler.emptyMatch ], starts = Dict.empty } types.list


finishNodeType : NodeTypes -> Named MarkType -> Automata -> NodeType -> Result Error NodeType
finishNodeType types markTypes automata type_ =
    let
        match =
            Dict.get type_.spec.content automata.starts
                |> Maybe.andThen (\start -> Array.get start automata.matches)
                |> Maybe.withDefault Compiler.emptyMatch

        inlineContent =
            Array.get 0 match.edges
                |> Maybe.andThen (\edge -> Array.get edge.accepts types.list)
                |> Maybe.map Model.isInline
                |> Maybe.withDefault False

        allowedMarks =
            case type_.spec.marks of
                Just "_" ->
                    Ok AllMarks

                Just "" ->
                    Ok (OnlyMarks Array.empty)

                Just names ->
                    Result.map OnlyMarks (gatherMarks markTypes names)

                Nothing ->
                    if inlineContent then
                        Ok AllMarks

                    else
                        Ok (OnlyMarks Array.empty)
    in
    Result.map
        (\allowed -> { type_ | contentMatch = match, inlineContent = inlineContent, allowedMarks = allowed })
        allowedMarks


nodeType : Schema -> String -> Result Error NodeType
nodeType schema name =
    Model.nodeTypeNamed name schema.nodeTypes
        |> Result.fromMaybe (RangeError ("Unknown node type: " ++ name))


{-| Makes a mark. Without attributes it gets the defaults.
-}
mark : Schema -> String -> Maybe Attrs -> Result Error Mark
mark schema name attrs =
    Named.get name schema.markTypes
        |> Result.fromMaybe (RangeError ("There is no mark type " ++ name ++ " in this schema"))
        |> Result.andThen (Mark.create attrs)


{-| Makes a node with valid content.
-}
node : Schema -> String -> Maybe Attrs -> Fragment -> Result Error Node
node schema name attrs content =
    nodeType schema name
        |> Result.andThen (NodeType.createChecked schema attrs content)


text : Schema -> Array Mark -> String -> Result Error Node
text schema marks string =
    if string == "" then
        Err (RangeError "Empty text nodes are not allowed")

    else
        Ok
            { type_ = schema.textType
            , attrs = Maybe.withDefault Named.empty schema.textType.defaultAttrs
            , marks = Mark.sort marks
            , body = Text string
            }
