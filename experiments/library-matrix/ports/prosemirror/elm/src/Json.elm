module Json exposing (decodeField, decodeMark, decodeNode, decodeSlice, encodeNode, encodeSlice)

{-| The JSON form of nodes and slices. The decoders return the library's errors rather than those of
`Json.Decode`, which would say something else than upstream.
-}

import Array exposing (Array)
import Arrays
import Error exposing (Error(..))
import Fragment
import Json.Decode as Decode exposing (Decoder)
import Json.Encode as Encode
import Mark
import Model exposing (Body(..), Fragment, Mark, Node, Schema, Slice)
import Named
import NodeType
import Schema
import Value exposing (Attrs)


encodeNode : Node -> Encode.Value
encodeNode node =
    let
        unless isEmpty name value =
            if isEmpty then
                []

            else
                [ ( name, value () ) ]

        ( contentField, textField ) =
            case node.body of
                Text text ->
                    ( [], [ ( "text", Encode.string text ) ] )

                Children content ->
                    ( unless (content.size == 0) "content" (\_ -> encodeFragment content), [] )
    in
    Encode.object
        (( "type", Encode.string node.type_.name )
            :: unless (Named.isEmpty node.attrs) "attrs" (\_ -> Value.encodeAttrs node.attrs)
            ++ contentField
            ++ unless (Array.isEmpty node.marks) "marks" (\_ -> Encode.array Mark.encode node.marks)
            ++ textField
        )


encodeFragment : Fragment -> Encode.Value
encodeFragment fragment =
    Encode.array encodeNode fragment.nodes


encodeSlice : Slice -> Encode.Value
encodeSlice slice =
    let
        depthField name depth =
            if depth > 0 then
                [ ( name, Encode.int depth ) ]

            else
                []
    in
    if slice.content.size == 0 then
        Encode.null

    else
        Encode.object
            (( "content", encodeFragment slice.content )
                :: depthField "openStart" slice.openStart
                ++ depthField "openEnd" slice.openEnd
            )


decodeField : String -> Decoder a -> Decode.Value -> Maybe a
decodeField name decoder json =
    Result.toMaybe (Decode.decodeValue (Decode.field name decoder) json)


isNull : Decode.Value -> Bool
isNull json =
    Decode.decodeValue (Decode.null True) json == Ok True


{-| Decodes the array in a field, which can be missing.
-}
decodeArray : String -> Error -> (Decode.Value -> Result Error a) -> Decode.Value -> Result Error (Array a)
decodeArray name invalid decode json =
    let
        value =
            Maybe.withDefault Encode.null (decodeField name Decode.value json)
    in
    if isNull value then
        Ok Array.empty
    else
        Decode.decodeValue (Decode.array Decode.value) value
            |> Result.mapError (\_ -> invalid)
            |> Result.andThen (Arrays.traverse decode)


attrsDecoder : Decoder Attrs
attrsDecoder =
    Decode.map Named.fromList (Decode.keyValuePairs Value.decoder)


typeName : Decode.Value -> String
typeName json =
    Maybe.withDefault "undefined" (decodeField "type" Decode.string json)


decodeMark : Schema -> Decode.Value -> Result Error Mark
decodeMark schema json =
    if isNull json then
        Err (RangeError "Invalid input for Mark.fromJSON")

    else
        Schema.mark schema (typeName json) (decodeField "attrs" attrsDecoder json)


decodeNode : Schema -> Decode.Value -> Result Error Node
decodeNode schema json =
    if isNull json then
        Err (RangeError "Invalid input for Node.fromJSON")

    else
        decodeArray "marks" (RangeError "Invalid mark data for Node.fromJSON") (decodeMark schema) json
            |> Result.andThen
                (\marks ->
                    if typeName json == "text" then
                        decodeField "text" Decode.string json
                            |> Result.fromMaybe (RangeError "Invalid text node in JSON")
                            |> Result.andThen (Schema.text schema marks)

                    else
                        Result.map2 Tuple.pair (decodeContent schema json) (Schema.nodeType schema (typeName json))
                            |> Result.andThen
                                (\( content, type_ ) ->
                                    NodeType.create (decodeField "attrs" attrsDecoder json) content marks type_
                                )
                )


decodeContent : Schema -> Decode.Value -> Result Error Fragment
decodeContent schema json =
    decodeArray "content" (RangeError "Invalid input for Fragment.fromJSON") (decodeNode schema) json
        |> Result.map Fragment.fromArray


{-| There is no value for an empty slice.
-}
decodeSlice : Schema -> Maybe Decode.Value -> Result Error Slice
decodeSlice schema maybeJson =
    let
        json =
            Maybe.withDefault Encode.null maybeJson

        depth name =
            case decodeField name Decode.value json of
                Nothing ->
                    Just 0

                Just value ->
                    Result.toMaybe (Decode.decodeValue Decode.int value)
    in
    if isNull json then
        Ok { content = Fragment.empty, openStart = 0, openEnd = 0 }

    else
        case ( depth "openStart", depth "openEnd" ) of
            ( Just openStart, Just openEnd ) ->
                decodeContent schema json
                    |> Result.map (\content -> { content = content, openStart = openStart, openEnd = openEnd })

            _ ->
                Err (RangeError "Invalid input for Slice.fromJSON")
