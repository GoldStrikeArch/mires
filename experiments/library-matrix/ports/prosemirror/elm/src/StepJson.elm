module StepJson exposing (decode, encode)

{-| The JSON form of steps.
-}

import Arrays
import Dict exposing (Dict)
import Error exposing (Error(..))
import Json exposing (decodeField)
import Json.Decode as Decode
import Json.Encode as Encode
import Mark
import Model exposing (Mark, Schema, Slice)
import Slice
import Step exposing (MarkChange(..), MarkStep, Step(..))
import Value


encode : Step -> Encode.Value
encode step =
    let
        fields =
            case step of
                Replace { from, to, slice, structure } ->
                    ( "from", Encode.int from )
                        :: ( "to", Encode.int to )
                        :: encodeReplacement slice structure

                ReplaceAround { from, to, gapFrom, gapTo, slice, insert, structure } ->
                    ( "from", Encode.int from )
                        :: ( "to", Encode.int to )
                        :: ( "gapFrom", Encode.int gapFrom )
                        :: ( "gapTo", Encode.int gapTo )
                        :: ( "insert", Encode.int insert )
                        :: encodeReplacement slice structure

                ChangeMark { from, to, mark } ->
                    [ ( "mark", Mark.encode mark ), ( "from", Encode.int from ), ( "to", Encode.int to ) ]

                ChangeMarks markSteps ->
                    [ ( "steps", Encode.array (encode << ChangeMark) markSteps ) ]

                ChangeNodeMark { pos, mark } ->
                    [ ( "pos", Encode.int pos ), ( "mark", Mark.encode mark ) ]

                SetAttr { pos, attr, value } ->
                    [ ( "pos", Encode.int pos ), ( "attr", Encode.string attr ), ( "value", Value.encode value ) ]

                SetDocAttr { attr, value } ->
                    [ ( "attr", Encode.string attr ), ( "value", Value.encode value ) ]
    in
    Encode.object (( "stepType", Encode.string (Step.id step) ) :: fields)


encodeReplacement : Slice -> Bool -> List ( String, Encode.Value )
encodeReplacement slice structure =
    (if Slice.size slice > 0 then
        [ ( "slice", Json.encodeSlice slice ) ]

     else
        []
    )
        ++ (if structure then
                [ ( "structure", Encode.bool True ) ]

            else
                []
           )


invalid : String -> Error
invalid owner =
    RangeError ("Invalid input for " ++ owner ++ ".fromJSON")


decode : Schema -> Decode.Value -> Result Error Step
decode schema json =
    case decodeField "stepType" Decode.string json of
        Nothing ->
            Err (invalid "Step")

        Just id ->
            case Dict.get id decoders of
                Just decoder ->
                    decoder schema json

                Nothing ->
                    Err (RangeError ("No step type " ++ id ++ " defined"))


{-| The functions that decode steps, by the ID of the step.
-}
decoders : Dict String (Schema -> Decode.Value -> Result Error Step)
decoders =
    let
        markStep change owner schema json =
            Result.map ChangeMark (decodeMarkStep schema change owner json)
    in
    Dict.fromList
        [ ( "replace", decodeReplace )
        , ( "replaceAround", decodeReplaceAround )
        , ( "addMark", markStep AddMark "AddMarkStep" )
        , ( "removeMark", markStep RemoveMark "RemoveMarkStep" )
        , ( "markSet", decodeMarkSet )
        , ( "addNodeMark", decodeNodeMarkStep AddMark "AddNodeMarkStep" )
        , ( "removeNodeMark", decodeNodeMarkStep RemoveMark "RemoveNodeMarkStep" )
        , ( "attr", decodeAttrStep )
        , ( "docAttr", decodeDocAttrStep )
        ]


decodeReplace : Schema -> Decode.Value -> Result Error Step
decodeReplace schema json =
    Result.map2
        (\( from, to ) slice -> Replace { from = from, to = to, slice = slice, structure = decodeStructure json })
        (decodeRange "ReplaceStep" json)
        (Json.decodeSlice schema (decodeField "slice" Decode.value json))


decodeAttrStep : Schema -> Decode.Value -> Result Error Step
decodeAttrStep _ json =
    Maybe.map2 (\pos attr -> SetAttr { pos = pos, attr = attr, value = decodeValue json })
        (decodeField "pos" Decode.int json)
        (decodeField "attr" Decode.string json)
        |> Result.fromMaybe (invalid "AttrStep")


decodeDocAttrStep : Schema -> Decode.Value -> Result Error Step
decodeDocAttrStep _ json =
    decodeField "attr" Decode.string json
        |> Maybe.map (\attr -> SetDocAttr { attr = attr, value = decodeValue json })
        |> Result.fromMaybe (invalid "DocAttrStep")


decodeRange : String -> Decode.Value -> Result Error ( Int, Int )
decodeRange owner json =
    Maybe.map2 Tuple.pair (decodeField "from" Decode.int json) (decodeField "to" Decode.int json)
        |> Result.fromMaybe (invalid owner)


decodeStructure : Decode.Value -> Bool
decodeStructure json =
    decodeField "structure" Decode.bool json == Just True


decodeValue : Decode.Value -> Value.Value
decodeValue json =
    Maybe.withDefault Value.Null (decodeField "value" Value.decoder json)


decodeReplaceAround : Schema -> Decode.Value -> Result Error Step
decodeReplaceAround schema json =
    let
        owner =
            "ReplaceAroundStep"

        gap =
            Maybe.map3 (\from to insert -> { from = from, to = to, insert = insert })
                (decodeField "gapFrom" Decode.int json)
                (decodeField "gapTo" Decode.int json)
                (decodeField "insert" Decode.int json)
                |> Result.fromMaybe (invalid owner)
    in
    Result.map2 Tuple.pair (decodeRange owner json) gap
        |> Result.andThen
            (\( ( from, to ), { insert } as inner ) ->
                Json.decodeSlice schema (decodeField "slice" Decode.value json)
                    |> Result.map
                        (\slice ->
                            ReplaceAround
                                { from = from
                                , to = to
                                , gapFrom = inner.from
                                , gapTo = inner.to
                                , slice = slice
                                , insert = insert
                                , structure = decodeStructure json
                                }
                        )
            )


decodeMark : Schema -> Decode.Value -> Result Error Mark
decodeMark schema json =
    Json.decodeMark schema (Maybe.withDefault Encode.null (decodeField "mark" Decode.value json))


decodeMarkStep : Schema -> MarkChange -> String -> Decode.Value -> Result Error MarkStep
decodeMarkStep schema change owner json =
    decodeRange owner json
        |> Result.andThen
            (\( from, to ) ->
                Result.map (\mark -> { change = change, from = from, to = to, mark = mark }) (decodeMark schema json)
            )


decodeNodeMarkStep : MarkChange -> String -> Schema -> Decode.Value -> Result Error Step
decodeNodeMarkStep change owner schema json =
    decodeField "pos" Decode.int json
        |> Result.fromMaybe (invalid owner)
        |> Result.andThen
            (\pos ->
                Result.map (\mark -> ChangeNodeMark { change = change, pos = pos, mark = mark }) (decodeMark schema json)
            )


decodeMarkSet : Schema -> Decode.Value -> Result Error Step
decodeMarkSet schema json =
    let
        invalidSet =
            Err (RangeError "Invalid JSON for MarkSetStep")

        decodeOne item =
            case decodeField "stepType" Decode.string item of
                Just "addMark" ->
                    Ok (decodeMarkStep schema AddMark "AddMarkStep" item)

                Just "removeMark" ->
                    Ok (decodeMarkStep schema RemoveMark "RemoveMarkStep" item)

                _ ->
                    invalidSet
    in
    case decodeField "steps" (Decode.array Decode.value) json of
        Just items ->
            Arrays.traverse decodeOne items
                |> Result.andThen (Arrays.traverse identity)
                |> Result.map ChangeMarks

        Nothing ->
            invalidSet
