port module Main exposing (main)

{-| The boundary with the JS host: an input comes in through the request port, and its output goes out through
the response port.
-}

import Element exposing (Element, Kind(..), StrokeStyle(..))
import Json.Decode as Decode exposing (Decoder)
import Json.Encode as Encode
import Program exposing (Input, Output)


port request : (Decode.Value -> msg) -> Sub msg


port response : Encode.Value -> Cmd msg


main : Program () () Decode.Value
main =
    Platform.worker
        { init = \_ -> ( (), Cmd.none )
        , update = \value model -> ( model, response (handle value) )
        , subscriptions = \_ -> request identity
        }


handle : Decode.Value -> Encode.Value
handle value =
    case Decode.decodeValue inputDecoder value of
        Ok input ->
            Encode.object [ ( "ok", encodeOutput input.detail (Program.run input) ) ]

        Err error ->
            Encode.object [ ( "error", Encode.string (Decode.errorToString error) ) ]


inputDecoder : Decoder Input
inputDecoder =
    let
        required name decoder =
            Decode.map2 (|>) (Decode.field name decoder)
    in
    Decode.succeed Input
        |> required "seed" Decode.int
        |> required "shapes" Decode.int
        |> required "steps" Decode.int
        |> required "spread" Decode.float
        |> required "marquee" Decode.float
        |> required "moves" Decode.int
        |> required "prefix" Decode.string
        |> required "weights" (Decode.list Decode.int)
        |> Decode.map2 (|>) (Decode.oneOf [ Decode.field "detail" Decode.bool, Decode.succeed False ])


encodeOutput : Bool -> Output -> Encode.Value
encodeOutput detail { counts, hashes, hash, visible, bounds, history, elements, selection } =
    let
        summary =
            [ ( "counts", Encode.list Encode.int counts )
            , ( "hashes", Encode.list Encode.int hashes )
            , ( "hash", Encode.int hash )
            , ( "visible", Encode.int visible )
            , ( "bounds", Encode.list Encode.float [ bounds.minX, bounds.minY, bounds.maxX, bounds.maxY ] )
            , ( "history", Encode.list Encode.int [ Tuple.first history, Tuple.second history ] )
            ]
    in
    if detail then
        Encode.object
            (summary
                ++ [ ( "elements", Encode.list encodeElement elements )
                   , ( "selection", Encode.list Encode.string selection )
                   ]
            )

    else
        Encode.object summary


encodeElement : Element -> Encode.Value
encodeElement element =
    Encode.object
        [ ( "id", Encode.string element.id )
        , ( "type", Encode.string (kindName element.kind) )
        , ( "x", Encode.float element.x )
        , ( "y", Encode.float element.y )
        , ( "width", Encode.float element.width )
        , ( "height", Encode.float element.height )
        , ( "angle", Encode.float element.angle )
        , ( "strokeColor", Encode.string element.strokeColor )
        , ( "backgroundColor", Encode.string element.backgroundColor )
        , ( "fillStyle", Encode.string element.fillStyle )
        , ( "strokeWidth", Encode.int element.strokeWidth )
        , ( "strokeStyle", Encode.string (strokeStyleName element.strokeStyle) )
        , ( "roughness", Encode.int element.roughness )
        , ( "opacity", Encode.int element.opacity )
        , ( "groupIds", Encode.list Encode.string element.groupIds )
        , ( "index", Encode.string (Maybe.withDefault "" element.index) )
        , ( "seed", Encode.int element.seed )
        , ( "version", Encode.int element.version )
        , ( "versionNonce", Encode.int element.versionNonce )
        , ( "roundness", Encode.int (Element.roundnessCode element.roundness) )
        , ( "isDeleted", Encode.bool element.isDeleted )
        , ( "points", Encode.list (\{ x, y } -> Encode.list Encode.float [ x, y ]) element.points )
        ]


kindName : Kind -> String
kindName kind =
    case kind of
        Rectangle ->
            "rectangle"

        Diamond ->
            "diamond"

        Ellipse ->
            "ellipse"

        Line ->
            "line"

        Arrow ->
            "arrow"

        Freedraw ->
            "freedraw"

        Marquee ->
            "selection"


strokeStyleName : StrokeStyle -> String
strokeStyleName strokeStyle =
    case strokeStyle of
        Solid ->
            "solid"

        Dashed ->
            "dashed"

        Dotted ->
            "dotted"
