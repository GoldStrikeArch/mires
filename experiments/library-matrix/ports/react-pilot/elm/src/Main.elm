port module Main exposing (main)

{-| The React pilot (libraries/react-pilot/reference.mjs). Elm owns the state, the update and the
view model; the JS host (js/index.js) holds the React components that show it.
-}

import Json.Decode as Decode
import Json.Encode as Encode


port request : (Decode.Value -> msg) -> Sub msg


port response : Encode.Value -> Cmd msg


type alias Model =
    { count : Int, clicks : Int, selected : Int }


type Msg
    = Start Int
    | Click
    | Select Int
    | Invalid


main : Program () Model Msg
main =
    Platform.worker
        { init = \_ -> ( { count = 0, clicks = 0, selected = -1 }, Cmd.none )
        , update = update
        , subscriptions = \_ -> request (Decode.decodeValue message >> Result.withDefault Invalid)
        }


message : Decode.Decoder Msg
message =
    Decode.field "type" Decode.string
        |> Decode.andThen
            (\kind ->
                case kind of
                    "start" ->
                        Decode.map Start (Decode.field "count" Decode.int)

                    "click" ->
                        Decode.succeed Click

                    "select" ->
                        Decode.map Select (Decode.field "id" Decode.int)

                    _ ->
                        Decode.fail kind
            )


update : Msg -> Model -> ( Model, Cmd Msg )
update msg model =
    let
        next =
            case msg of
                Start count ->
                    { count = count, clicks = 0, selected = -1 }

                Click ->
                    { model | clicks = model.clicks + 1 }

                Select id ->
                    { model | selected = id }

                Invalid ->
                    model
    in
    ( next, response (view next) )


view : Model -> Encode.Value
view { count, clicks, selected } =
    Encode.object
        [ ( "clicks", Encode.int clicks )
        , ( "title", Encode.string ("clicked " ++ String.fromInt clicks) )
        , ( "height", Encode.string (String.fromInt count ++ "px") )
        , ( "items"
          , List.range 0 (count + clicks - 1)
                |> Encode.list (\id -> Encode.object [ ( "id", Encode.int id ), ( "active", Encode.bool (id == selected) ) ])
          )
        ]
