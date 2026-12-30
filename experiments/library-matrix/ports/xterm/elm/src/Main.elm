port module Main exposing (main)

{-| Answers each request of the host at once with the result of the program, or with the reason why the
input was rejected.
-}

import Json.Decode as Decode
import Json.Encode as Encode
import Program.Input as Input
import Program.Program as Program
import Program.Result as Result


port request : (Decode.Value -> msg) -> Sub msg


port response : Encode.Value -> Cmd msg


main : Program () () Decode.Value
main =
    Platform.worker
        { init = \_ -> ( (), Cmd.none )
        , update = \value model -> ( model, response (answer value) )
        , subscriptions = \_ -> request identity
        }


answer : Decode.Value -> Encode.Value
answer value =
    case Decode.decodeValue Input.decoder value of
        Ok input ->
            Encode.object [ ( "ok", Result.encode input.detail (Program.run input) ) ]

        Err error ->
            Encode.object [ ( "error", Encode.string (Decode.errorToString error) ) ]
