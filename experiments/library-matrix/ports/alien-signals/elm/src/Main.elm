port module Main exposing (main)

import Json.Decode as D
import Json.Encode as E
import Program


port request : (D.Value -> msg) -> Sub msg


port response : E.Value -> Cmd msg


main : Program () () D.Value
main =
    Platform.worker
        { init = \_ -> ( (), Cmd.none )
        , update = \raw _ -> ( (), response (handle raw) )
        , subscriptions = \_ -> request identity
        }


apply : D.Decoder a -> D.Decoder (a -> b) -> D.Decoder b
apply =
    D.map2 (|>)


int : String -> D.Decoder (Int -> b) -> D.Decoder b
int name =
    apply (D.field name D.int)


input : D.Decoder Program.Input
input =
    D.succeed Program.Input
        |> int "seed"
        |> int "salt"
        |> int "width"
        |> int "layers"
        |> int "scopes"
        |> int "effects"
        |> int "steps"
        |> int "writes"
        |> int "churn"
        |> apply (D.field "detail" D.bool)


handle : D.Value -> E.Value
handle raw =
    case D.decodeValue input raw of
        Ok value ->
            E.object [ ( "ok", E.list (E.list E.int) (Program.run value) ) ]

        Err error ->
            E.object [ ( "error", E.string (D.errorToString error) ) ]
