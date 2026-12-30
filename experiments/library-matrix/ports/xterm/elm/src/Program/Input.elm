module Program.Input exposing (Encoding(..), Input, Operation(..), decoder)

{-| The input as described in CONTRACT.md.
-}

import Json.Decode as Decode exposing (Decoder)


type alias Input =
    { cols : Int
    , rows : Int
    , scrollback : Int
    , reflowCursorLine : Bool
    , encoding : Encoding
    , writes : List String
    , split : Int
    , repeat : Int
    , sizes : List { cols : Int, rows : Int }
    , salt : Int
    , schedule : List Operation
    , bytes : Int
    , chunk : Int
    , resizeEvery : Int
    , detail : Bool
    }


{-| What the characters of a scripted write stand for.
-}
type Encoding
    = Utf8
    | Utf16


type Operation
    = Log
    | Frame
    | Unicode
    | Long
    | Fuzz


decoder : Decoder Input
decoder =
    Decode.succeed Input
        |> field "cols" Decode.int
        |> field "rows" Decode.int
        |> field "scrollback" Decode.int
        |> field "reflowCursorLine" Decode.bool
        |> field "encoding" (oneOf [ ( "utf8", Utf8 ), ( "utf16", Utf16 ) ])
        |> field "writes" (Decode.list Decode.string)
        |> field "split" Decode.int
        |> field "repeat" Decode.int
        |> field "sizes" (Decode.list size)
        |> field "salt" Decode.int
        |> field "schedule"
            (Decode.list
                (oneOf
                    [ ( "log", Log )
                    , ( "frame", Frame )
                    , ( "unicode", Unicode )
                    , ( "long", Long )
                    , ( "fuzz", Fuzz )
                    ]
                )
            )
        |> field "bytes" Decode.int
        |> field "chunk" Decode.int
        |> field "resizeEvery" Decode.int
        |> field "detail" Decode.bool


field : String -> Decoder a -> Decoder (a -> b) -> Decoder b
field name value =
    Decode.map2 (|>) (Decode.field name value)


size : Decoder { cols : Int, rows : Int }
size =
    Decode.map2 (\cols rows -> { cols = cols, rows = rows })
        (Decode.index 0 Decode.int)
        (Decode.index 1 Decode.int)


oneOf : List ( String, a ) -> Decoder a
oneOf options =
    Decode.string
        |> Decode.andThen
            (\name ->
                case List.filter (\( option, _ ) -> option == name) options of
                    ( _, value ) :: _ ->
                        Decode.succeed value

                    [] ->
                        Decode.fail ("unknown name " ++ name)
            )
