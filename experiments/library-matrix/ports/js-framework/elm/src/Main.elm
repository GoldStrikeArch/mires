port module Main exposing (main)

{-| The store of js-framework-benchmark's keyed `react-hooks` entry
(libraries/js-framework/reference.mjs): generator, word lists, rows and reducer. The JS host
(js/index.js) holds the React components.
-}

import Array exposing (Array)
import Bitwise
import Json.Decode as Decode
import Json.Encode as Encode


port action : (Decode.Value -> msg) -> Sub msg


port pick : (Int -> msg) -> Sub msg


port table : Encode.Value -> Cmd msg


port picked : Int -> Cmd msg


{-| `value` is the row as React sees it, encoded once when the row is made. Sending the same value
again is what keeps an unchanged row identical for the memo comparison.
-}
type alias Row =
    { id : Int, label : String, value : Encode.Value }


type alias Model =
    { data : Array Row
    , selected : Int
    , rows : Int
    , nextId : Int
    , seed : Int
    , pickSeed : Int
    }


type Msg
    = Start Int Int Int
    | Run
    | RunLots
    | Add
    | Update
    | Clear
    | SwapRows
    | Remove Int
    | Select Int
    | Pick Int
    | Invalid


main : Program () Model Msg
main =
    Platform.worker
        { init = \_ -> ( Model Array.empty 0 1000 1 0 0, Cmd.none )
        , update = update
        , subscriptions =
            \_ -> Sub.batch [ action (Decode.decodeValue message >> Result.withDefault Invalid), pick Pick ]
        }


message : Decode.Decoder Msg
message =
    Decode.field "type" Decode.string
        |> Decode.andThen
            (\kind ->
                case kind of
                    "START" ->
                        Decode.map3 Start
                            (Decode.field "seed" Decode.int)
                            (Decode.field "salt" Decode.int)
                            (Decode.field "rows" Decode.int)

                    "RUN" ->
                        Decode.succeed Run

                    "RUN_LOTS" ->
                        Decode.succeed RunLots

                    "ADD" ->
                        Decode.succeed Add

                    "UPDATE" ->
                        Decode.succeed Update

                    "CLEAR" ->
                        Decode.succeed Clear

                    "SWAP_ROWS" ->
                        Decode.succeed SwapRows

                    "REMOVE" ->
                        Decode.map Remove (Decode.field "id" Decode.int)

                    "SELECT" ->
                        Decode.map Select (Decode.field "id" Decode.int)

                    _ ->
                        Decode.fail kind
            )


update : Msg -> Model -> ( Model, Cmd Msg )
update msg model =
    case msg of
        Start seed salt rows ->
            show (Model Array.empty 0 rows (1 + salt) (seed + salt) seed)

        Run ->
            show (create model.rows Array.empty 0 model)

        RunLots ->
            show (create (model.rows * 10) Array.empty 0 model)

        Add ->
            show (create model.rows model.data model.selected model)

        Update ->
            show { model | data = Array.indexedMap exclaim model.data }

        Clear ->
            show { model | data = Array.empty, selected = 0 }

        SwapRows ->
            show { model | data = swap 1 (model.rows - 2) model.data }

        Remove id ->
            show { model | data = Array.filter (\row -> row.id - id /= 0) model.data }

        Select id ->
            show { model | selected = id }

        Pick count ->
            let
                state =
                    advance model.pickSeed
            in
            ( { model | pickSeed = state }, picked (floor (output state * toFloat count)) )

        Invalid ->
            ( model, Cmd.none )


show : Model -> ( Model, Cmd Msg )
show model =
    ( model
    , table
        (Encode.object
            [ ( "data", Encode.array .value model.data )
            , ( "selected", Encode.int model.selected )
            ]
        )
    )



-- ROWS


makeRow : Int -> String -> Row
makeRow id label =
    { id = id
    , label = label
    , value = Encode.object [ ( "id", Encode.int id ), ( "label", Encode.string label ) ]
    }


{-| Replace the rows by `kept` followed by `count` new ones.
-}
create : Int -> Array Row -> Int -> Model -> Model
create count kept selected model =
    createHelp count kept selected model model.nextId model.seed []


createHelp : Int -> Array Row -> Int -> Model -> Int -> Int -> List Row -> Model
createHelp count kept selected model id seed made =
    if count <= 0 then
        { data = Array.append kept (Array.fromList (List.reverse made))
        , selected = selected
        , rows = model.rows
        , nextId = id
        , seed = seed
        , pickSeed = model.pickSeed
        }

    else
        let
            first =
                advance seed

            second =
                advance first

            third =
                advance second
        in
        createHelp (count - 1)
            kept
            selected
            model
            (id + 1)
            third
            (makeRow id (word first adjectives ++ " " ++ word second colours ++ " " ++ word third nouns) :: made)


exclaim : Int -> Row -> Row
exclaim index row =
    if remainderBy 10 index == 0 then
        makeRow row.id (row.label ++ " !!!")

    else
        row


swap : Int -> Int -> Array Row -> Array Row
swap i j data =
    if Array.length data - j > 0 then
        case ( Array.get i data, Array.get j data ) of
            ( Just a, Just b ) ->
                data |> Array.set i b |> Array.set j a

            _ ->
                data

    else
        data



-- GENERATOR (mulberry32: a state step, then an output function of the state)


advance : Int -> Int
advance state =
    Bitwise.or 0 (state + 0x6D2B79F5)


output : Int -> Float
output state =
    let
        s =
            imul (Bitwise.xor state (Bitwise.shiftRightZfBy 15 state)) (Bitwise.or 1 state)

        t =
            Bitwise.xor s (s + imul (Bitwise.xor s (Bitwise.shiftRightZfBy 7 s)) (Bitwise.or 61 s))
    in
    toFloat (Bitwise.shiftRightZfBy 0 (Bitwise.xor t (Bitwise.shiftRightZfBy 14 t))) / 4294967296


{-| Math.imul in two 16-bit halves.
-}
imul : Int -> Int -> Int
imul a b =
    Bitwise.or 0
        (Bitwise.and 0xFFFF a
            * Bitwise.and 0xFFFF b
            + Bitwise.shiftLeftBy 16 (Bitwise.shiftRightZfBy 16 a * Bitwise.and 0xFFFF b + Bitwise.and 0xFFFF a * Bitwise.shiftRightZfBy 16 b)
        )


word : Int -> Array String -> String
word state words =
    Array.get (remainderBy (Array.length words) (round (output state * 1000))) words
        |> Maybe.withDefault ""


adjectives : Array String
adjectives =
    Array.fromList
        [ "pretty", "large", "big", "small", "tall", "short", "long", "handsome", "plain", "quaint", "clean", "elegant", "easy", "angry", "crazy", "helpful", "mushy", "odd", "unsightly", "adorable", "important", "inexpensive", "cheap", "expensive", "fancy" ]


colours : Array String
colours =
    Array.fromList [ "red", "yellow", "blue", "green", "pink", "brown", "purple", "brown", "white", "black", "orange" ]


nouns : Array String
nouns =
    Array.fromList [ "table", "chair", "house", "bbq", "desk", "car", "pony", "cookie", "sandwich", "burger", "pizza", "mouse", "keyboard" ]
