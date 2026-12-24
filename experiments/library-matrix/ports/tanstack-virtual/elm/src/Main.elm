port module Main exposing (main)

{-| The virtualizer and the seeded user of libraries/tanstack-virtual/reference.mjs. The JS host
(js/index.js) holds the hook, the component and the DOM.
-}

import Array exposing (Array)
import Json.Decode as Decode
import Json.Encode as Encode
import Measurements exposing (VirtualItem)
import Random
import Virtualizer exposing (Align(..), Notify(..), OffsetForIndex(..), Virtualizer)


port request : (Decode.Value -> msg) -> Sub msg


port reply : Encode.Value -> Cmd msg


type alias Model =
    { virtualizer : Virtualizer
    , sizes : Array Float
    , chunk : Int
    , height : Float
    , overscan : Int
    , random : Int
    , op : Int
    , rows : Int
    , hash : Int
    , rendered : Int

    -- The offset of a row whose target waits for the element's scroll range.
    , toOffset : Float -> Float
    }


type alias Input =
    { seed : Int, salt : Int, count : Int, chunk : Int, grows : Int, height : Float, overscan : Int }


type Msg
    = Begin Input
    | Make Int
    | Render Int
    | Attach Bool Float
    | ObserveRect Float Float
    | WriteOffset
    | Attached Float Float
    | Cleanup
    | WillUpdate
    | ResetOffset Float
    | ScrollEvent Float (Maybe Float) Bool
    | ResizeItem Int Float
    | Measure
    | Choose
    | ScrollRange Float
    | Look
    | Report
    | Done
    | Invalid


main : Program () Model Msg
main =
    Platform.worker
        { init = \_ -> ( start (Input 0 0 0 0 0 0 0), Cmd.none )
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
                        Decode.map Begin
                            (Decode.map7 Input
                                (Decode.field "seed" Decode.int)
                                (Decode.field "salt" Decode.int)
                                (Decode.field "count" Decode.int)
                                (Decode.field "chunk" Decode.int)
                                (Decode.field "grows" Decode.int)
                                (Decode.field "height" Decode.float)
                                (Decode.field "overscan" Decode.int)
                            )

                    "make" ->
                        Decode.map Make (Decode.field "count" Decode.int)

                    "render" ->
                        Decode.map Render (Decode.field "count" Decode.int)

                    "attach" ->
                        Decode.map2 Attach (Decode.field "again" Decode.bool) (Decode.field "scrollTop" Decode.float)

                    "observeRect" ->
                        Decode.map2 ObserveRect (Decode.field "width" Decode.float) (Decode.field "height" Decode.float)

                    "writeOffset" ->
                        Decode.succeed WriteOffset

                    "attached" ->
                        Decode.map2 Attached (Decode.field "scrollTop" Decode.float) (Decode.field "elementMax" Decode.float)

                    "cleanup" ->
                        Decode.succeed Cleanup

                    "willUpdate" ->
                        Decode.succeed WillUpdate

                    "resetOffset" ->
                        Decode.map ResetOffset (Decode.field "elementMax" Decode.float)

                    "scroll" ->
                        Decode.map3 ScrollEvent
                            (Decode.field "scrollTop" Decode.float)
                            (Decode.field "elementMax" (Decode.nullable Decode.float))
                            (Decode.field "isScrolling" Decode.bool)

                    "resizeItem" ->
                        Decode.map2 ResizeItem (Decode.field "index" Decode.int) (Decode.field "size" Decode.float)

                    "measure" ->
                        Decode.succeed Measure

                    "choose" ->
                        Decode.succeed Choose

                    "scrollRange" ->
                        Decode.map ScrollRange (Decode.field "elementMax" Decode.float)

                    "look" ->
                        Decode.succeed Look

                    "report" ->
                        Decode.succeed Report

                    "done" ->
                        Decode.succeed Done

                    _ ->
                        Decode.fail kind
            )


start : Input -> Model
start input =
    { virtualizer = Virtualizer.virtualizer (config input.count input.overscan Array.empty)
    , sizes = Array.fromList (contentSizes (input.count + input.chunk * input.grows) (input.seed + input.salt) [])
    , chunk = input.chunk
    , height = input.height
    , overscan = input.overscan
    , random = input.seed
    , op = 0
    , rows = input.count
    , hash = 0
    , rendered = 0
    , toOffset = identity
    }


contentSizes : Int -> Int -> List Float -> List Float
contentSizes count state sizes =
    if count <= 0 then
        List.reverse sizes

    else
        let
            next =
                Random.advance state
        in
        contentSizes (count - 1) next (24 + toFloat (Random.int 57 next) :: sizes)


{-| The options of the component, made again on every render.
-}
config : Int -> Int -> Array Float -> Virtualizer.Config
config count overscan sizes =
    { count = count
    , estimateSize = \index -> Maybe.withDefault 0 (Array.get index sizes)
    , overscan = Just overscan
    , initialOffset = Nothing
    , shouldAdjustScrollPositionOnItemSizeChange = Just keepScroll
    }


keepScroll : VirtualItem -> Float -> Bool
keepScroll _ _ =
    False


update : Msg -> Model -> ( Model, Cmd Msg )
update msg model =
    case msg of
        Begin input ->
            ( start input, reply Encode.null )

        Make count ->
            answer Encode.null { model | virtualizer = Virtualizer.virtualizer (config count model.overscan model.sizes) }

        Render count ->
            let
                ( totalSize, sized ) =
                    Virtualizer.getTotalSize (Virtualizer.setOptions (config count model.overscan model.sizes) model.virtualizer)

                ( items, virtualizer ) =
                    Virtualizer.getVirtualItems sized
            in
            answer
                (Encode.object [ ( "totalSize", Encode.float totalSize ), ( "items", Encode.list encodeItem items ) ])
                { model | virtualizer = virtualizer }

        Attach again scrollTop ->
            answer Encode.null { model | virtualizer = Virtualizer.attach again scrollTop model.virtualizer }

        ObserveRect width height ->
            notify model (Virtualizer.observeRect { width = width, height = height } model.virtualizer)

        WriteOffset ->
            let
                ( offset, virtualizer ) =
                    Virtualizer.writeOffset model.virtualizer
            in
            answer (Encode.float offset) { model | virtualizer = virtualizer }

        Attached scrollTop elementMax ->
            notify model (Virtualizer.attached scrollTop elementMax model.virtualizer)

        Cleanup ->
            answer Encode.null { model | virtualizer = Virtualizer.cleanup model.virtualizer }

        WillUpdate ->
            let
                ( needed, virtualizer ) =
                    Virtualizer.needsScrollRange model.virtualizer
            in
            answer (Encode.bool needed) { model | virtualizer = virtualizer }

        ResetOffset elementMax ->
            notify model (Virtualizer.resetUnscrollableOffset elementMax model.virtualizer)

        ScrollEvent scrollTop elementMax isScrolling ->
            notify model (Virtualizer.onElementOffset scrollTop elementMax isScrolling model.virtualizer)

        ResizeItem index size ->
            case Virtualizer.resizeItem index size model.virtualizer of
                Just result ->
                    notify model result

                Nothing ->
                    ( model, Cmd.none )

        Measure ->
            notify model (Virtualizer.measure model.virtualizer)

        Choose ->
            choose model

        ScrollRange elementMax ->
            scrollTo (toFloat (floor (model.toOffset elementMax))) model

        Look ->
            answer Encode.null (look model)

        Report ->
            report model

        Done ->
            answer (Encode.list Encode.int [ model.rendered, model.hash ]) model

        Invalid ->
            ( model, Cmd.none )


answer : Encode.Value -> Model -> ( Model, Cmd Msg )
answer value model =
    ( model, reply value )


{-| The host calls `onChange` with the answer, unless it is null.
-}
notify : Model -> ( Notify, Virtualizer ) -> ( Model, Cmd Msg )
notify model ( change, virtualizer ) =
    ( { model | virtualizer = virtualizer }
    , reply
        (case change of
            Quiet ->
                Encode.null

            Changed sync ->
                Encode.bool sync
        )
    )


encodeItem : VirtualItem -> Encode.Value
encodeItem item =
    Encode.object
        [ ( "index", Encode.int item.index ), ( "start", Encode.float item.start ), ( "size", Encode.float item.size ) ]


look : Model -> Model
look model =
    let
        ( items, virtualizer ) =
            Virtualizer.getVirtualItems model.virtualizer

        mixItem item hash =
            Random.mix item.size (Random.mix item.start (Random.mix (toFloat item.index) hash))
    in
    { model
        | virtualizer = virtualizer
        , rendered = model.rendered + List.length items
        , hash = List.foldl mixItem model.hash items
    }


report : Model -> ( Model, Cmd Msg )
report model =
    let
        ( items, looked ) =
            Virtualizer.getVirtualItems model.virtualizer

        ( totalSize, virtualizer ) =
            Virtualizer.getTotalSize looked

        index item =
            Maybe.withDefault Encode.null (Maybe.map (.index >> Encode.int) item)
    in
    answer
        (Encode.object
            [ ( "op", Encode.int model.op )
            , ( "rows", Encode.int model.rows )
            , ( "first", index (List.head items) )
            , ( "last", index (List.head (List.reverse items)) )
            , ( "totalSize", Encode.float totalSize )
            , ( "offset", Maybe.withDefault Encode.null (Maybe.map Encode.float virtualizer.scrollOffset) )
            , ( "hash", Encode.int model.hash )
            ]
        )
        { model | virtualizer = virtualizer }



-- THE USER


scrollTo : Float -> Model -> ( Model, Cmd Msg )
scrollTo top model =
    answer (Encode.object [ ( "do", Encode.string "scroll" ), ( "top", Encode.float top ) ]) model


action : String -> Model -> ( Model, Cmd Msg )
action name model =
    answer (Encode.object [ ( "do", Encode.string name ) ]) model


{-| The next action of the user: the host carries it out.
-}
choose : Model -> ( Model, Cmd Msg )
choose model0 =
    let
        random =
            Random.advance model0.random

        op =
            Random.int 100 random

        model =
            { model0 | random = random, op = op }
    in
    if op < 35 then
        let
            ( totalSize, virtualizer ) =
                Virtualizer.getTotalSize model.virtualizer

            next =
                Random.advance random

            reach =
                totalSize - model.height - 8
        in
        scrollTo (8 + toFloat (floor (Random.output next * reach))) { model | virtualizer = virtualizer, random = next }

    else if op < 65 then
        chooseTicks model

    else if op < 85 then
        chooseResizes model

    else if op < 95 then
        chooseOffset model

    else if op < 98 then
        if model.rows < Array.length model.sizes then
            action "grow" { model | rows = model.rows + model.chunk }

        else
            action "nothing" model

    else
        action "measure" model


chooseTicks : Model -> ( Model, Cmd Msg )
chooseTicks model =
    let
        turned =
            Random.advance model.random

        counted =
            Random.advance turned

        direction =
            if Random.int 2 turned == 0 then
                1

            else
                -1

        ( deltas, random ) =
            draw (4 + Random.int 8 counted) (\state -> ( Encode.int (direction * (8 + Random.int 120 state)), state )) counted []
    in
    answer (Encode.object [ ( "do", Encode.string "ticks" ), ( "deltas", Encode.list identity deltas ) ]) { model | random = random }


chooseResizes : Model -> ( Model, Cmd Msg )
chooseResizes model =
    let
        ( items, virtualizer ) =
            Virtualizer.getVirtualItems model.virtualizer

        indices =
            Array.fromList (List.map .index items)

        counted =
            Random.advance model.random

        resize state =
            let
                next =
                    Random.advance state
            in
            ( Encode.object
                [ ( "index", Encode.int (Maybe.withDefault 0 (Array.get (Random.int (Array.length indices) state) indices)) )
                , ( "size", Encode.int (24 + Random.int 120 next) )
                ]
            , next
            )

        ( changes, random ) =
            draw (1 + Random.int 6 counted) resize counted []
    in
    answer (Encode.object [ ( "do", Encode.string "resize" ), ( "changes", Encode.list identity changes ) ])
        { model | virtualizer = virtualizer, random = random }


{-| `count` values; `value` gets a state that has just been advanced and returns the last one used.
-}
draw : Int -> (Int -> ( a, Int )) -> Int -> List a -> ( List a, Int )
draw count value state values =
    if count <= 0 then
        ( List.reverse values, state )

    else
        let
            ( drawn, next ) =
                value (Random.advance state)
        in
        draw (count - 1) value next (drawn :: values)


chooseOffset : Model -> ( Model, Cmd Msg )
chooseOffset model =
    let
        indexed =
            Random.advance model.random

        aligned =
            Random.advance indexed

        align =
            case Random.int 4 aligned of
                0 ->
                    Start

                1 ->
                    Center

                2 ->
                    End

                _ ->
                    Auto

        ( target, virtualizer ) =
            Virtualizer.getOffsetForIndex (Random.int model.rows indexed) align model.virtualizer

        next =
            { model | virtualizer = virtualizer, random = aligned }
    in
    case target of
        Just (InView offset) ->
            scrollTo (toFloat (floor offset)) { next | hash = mixAlign Auto model.hash }

        Just (FromScrollRange edge toOffset) ->
            action "readScrollRange" { next | hash = mixAlign edge model.hash, toOffset = toOffset }

        Nothing ->
            action "nothing" next


mixAlign : Align -> Int -> Int
mixAlign align =
    Random.mix (toFloat (String.length (alignName align)))


alignName : Align -> String
alignName align =
    case align of
        Start ->
            "start"

        Center ->
            "center"

        End ->
            "end"

        Auto ->
            "auto"
