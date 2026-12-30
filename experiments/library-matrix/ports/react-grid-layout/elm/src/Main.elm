port module Main exposing (main)

{-| react-grid-layout and the program of libraries/react-grid-layout/program.mjs without React and
the DOM. The JS host (js/index.js) has the components with their state and effects, listens to the
DOM and reads it. It asks one question at a time and gets the answer before `send` returns.
-}

import Array
import Compaction exposing (defaultCompactor)
import Constraints
import EdgeScroll
import Gesture exposing (Gesture)
import Grid exposing (Effect(..), Grid, Listener(..), Settings)
import Json.Decode as Decode
import Json.Encode as Encode
import Layouts
import Model exposing (..)
import Numbers exposing (infinity)
import Positions exposing (Strategy(..))
import Protocol exposing (..)
import Random
import User exposing (User)


port request : (Decode.Value -> msg) -> Sub msg


port reply : Encode.Value -> Cmd msg


type Model
    = NotStarted
    | Running Session


{-| `olderLayouts` and `newerLayouts` are the numbers of the next layouts at the last two moments
when React had rendered everything.
-}
type alias Session =
    { grid : Grid
    , gesture : Gesture
    , user : User
    , log : Log
    , olderLayouts : Int
    , newerLayouts : Int
    }


type alias Log =
    { hash : Int, styled : Int, events : Int }


main : Program () Model Request
main =
    Platform.worker
        { init = \_ -> ( NotStarted, Cmd.none )
        , update = update
        , subscriptions = \_ -> request Protocol.request
        }


update : Request -> Model -> ( Model, Cmd Request )
update message model =
    case ( message, model ) of
        ( Start input, _ ) ->
            case constraintsNamed input of
                Ok constraints ->
                    start constraints input |> Tuple.mapBoth Running reply

                Err error ->
                    ( NotStarted, reply (Encode.object [ ( "error", Encode.string error ) ]) )

        ( _, Running session ) ->
            answer message session |> Tuple.mapBoth Running reply

        ( _, NotStarted ) ->
            ( model, Cmd.none )


constraintsNamed : Input -> Result String (List Constraint)
constraintsNamed { constraints, step } =
    case constraints of
        "snap" ->
            Constraints.snapToGrid step 1 |> Result.map (\snap -> Constraints.defaults ++ [ snap ])

        "aspect" ->
            Ok [ GridBounds, MinMaxSize, AspectRatio (4 / 3) ]

        "container" ->
            Ok [ ContainerBounds, MinMaxSize ]

        _ ->
            Ok Constraints.defaults


start : List Constraint -> Input -> ( Session, Encode.Value )
start constraints input =
    let
        ( user, layout ) =
            User.start input

        strategy =
            case input.strategy of
                "absolute" ->
                    Absolute

                "scaled" ->
                    Scaled 0.5

                _ ->
                    Transform

        settings =
            { rowHeight = input.rowHeight
            , margin = input.margin
            , containerPadding = Maybe.withDefault input.margin input.padding
            , maxRows = infinity
            , direction =
                if input.rtl then
                    Rtl

                else
                    Ltr
            , isBounded = input.bounded
            , dragThreshold = 3
            , handles = List.take input.handles allHandles
            , strategy = strategy
            , constraints = constraints
            }

        compactor =
            User.startCompactor user

        ( number, grid ) =
            Grid.start settings
                { cols = toFloat user.cols, width = input.width, compactor = Maybe.withDefault defaultCompactor compactor }
                |> Grid.store layout
    in
    ( { grid = grid
      , gesture = Gesture.idle
      , user = user
      , log = Log 0 0 0
      , olderLayouts = 0
      , newerLayouts = 0
      }
    , Encode.object
        [ ( "tiles", Encode.list encodeTile user.tiles )
        , ( "layout", Encode.int number )
        , ( "cols", Encode.int user.cols )
        , ( "width", Encode.float input.width )
        , ( "compactor", Maybe.map encodeCompactor compactor |> Maybe.withDefault Encode.null )
        , ( "scale", Encode.float (Positions.scaleOf strategy) )
        , ( "usesTransforms", Encode.bool (strategy /= Absolute) )
        , ( "measuresContainer", Encode.bool (List.member ContainerBounds constraints) )
        ]
    )


answer : Request -> Session -> ( Session, Encode.Value )
answer message session =
    let
        { grid, user, log } =
            session
    in
    case message of
        -- The user
        TakeStep op { layout, children } ->
            if List.member op [ "drag", "resize", "key" ] then
                if List.isEmpty user.tiles then
                    ( session, Encode.object [] )

                else
                    User.takeTile op children user
                        |> asUser session (\tile -> Encode.object [ ( "tile", Encode.int tile ) ])

            else
                let
                    ( edit, nextUser, nextGrid ) =
                        User.step op layout ( user, grid )
                in
                ( { session | user = nextUser, grid = nextGrid }, Encode.object [ ( "edit", encodeEdit edit ) ] )

        PickHandle count ->
            User.pick count user |> asUser session Encode.int

        PickKey ->
            User.takeKey user |> asUser session Encode.string

        PressAt rect ->
            User.press rect user |> asUser session encodePoint

        MoveOn ->
            User.move user |> asUser (forget session) encodePoint

        Painted css ->
            ( { session | log = { log | hash = List.foldl Random.hashText log.hash css } }, Encode.null )

        Look { op, layout, children, height, css, tiles, changes } ->
            let
                items =
                    Layouts.get layout grid.layouts

                hash =
                    List.foldl Random.hashText (Random.hashLayout items log.hash) css
            in
            ( forget { session | log = { log | hash = hash } }
            , Encode.list identity
                (Encode.string op
                    :: List.map Encode.int [ List.length user.tiles, Array.length items, children ]
                    ++ Encode.string height
                    :: List.map Encode.int [ tiles, log.styled, changes, log.events, hash ]
                )
            )

        -- GridLayout
        Bound cols layout ->
            Grid.bound cols layout grid |> asGrid session Encode.int

        Create props layouts children ->
            Grid.create props layouts children grid |> asGrid session Encode.int

        View props layout ->
            Grid.view props layout grid |> asGrid session (Encode.list (encodeItemProps grid.settings.direction))

        ContainerHeight layout ->
            ( session, Encode.string (Grid.containerHeight layout grid) )

        Configure props ->
            ( { session | grid = Grid.configure props grid }, Encode.null )

        IsAuthored layouts ->
            ( session, Encode.bool (Grid.isAuthoredLayout layouts grid) )

        Synchronize props layouts children ->
            Grid.synchronize props layouts children grid
                |> asGrid session (Maybe.map Encode.int >> Maybe.withDefault Encode.null)

        Notify layout ->
            Grid.notify layout grid |> asGrid session Encode.bool

        -- GridItem
        RenderItem view { isDragging, isResizing, handles } ->
            let
                rect =
                    Gesture.rectOf { isDragging = isDragging, isResizing = isResizing } view session.gesture grid
            in
            ( countStyle session, encodeItem (Positions.style grid.settings.strategy rect) rect view handles )

        Style rect ->
            ( countStyle session, encodeStyle (Positions.style grid.settings.strategy rect) )

        StartsDrag mouse ->
            ( session, Encode.bool (Gesture.startsDrag mouse) )

        StartDrag view press ->
            Gesture.startDrag view press grid |> asGesture session

        Drag view pointer ->
            Gesture.drag view pointer session.gesture grid |> asGesture session

        StopDrag view ->
            Gesture.stopDrag view session.gesture grid |> asGesture session

        ScrollStep axis ->
            ( session, Encode.float (EdgeScroll.step axis) )

        PixelSize size ->
            ( session, encodeExtent (Gesture.pixelSize size grid) )

        StartResize view handle size grip ->
            ( { session | gesture = Gesture.startResize view handle size grip grid }, Encode.null )

        Resize view handle grip ->
            let
                ( gesture, paint ) =
                    Gesture.resize view handle grip session.gesture grid
            in
            asGesture session { gesture = gesture, grid = grid, effects = [], paint = paint }

        ConstrainResize view handle options ->
            Gesture.constrainResize view handle options session.gesture grid |> asGesture session

        StopResize view handle height grip ->
            Gesture.stopResize view handle height grip session.gesture grid |> asGesture session

        PressKey view handle options ->
            case Gesture.pressKey view handle options grid of
                Just ( next, effects ) ->
                    asGesture session { gesture = session.gesture, grid = next, effects = effects, paint = Nothing }

                Nothing ->
                    ( session, Encode.null )

        Start _ ->
            ( session, Encode.null )

        Invalid ->
            ( session, Encode.null )


asUser : Session -> (a -> Encode.Value) -> ( a, User ) -> ( Session, Encode.Value )
asUser session encode ( value, user ) =
    ( { session | user = user }, encode value )


asGrid : Session -> (a -> Encode.Value) -> ( a, Grid ) -> ( Session, Encode.Value )
asGrid session encode ( value, grid ) =
    ( { session | grid = grid }, encode value )


encodeEdit : List ( String, Encode.Value ) -> Encode.Value
encodeEdit =
    Encode.list (\( setter, value ) -> Encode.object [ ( "setter", Encode.string setter ), ( "value", value ) ])


{-| Runs the application's callbacks, and leaves the other effects and the style to the host.
-}
asGesture : Session -> Gesture.Step -> ( Session, Encode.Value )
asGesture session { gesture, grid, effects, paint } =
    let
        told =
            { session | gesture = gesture, grid = grid, log = List.foldl hear session.log effects }
    in
    case paint of
        Just rect ->
            ( countStyle told
            , Encode.object
                [ ( "effects", encodeEffects effects )
                , ( "paint", encodeStyle (Positions.style grid.settings.strategy rect) )
                ]
            )

        Nothing ->
            ( told, Encode.object [ ( "effects", encodeEffects effects ), ( "paint", Encode.null ) ] )


countStyle : Session -> Session
countStyle session =
    let
        log =
            session.log
    in
    { session | log = { log | styled = log.styled + 1 } }


hear : Effect -> Log -> Log
hear effect log =
    case effect of
        Tell listener { layout, before, after, placeholder } ->
            { log
                | events = log.events + 1
                , hash =
                    log.hash
                        |> Random.hash (listenerCode listener)
                        |> Random.hash (Array.length layout)
                        |> Random.hashPlace before
                        |> Random.hashPlace after
                        |> Random.hashPlace placeholder
            }

        _ ->
            log


listenerCode : Listener -> Int
listenerCode listener =
    case listener of
        OnDragStart ->
            1

        OnDrag ->
            2

        OnDragStop ->
            3

        OnResizeStart ->
            4

        OnResize ->
            5

        OnResizeStop ->
            6


{-| React has rendered everything that it was given: older layouts than its own are garbage.
-}
forget : Session -> Session
forget session =
    { session
        | grid = Grid.keep session.olderLayouts session.grid
        , olderLayouts = session.newerLayouts
        , newerLayouts = session.grid.layouts.next
    }
