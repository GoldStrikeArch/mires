module User exposing (Pointer, User, move, pick, press, start, startCompactor, step, takeKey, takeTile)

{-| The dashboard's data and its random user: the driver of program.mjs. The host sends the events.
-}

import Array exposing (Array)
import Bitwise
import Generator exposing (Mix, Tile)
import Grid exposing (Grid)
import Json.Encode as Encode
import Layouts
import Model exposing (..)
import Numbers exposing (infinity)
import Protocol exposing (Input, encodeCompactor, encodeTile)
import Random


type alias User =
    { random : Int
    , content : Int
    , tiles : List Tile
    , nextTile : Int
    , cols : Int
    , mode : Int
    , pointer : Pointer
    , columns : Array Int
    , compactors : Array (Maybe Compactor)
    , width : Float
    , mix : Mix
    , reach : Int
    }


{-| The part of the target that is pressed, then the position and the velocity.
-}
type alias Pointer =
    { across : Float, down : Float, at : Point, velocity : Point }


start : Input -> ( User, Layout )
start input =
    let
        cols =
            List.head input.columns |> Maybe.withDefault 1

        append n ( tiles, state ) =
            Generator.tile input.mix n state |> Tuple.mapFirst (\tile -> tile :: tiles)

        ( reversed, afterTiles ) =
            List.foldl append ( [], Bitwise.or 0 (input.seed + input.salt) ) (List.range 0 (input.tiles - 1))

        ( layout, content ) =
            Generator.layout input.mix cols (List.reverse reversed) afterTiles
    in
    ( { random = input.seed
      , content = content
      , tiles = List.reverse reversed
      , nextTile = input.tiles
      , cols = cols
      , mode = 0
      , pointer = Pointer 0 0 (Point 0 0) (Point 0 0)
      , columns = Array.fromList input.columns
      , compactors = Array.fromList (List.map compactorNamed input.compactors)
      , width = input.width
      , mix = input.mix
      , reach = input.reach
      }
    , layout
    )


compactorNamed : String -> Maybe Compactor
compactorNamed name =
    case String.split "-" name of
        "default" :: _ ->
            Nothing

        kind :: mode ->
            Just
                { kind =
                    case kind of
                        "vertical" ->
                            Vertical

                        "horizontal" ->
                            Horizontal

                        _ ->
                            Free
                , allowOverlap = mode == [ "overlap" ]
                , preventCollision = mode == [ "fixed" ]
                }

        [] ->
            Nothing


{-| Without one, the grid has its default.
-}
startCompactor : User -> Maybe Compactor
startCompactor user =
    Array.get 0 user.compactors |> Maybe.andThen identity


{-| A whole number below `count`.
-}
pick : Int -> User -> ( Int, User )
pick count user =
    Random.below count user.random |> Tuple.mapSecond (\random -> { user | random = random })


fraction : User -> ( Float, User )
fraction user =
    Random.float user.random |> Tuple.mapSecond (\random -> { user | random = random })


{-| The tile to drag, resize or press a key on, and where a drag takes hold of it.
-}
takeTile : String -> Int -> User -> ( Int, User )
takeTile op children user =
    let
        ( tile, afterTile ) =
            pick children user
    in
    if op == "drag" then
        let
            ( across, afterAcross ) =
                fraction afterTile

            ( down, afterDown ) =
                fraction afterAcross
        in
        ( tile, { afterDown | pointer = Pointer across down (Point 0 0) (Point 0 0) } )

    else
        ( tile, { afterTile | pointer = Pointer 0.5 0.5 (Point 0 0) (Point 0 0) } )


takeKey : User -> ( String, User )
takeKey user =
    let
        keys =
            Array.fromList [ "ArrowRight", "ArrowLeft", "ArrowDown", "ArrowUp" ]
    in
    pick (Array.length keys) user |> Tuple.mapFirst (\n -> Array.get n keys |> Maybe.withDefault "")


press : Rect -> User -> ( Point, User )
press rect user =
    let
        { across, down } =
            user.pointer

        at =
            { left = toFloat (round (rect.left + rect.width * across)), top = toFloat (round (rect.top + rect.height * down)) }

        speed =
            pick (2 * user.reach + 1) >> Tuple.mapFirst (\n -> toFloat (n - user.reach))

        ( left, afterLeft ) =
            speed user

        ( top, afterTop ) =
            speed afterLeft
    in
    ( at, { afterTop | pointer = Pointer across down at (Point left top) } )


move : User -> ( Point, User )
move user =
    let
        { at, velocity } =
            user.pointer

        jitter =
            pick 9 >> Tuple.mapFirst (\n -> toFloat (n - 4))

        ( left, afterLeft ) =
            jitter user

        ( top, afterTop ) =
            jitter afterLeft

        next =
            { left = at.left + velocity.left + left, top = at.top + velocity.top + top }

        pointer =
            user.pointer
    in
    ( next, { afterTop | pointer = { pointer | at = next } } )


{-| An edit of the dashboard: the state setters to call, by name, with their values.
-}
type alias Edit =
    List ( String, Encode.Value )


step : String -> Int -> ( User, Grid ) -> ( Edit, User, Grid )
step op number ( user, grid ) =
    let
        layout =
            Layouts.get number grid.layouts
    in
    case op of
        "add" ->
            addTile layout user grid

        "remove" ->
            changeTile (\_ -> Nothing) user grid

        "rename" ->
            let
                ( text, content ) =
                    Generator.value user.content
            in
            if List.isEmpty user.tiles then
                ( [], user, grid )

            else
                changeTile (\tile -> Just { tile | text = text }) { user | content = content } grid

        "static" ->
            if Array.isEmpty layout then
                ( [], user, grid )

            else
                let
                    ( slot, next ) =
                        pick (Array.length layout) user

                    toggled =
                        case Array.get slot layout of
                            Just item ->
                                Array.set slot { item | origin = Nothing, isStatic = not item.isStatic } layout

                            Nothing ->
                                layout
                in
                setLayout toggled next grid

        "load" ->
            let
                ( loaded, content ) =
                    Generator.layout user.mix user.cols user.tiles user.content
            in
            setLayout loaded { user | content = content } grid

        "cols" ->
            let
                ( index, next ) =
                    pick (Array.length user.columns) user

                cols =
                    Array.get index user.columns |> Maybe.withDefault user.cols
            in
            ( [ ( "setCols", Encode.int cols ) ], { next | cols = cols }, grid )

        "width" ->
            let
                ( steps, next ) =
                    pick 6 user
            in
            ( [ ( "setWidth", Encode.float (user.width - 40 * toFloat steps) ) ], next, grid )

        "compactor" ->
            let
                mode =
                    modBy (Array.length user.compactors) (user.mode + 1)
            in
            ( [ ( "setCompactor"
                , case Array.get mode user.compactors of
                    Just (Just compactor) ->
                        encodeCompactor compactor

                    _ ->
                        Encode.null
                )
              ]
            , { user | mode = mode }
            , grid
            )

        _ ->
            ( [], user, grid )


setLayout : Layout -> User -> Grid -> ( Edit, User, Grid )
setLayout layout user grid =
    let
        ( number, next ) =
            Grid.store layout grid
    in
    ( [ ( "setLayout", Encode.int number ) ], user, next )


setTiles : List Tile -> User -> Grid -> ( Edit, User, Grid )
setTiles tiles user grid =
    ( [ ( "setTiles", Encode.list encodeTile tiles ) ], { user | tiles = tiles }, grid )


changeTile : (Tile -> Maybe Tile) -> User -> Grid -> ( Edit, User, Grid )
changeTile change user grid =
    if List.isEmpty user.tiles then
        ( [], user, grid )

    else
        let
            ( chosen, next ) =
                pick (List.length user.tiles) user

            changeChosen n tile =
                if n == chosen then
                    change tile

                else
                    Just tile
        in
        setTiles (List.filterMap identity (List.indexedMap changeChosen user.tiles)) next grid


addTile : Layout -> User -> Grid -> ( Edit, User, Grid )
addTile layout user grid =
    let
        ( tile, afterTile ) =
            Generator.tile user.mix user.nextTile user.content

        ( kind, next ) =
            pick 3 { user | nextTile = user.nextTile + 1 }

        rows =
            if kind == 1 then
                Generator.rowsFor (List.length user.tiles) user.cols

            else
                1

        ( item, afterItem ) =
            Generator.item user.mix user.cols rows tile.id afterTile

        append added =
            setTiles (user.tiles ++ [ added ])
    in
    case kind of
        0 ->
            append tile { next | content = afterTile } grid

        1 ->
            append
                { tile
                    | grid =
                        Just
                            { x = item.x
                            , y = item.y
                            , w = item.w
                            , h = item.h
                            , limits = { minW = Just 1, maxW = Just 6, minH = Nothing, maxH = Just 4 }
                            }
                }
                { next | content = afterItem }
                grid

        _ ->
            let
                ( tilesEdit, withTile, _ ) =
                    append tile { next | content = afterItem } grid

                ( layoutEdit, withItem, stored ) =
                    setLayout (Array.push { item | x = 0, y = infinity } layout) withTile grid
            in
            ( tilesEdit ++ layoutEdit, withItem, stored )
