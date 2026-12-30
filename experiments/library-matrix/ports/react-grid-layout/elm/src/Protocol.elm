module Protocol exposing
    ( Input
    , Pointer
    , Request(..)
    , encodeCompactor
    , encodeEffects
    , encodeExtent
    , encodeItem
    , encodeItemProps
    , encodePoint
    , encodeStyle
    , encodeTile
    , request
    )

{-| The JSON between the host and Elm.
-}

import Compaction exposing (defaultCompactor)
import EdgeScroll
import Generator exposing (Tile)
import Gesture exposing (Grip, ItemView, MouseDown, Press, SizeLimits)
import Grid exposing (Effect(..), ItemProps, Props)
import Json.Decode as Decode exposing (Decoder, bool, field, float, int, list, nullable, string)
import Json.Encode as Encode
import Model exposing (..)
import Numbers exposing (isFinite)
import Sync exposing (Child, DataGrid)


type alias Input =
    { seed : Int
    , salt : Int
    , tiles : Int
    , columns : List Int
    , width : Float
    , rowHeight : Float
    , margin : Spacing
    , padding : Maybe Spacing
    , height : Maybe Float
    , compactors : List String
    , constraints : String
    , step : Float
    , strategy : String
    , rtl : Bool
    , bounded : Bool
    , handles : Int
    , mix : Generator.Mix
    , reach : Int
    }


{-| Where the pointer is, in the page and in the coordinates of the node's offset parent.
-}
type alias Pointer =
    { client : Point, point : Point, parentHeight : Float }


type Request
    = -- The user
      Start Input
    | TakeStep String { layout : Int, children : Int }
    | PickHandle Int
    | PickKey
    | PressAt Rect
    | MoveOn
    | Painted (List String)
    | Look { op : String, layout : Int, children : Int, height : String, css : List String, tiles : Int, changes : Int }
      -- GridLayout
    | Bound Float Int
    | Create Props { authored : Int, layout : Int } (List Child)
    | View Props Int
    | ContainerHeight Int
    | Configure Props
    | IsAuthored { layout : Int, propsLayout : Int }
    | Synchronize Props { authored : Int, propsLayout : Int, layout : Int, hasNewChildren : Bool } (List Child)
    | Notify Int
      -- GridItem
    | RenderItem ItemView { isDragging : Bool, isResizing : Bool, handles : List Handle }
    | Style Rect
    | StartsDrag MouseDown
    | StartDrag ItemView Press
    | Drag ItemView Pointer
    | StopDrag ItemView
    | ScrollStep EdgeScroll.Axis
    | PixelSize GridSize
    | StartResize ItemView Handle Extent Grip
    | Resize ItemView Handle Grip
    | ConstrainResize ItemView Handle { isStart : Bool, containerHeight : Float }
    | StopResize ItemView Handle Float Grip
    | PressKey ItemView Handle { key : String, containerHeight : Float }
    | Invalid


request : Decode.Value -> Request
request value =
    case Decode.decodeValue (field "type" string |> Decode.andThen body) value of
        Ok message ->
            message

        Err _ ->
            Invalid


body : String -> Decoder Request
body name =
    case name of
        "start" ->
            Decode.map Start (field "input" input)

        "step" ->
            Decode.map3 (\op layout children -> TakeStep op { layout = layout, children = children })
                (field "op" string)
                (field "layout" int)
                (field "children" int)

        "pickHandle" ->
            Decode.map PickHandle (field "count" int)

        "pickKey" ->
            Decode.succeed PickKey

        "press" ->
            Decode.map PressAt (field "rect" rect)

        "move" ->
            Decode.succeed MoveOn

        "painted" ->
            Decode.map Painted (field "css" (list string))

        "look" ->
            Decode.map7
                (\op layout children height css tiles changes ->
                    Look { op = op, layout = layout, children = children, height = height, css = css, tiles = tiles, changes = changes }
                )
                (field "op" string)
                (field "layout" int)
                (field "children" int)
                (field "height" string)
                (field "css" (list string))
                (field "tiles" int)
                (field "changes" int)

        "bound" ->
            Decode.map2 Bound (field "cols" float) (field "layout" int)

        "create" ->
            Decode.map4 (\props authored layout -> Create props { authored = authored, layout = layout })
                (field "props" gridProps)
                (field "authored" int)
                (field "layout" int)
                (field "children" (list child))

        "view" ->
            Decode.map2 View (field "props" gridProps) (field "layout" int)

        "containerHeight" ->
            Decode.map ContainerHeight (field "layout" int)

        "configure" ->
            Decode.map Configure (field "props" gridProps)

        "isAuthored" ->
            Decode.map2 (\layout propsLayout -> IsAuthored { layout = layout, propsLayout = propsLayout })
                (field "layout" int)
                (field "propsLayout" int)

        "synchronize" ->
            Decode.map7
                (\props authored propsLayout layout keys previousKeys ->
                    Synchronize props
                        { authored = authored, propsLayout = propsLayout, layout = layout, hasNewChildren = keys /= previousKeys }
                )
                (field "props" gridProps)
                (field "authored" int)
                (field "propsLayout" int)
                (field "layout" int)
                (field "keys" (list string))
                (field "previousKeys" (list string))
                (field "children" (list child))

        "notify" ->
            Decode.map Notify (field "layout" int)

        "item" ->
            Decode.map4
                (\view isDragging isResizing handles ->
                    RenderItem view { isDragging = isDragging, isResizing = isResizing, handles = handles }
                )
                (field "item" itemView)
                (field "isDragging" bool)
                (field "isResizing" bool)
                (Decode.at [ "item", "handles" ] (list handle))

        "style" ->
            Decode.map Style (field "rect" rect)

        "startsDrag" ->
            Decode.map StartsDrag <|
                Decode.map4 MouseDown (field "button" int) (field "ctrlKey" bool) (field "isDisabled" bool) (field "isCancelled" bool)

        "startDrag" ->
            Decode.map2 StartDrag (field "item" itemView) press

        "drag" ->
            Decode.map2 Drag (field "item" itemView) <|
                Decode.map3 Pointer (field "client" point) (field "point" point) (field "parentHeight" float)

        "stopDrag" ->
            Decode.map StopDrag (field "item" itemView)

        "scrollStep" ->
            Decode.map ScrollStep scrollAxis

        "pixelSize" ->
            Decode.map PixelSize (Decode.map2 GridSize (field "w" float) (field "h" float))

        "startResize" ->
            Decode.map4 StartResize (field "item" itemView) (field "handle" handle) (field "size" extent) grip

        "resize" ->
            Decode.map3 Resize (field "item" itemView) (field "handle" handle) grip

        "constrainResize" ->
            Decode.map4
                (\view axis isStart height -> ConstrainResize view axis { isStart = isStart, containerHeight = height })
                (field "item" itemView)
                (field "handle" handle)
                (field "isStart" bool)
                (field "containerHeight" float)

        "stopResize" ->
            Decode.map4 StopResize (field "item" itemView) (field "handle" handle) (field "containerHeight" float) grip

        "key" ->
            Decode.map4 (\view axis key height -> PressKey view axis { key = key, containerHeight = height })
                (field "item" itemView)
                (field "handle" handle)
                (field "key" string)
                (field "containerHeight" float)

        _ ->
            Decode.fail ("unknown request " ++ name)


andMap : Decoder a -> Decoder (a -> b) -> Decoder b
andMap =
    Decode.map2 (|>)


input : Decoder Input
input =
    Decode.succeed Input
        |> andMap (field "seed" int)
        |> andMap (field "salt" int)
        |> andMap (field "tiles" int)
        |> andMap (field "columns" (list int))
        |> andMap (field "width" float)
        |> andMap (field "rowHeight" float)
        |> andMap (field "margin" spacing)
        |> andMap (field "padding" (nullable spacing))
        |> andMap (field "height" (nullable float))
        |> andMap (field "compactors" (list string))
        |> andMap (field "constraints" string)
        |> andMap (field "step" float)
        |> andMap (field "strategy" string)
        |> andMap (field "rtl" bool)
        |> andMap (field "bounded" bool)
        |> andMap (field "handles" int)
        |> andMap mix
        |> andMap (field "reach" int)


mix : Decoder Generator.Mix
mix =
    Decode.map5 Generator.Mix
        (field "prefix" string)
        (field "statics" int)
        (field "variety" int)
        (field "wild" bool)
        (field "fractions" bool)


spacing : Decoder Spacing
spacing =
    Decode.map2 Spacing (Decode.index 0 float) (Decode.index 1 float)


point : Decoder Point
point =
    Decode.map2 Point (field "left" float) (field "top" float)


rect : Decoder Rect
rect =
    Decode.map4 Rect (field "left" float) (field "top" float) (field "width" float) (field "height" float)


extent : Decoder Extent
extent =
    Decode.map2 Extent (field "width" float) (field "height" float)


grip : Decoder Grip
grip =
    Decode.map3 Grip
        (field "point" point)
        (field "node" point)
        (field "limits" (Decode.map2 SizeLimits (field "min" extent) (field "max" extent)))


press : Decoder Press
press =
    Decode.map6 Press
        (field "client" point)
        (field "point" point)
        (field "node" point)
        (field "parent" point)
        (field "scroll" point)
        (field "border" point)


scrollAxis : Decoder EdgeScroll.Axis
scrollAxis =
    Decode.map6 EdgeScroll.Axis
        (field "pointer" float)
        (field "start" float)
        (field "end" float)
        (field "scroll" float)
        (field "range" float)
        (field "isReversed" bool)


gridProps : Decoder Props
gridProps =
    Decode.map3 Props
        (field "cols" float)
        (field "width" float)
        (field "compactor" (Decode.map (Maybe.withDefault defaultCompactor) (nullable compactor)))


compactor : Decoder Compactor
compactor =
    Decode.map3 Compactor
        (field "type" (Decode.map compactType (nullable string)))
        (field "allowOverlap" bool)
        (field "preventCollision" bool)


compactType : Maybe String -> CompactType
compactType name =
    case name of
        Just "vertical" ->
            Vertical

        Just "horizontal" ->
            Horizontal

        _ ->
            Free


encodeCompactor : Compactor -> Encode.Value
encodeCompactor { kind, allowOverlap, preventCollision } =
    Encode.object
        [ ( "type"
          , case kind of
                Vertical ->
                    Encode.string "vertical"

                Horizontal ->
                    Encode.string "horizontal"

                Free ->
                    Encode.null
          )
        , ( "allowOverlap", Encode.bool allowOverlap )
        , ( "preventCollision", Encode.bool preventCollision )
        ]


handle : Decoder Handle
handle =
    string
        |> Decode.andThen
            (\code ->
                case List.filter (\candidate -> handleCode candidate == code) allHandles of
                    found :: _ ->
                        Decode.succeed found

                    [] ->
                        Decode.fail ("unknown handle " ++ code)
            )


limitsOf : Decoder Limits
limitsOf =
    Decode.map4 Limits
        (field "minW" (nullable float))
        (field "maxW" (nullable float))
        (field "minH" (nullable float))
        (field "maxH" (nullable float))


itemView : Decoder ItemView
itemView =
    Decode.map7 ItemView
        (field "i" string)
        (field "x" float)
        (field "y" float)
        (field "w" float)
        (field "h" float)
        limitsOf
        (field "isBounded" bool)


child : Decoder Child
child =
    Decode.map2 Child
        (field "key" string)
        (field "grid" (nullable dataGrid))


dataGrid : Decoder DataGrid
dataGrid =
    Decode.map5 DataGrid
        (field "x" float)
        (field "y" float)
        (field "w" float)
        (field "h" float)
        limitsOf


maybe : (a -> Encode.Value) -> Maybe a -> Encode.Value
maybe encode value =
    Maybe.map encode value |> Maybe.withDefault Encode.null


encodeLimits : Limits -> List ( String, Encode.Value )
encodeLimits { minW, maxW, minH, maxH } =
    [ ( "minW", maybe Encode.float minW )
    , ( "maxW", maybe Encode.float maxW )
    , ( "minH", maybe Encode.float minH )
    , ( "maxH", maybe Encode.float maxH )
    ]


encodePlace : { a | x : Float, y : Float, w : Float, h : Float } -> List ( String, Encode.Value )
encodePlace { x, y, w, h } =
    [ ( "x", Encode.float x ), ( "y", Encode.float y ), ( "w", Encode.float w ), ( "h", Encode.float h ) ]


encodeTile : Tile -> Encode.Value
encodeTile { id, title, text, color, grid } =
    Encode.object
        [ ( "id", Encode.string id )
        , ( "title", Encode.string title )
        , ( "text", Encode.string text )
        , ( "color", Encode.string color )
        , ( "grid", maybe (\authored -> Encode.object (encodePlace authored ++ encodeLimits authored.limits)) grid )
        ]


{-| The props of a GridItem. The handles are the ones on the screen: right-to-left mirrors them.
-}
encodeItemProps : Direction -> ItemProps -> Encode.Value
encodeItemProps direction { item, isDraggable, isResizable, isBounded, handles } =
    let
        shown =
            if direction == Rtl then
                List.map mirrored handles

            else
                handles
    in
    Encode.object
        (( "i", Encode.string item.i )
            :: encodePlace item
            ++ encodeLimits item.limits
            ++ [ ( "isStatic", Encode.bool item.isStatic )
               , ( "isDraggable", Encode.bool isDraggable )
               , ( "isResizable", Encode.bool isResizable )
               , ( "isBounded", Encode.bool isBounded )
               , ( "handles", Encode.list (handleCode >> Encode.string) shown )
               ]
        )


encodePoint : Point -> Encode.Value
encodePoint { left, top } =
    Encode.object [ ( "left", Encode.float left ), ( "top", Encode.float top ) ]


encodeExtent : Extent -> Encode.Value
encodeExtent { width, height } =
    Encode.object [ ( "width", Encode.float width ), ( "height", Encode.float height ) ]


encodeStyle : List ( String, String ) -> Encode.Value
encodeStyle =
    List.map (Tuple.mapSecond Encode.string) >> Encode.object


{-| What an item needs to render: its style, its rect and what its handles say.
-}
encodeItem : List ( String, String ) -> Rect -> ItemView -> List Handle -> Encode.Value
encodeItem style { left, top, width, height } view handles =
    Encode.object
        [ ( "style", encodeStyle style )
        , ( "rect"
          , Encode.object
                [ ( "left", Encode.float left )
                , ( "top", Encode.float top )
                , ( "width", Encode.float width )
                , ( "height", Encode.float height )
                ]
          )
        , ( "handles", Encode.list (encodeHandle view) handles )
        ]


encodeHandle : ItemView -> Handle -> Encode.Value
encodeHandle { w, h, limits } axis =
    let
        isVertical =
            axis == N || axis == S

        orientation =
            if isVertical then
                Encode.string "vertical"

            else if axis == E || axis == W then
                Encode.string "horizontal"

            else
                Encode.null

        ( lowest, highest, now ) =
            if isVertical then
                ( limits.minH, limits.maxH, h )

            else
                ( limits.minW, limits.maxW, w )
    in
    Encode.object
        [ ( "axis", Encode.string (handleCode axis) )
        , ( "measureOrigin", Encode.bool (isWest axis || isNorth axis) )
        , ( "aria-label", Encode.string (label axis) )
        , ( "aria-orientation", orientation )
        , ( "aria-valuemin", Encode.float (Maybe.withDefault 1 lowest) )
        , ( "aria-valuemax", maybe Encode.float (Maybe.andThen onlyFinite highest) )
        , ( "aria-valuenow", Encode.float now )
        , ( "aria-valuetext", Encode.string (String.fromFloat w ++ " by " ++ String.fromFloat h) )
        ]


onlyFinite : Float -> Maybe Float
onlyFinite value =
    if isFinite value then
        Just value

    else
        Nothing


label : Handle -> String
label axis =
    case axis of
        N ->
            "Resize north"

        S ->
            "Resize south"

        E ->
            "Resize east"

        W ->
            "Resize west"

        NE ->
            "Resize northeast"

        NW ->
            "Resize northwest"

        SE ->
            "Resize southeast"

        SW ->
            "Resize southwest"


{-| The effects for React; the application's callbacks have run in Elm.
-}
encodeEffects : List Effect -> Encode.Value
encodeEffects effects =
    Encode.list identity (List.filterMap encodeEffect effects)


encodeEffect : Effect -> Maybe Encode.Value
encodeEffect effect =
    let
        named name value =
            Just (Encode.object [ ( "type", Encode.string name ), ( "value", value ) ])
    in
    case effect of
        SetLayout layout ->
            named "setLayout" (Encode.int layout)

        SetActiveDrag placeholder ->
            named "setActiveDrag" (maybe encodePlaceholder placeholder)

        SetResizing isResizing ->
            named "setResizing" (Encode.bool isResizing)

        NotifyLayoutChange layout ->
            named "onLayoutChange" (Encode.int layout)

        Tell _ _ ->
            Nothing


{-| The props of the placeholder's GridItem.
-}
encodePlaceholder : Placeholder -> Encode.Value
encodePlaceholder placeholder =
    let
        item =
            newItem placeholder.i placeholder.x placeholder.y placeholder.w placeholder.h
    in
    encodeItemProps Ltr
        { item = item, isDraggable = False, isResizable = False, isBounded = False, handles = [ SE ] }
