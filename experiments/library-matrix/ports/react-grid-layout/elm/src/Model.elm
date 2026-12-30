module Model exposing (..)

{-| The types of react-grid-layout. Grid units are floats: `y` may be infinite and authored geometry
may be fractional.
-}

import Array exposing (Array)


type Handle
    = N
    | S
    | E
    | W
    | NE
    | NW
    | SE
    | SW


handleCode : Handle -> String
handleCode handle =
    case handle of
        N ->
            "n"

        S ->
            "s"

        E ->
            "e"

        W ->
            "w"

        NE ->
            "ne"

        NW ->
            "nw"

        SE ->
            "se"

        SW ->
            "sw"


allHandles : List Handle
allHandles =
    [ SE, SW, NE, NW, S, N, E, W ]


isNorth : Handle -> Bool
isNorth handle =
    handle == N || handle == NE || handle == NW


isSouth : Handle -> Bool
isSouth handle =
    handle == S || handle == SE || handle == SW


isEast : Handle -> Bool
isEast handle =
    handle == E || handle == NE || handle == SE


isWest : Handle -> Bool
isWest handle =
    handle == W || handle == NW || handle == SW


mirrored : Handle -> Handle
mirrored handle =
    case handle of
        E ->
            W

        W ->
            E

        NE ->
            NW

        NW ->
            NE

        SE ->
            SW

        SW ->
            SE

        _ ->
            handle


{-| Size limits in grid units.
-}
type alias Limits =
    { minW : Maybe Float, maxW : Maybe Float, minH : Maybe Float, maxH : Maybe Float }


noLimits : Limits
noLimits =
    Limits Nothing Nothing Nothing Nothing


type Constraint
    = GridBounds
    | ContainerBounds
    | MinMaxSize
    | AspectRatio Float
    | SnapToGrid Float Float


{-| An item of a layout. `origin` is its identity, which the original gets from its mutable objects:
the number of the layout and the slot that it was first stored in. Layouts share unchanged items,
origin included. A copy has none until it is stored, too.
-}
type alias Item =
    { i : String
    , origin : Maybe ( Int, Int )
    , x : Float
    , y : Float
    , w : Float
    , h : Float
    , limits : Limits
    , moved : Bool
    , isStatic : Bool
    , isDraggable : Maybe Bool
    , isResizable : Maybe Bool
    , handles : Maybe (List Handle)
    , constraints : List Constraint
    , isBounded : Maybe Bool
    }


type alias Layout =
    Array Item


newItem : String -> Float -> Float -> Float -> Float -> Item
newItem i x y w h =
    { i = i
    , origin = Nothing
    , x = x
    , y = y
    , w = w
    , h = h
    , limits = noLimits
    , moved = False
    , isStatic = False
    , isDraggable = Nothing
    , isResizable = Nothing
    , handles = Nothing
    , constraints = []
    , isBounded = Nothing
    }


copy : Item -> Item
copy item =
    { item | origin = Nothing }


{-| Whether nothing can move it: a static item may be draggable all the same.
-}
isFixed : Item -> Bool
isFixed item =
    item.isStatic && item.isDraggable /= Just True


type CompactType
    = Vertical
    | Horizontal
    | Free


type alias Compactor =
    { kind : CompactType, allowOverlap : Bool, preventCollision : Bool }


type Direction
    = Ltr
    | Rtl


{-| Horizontal and vertical pixels.
-}
type alias Spacing =
    { x : Float, y : Float }


type alias Geometry =
    { cols : Float
    , margin : Spacing
    , maxRows : Float
    , rowHeight : Float
    , containerWidth : Float
    , containerPadding : Spacing
    , direction : Direction
    }


type alias Cell =
    { x : Float, y : Float }


type alias GridSize =
    { w : Float, h : Float }



-- Pixels.


type alias Point =
    { left : Float, top : Float }


type alias Extent =
    { width : Float, height : Float }


type alias Rect =
    { left : Float, top : Float, width : Float, height : Float }


type alias Placeholder =
    { i : String, x : Float, y : Float, w : Float, h : Float }


placeholderOf : Item -> Placeholder
placeholderOf { i, x, y, w, h } =
    Placeholder i x y w h
