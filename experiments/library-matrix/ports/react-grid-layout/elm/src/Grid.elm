module Grid exposing
    ( Effect(..)
    , Event
    , Grid
    , ItemProps
    , Listener(..)
    , Props
    , Settings
    , bound
    , configure
    , containerHeight
    , create
    , drag
    , isAuthoredLayout
    , keep
    , notify
    , renderedItem
    , resize
    , start
    , startDrag
    , startResize
    , stopDrag
    , stopResize
    , store
    , synchronize
    , view
    )

{-| react/components/GridLayout: the refs and handlers of the grid. React holds its state (`layout`,
`activeDrag`, `mounted`, `resizing`) and runs the effects that the handlers return.
-}

import Array
import Collision exposing (allCollisions, bottom, find, slotOf, withLayoutItem)
import Compaction
import Constraints exposing (boundLayout)
import Dict exposing (Dict)
import Drag
import Layouts exposing (Layouts)
import Model exposing (..)
import Positions exposing (Strategy)
import Set exposing (Set)
import Sync exposing (Child)


{-| The configuration that does not change while the grid is mounted.
-}
type alias Settings =
    { rowHeight : Float
    , margin : Spacing
    , containerPadding : Spacing
    , maxRows : Float
    , direction : Direction
    , isBounded : Bool
    , dragThreshold : Float
    , handles : List Handle
    , strategy : Strategy
    , constraints : List Constraint
    }


{-| The props that do.
-}
type alias Props =
    { cols : Float, width : Float, compactor : Compactor }


type alias Grid =
    { settings : Settings
    , layouts : Layouts
    , props : Props
    , given : Given
    , rendered : Rendered
    , layout : Int
    , activeDrag : Maybe Placeholder
    , previousLayout : Int
    , synced : Synced
    , previousConfig : { compactor : Compactor, cols : Float }
    , oldDragItem : Maybe Item
    , oldResizeItem : Maybe Item
    , horizontalBase : Maybe Drag.Base
    , settled : Maybe Settled
    }


{-| The layout that the application passed, and the same one within the bounds of the grid.
-}
type alias Given =
    { authored : Int, bounded : Int }


{-| The layout of the latest render, with the slots of its items.
-}
type alias Rendered =
    { layout : Int, slots : Dict String Int }


{-| What the layout was last synchronized with.
-}
type alias Synced =
    { authored : Int, cols : Float, compactor : Compactor }


{-| The last step of a gesture that left the layout as it was, for pointer moves within one cell.
-}
type alias Settled =
    { key : String, layout : Int, newLayout : Layout, moved : Item, placeholder : Placeholder }


{-| What React does after a handler, in this order; `Tell` runs a callback of the application.
-}
type Effect
    = SetLayout Int
    | SetActiveDrag (Maybe Placeholder)
    | SetResizing Bool
    | NotifyLayoutChange Int
    | Tell Listener Event


type Listener
    = OnDragStart
    | OnDrag
    | OnDragStop
    | OnResizeStart
    | OnResize
    | OnResizeStop


type alias Event =
    { layout : Layout, before : Maybe Item, after : Maybe Item, placeholder : Maybe Placeholder }


start : Settings -> Props -> Grid
start settings props =
    { settings = settings
    , layouts = Layouts.empty
    , props = props
    , given = { authored = -1, bounded = -1 }
    , rendered = { layout = -1, slots = Dict.empty }
    , layout = -1
    , activeDrag = Nothing
    , previousLayout = -1
    , synced = { authored = -1, cols = props.cols, compactor = props.compactor }
    , previousConfig = { compactor = props.compactor, cols = props.cols }
    , oldDragItem = Nothing
    , oldResizeItem = Nothing
    , horizontalBase = Nothing
    , settled = Nothing
    }


store : Layout -> Grid -> ( Int, Grid )
store layout grid =
    let
        ( number, layouts ) =
            Layouts.add layout grid.layouts
    in
    ( number, { grid | layouts = layouts } )


{-| Forgets the layouts from before `since` that neither the latest render nor a ref has.
-}
keep : Int -> Grid -> Grid
keep since grid =
    let
        refs =
            [ grid.given.authored
            , grid.given.bounded
            , grid.rendered.layout
            , grid.layout
            , grid.previousLayout
            , grid.synced.authored
            , Maybe.map .start grid.horizontalBase |> Maybe.withDefault -1
            ]
    in
    { grid | layouts = Layouts.keep (Set.fromList refs) since grid.layouts }


{-| The application's layout within the bounds of the grid.
-}
bound : Float -> Int -> Grid -> ( Int, Grid )
bound cols authored grid =
    let
        ( number, next ) =
            case boundLayout cols grid.settings.maxRows (Layouts.get authored grid.layouts) of
                Just layout ->
                    store layout grid

                Nothing ->
                    ( authored, grid )
    in
    ( number, { next | given = { authored = authored, bounded = number } } )


{-| The first state, and the refs that start with it.
-}
create : Props -> { authored : Int, layout : Int } -> List Child -> Grid -> ( Int, Grid )
create props { authored, layout } children grid =
    let
        ( number, next ) =
            store
                (Sync.synchronize props.compactor props.cols grid.settings.maxRows children (Layouts.get layout grid.layouts))
                grid
    in
    ( number
    , { next
        | props = props
        , previousLayout = number
        , synced = { authored = authored, cols = props.cols, compactor = props.compactor }
        , previousConfig = { compactor = props.compactor, cols = props.cols }
      }
    )



-- Rendering


type alias ItemProps =
    { item : Item, isDraggable : Bool, isResizable : Bool, isBounded : Bool, handles : List Handle }


view : Props -> Int -> Grid -> ( List ItemProps, Grid )
view props number grid =
    let
        layout =
            Layouts.get number grid.layouts

        rendered =
            if number == grid.rendered.layout then
                grid.rendered

            else
                { layout = number, slots = indexSlots layout }
    in
    ( Array.toList layout |> List.map (itemProps grid.settings)
    , { grid | props = props, rendered = rendered, layout = number }
    )


indexSlots : Layout -> Dict String Int
indexSlots layout =
    Array.toIndexedList layout |> List.foldr (\( slot, item ) -> Dict.insert item.i slot) Dict.empty


itemProps : Settings -> Item -> ItemProps
itemProps settings item =
    let
        isDraggable =
            Maybe.withDefault (not item.isStatic) item.isDraggable
    in
    { item = item
    , isDraggable = isDraggable
    , isResizable = Maybe.withDefault (not item.isStatic) item.isResizable
    , isBounded = isDraggable && settings.isBounded && item.isBounded /= Just False
    , handles = Maybe.withDefault settings.handles item.handles
    }


containerHeight : Int -> Grid -> String
containerHeight number { settings, layouts } =
    let
        rows =
            bottom (Layouts.get number layouts)
    in
    String.fromFloat (rows * settings.rowHeight + (rows - 1) * settings.margin.y + settings.containerPadding.y * 2) ++ "px"


renderedItem : String -> Grid -> Maybe Item
renderedItem i grid =
    Dict.get i grid.rendered.slots
        |> Maybe.andThen (\slot -> Array.get slot (Layouts.get grid.rendered.layout grid.layouts))



-- Effects of the component


configure : Props -> Grid -> Grid
configure { compactor, cols } grid =
    let
        config =
            { compactor = compactor, cols = cols }
    in
    if config == grid.previousConfig then
        { grid | settled = Nothing }

    else
        { grid | settled = Nothing, horizontalBase = Nothing, previousConfig = config }


isAuthoredLayout : { layout : Int, propsLayout : Int } -> Grid -> Bool
isAuthoredLayout { layout, propsLayout } grid =
    isEqual layout propsLayout grid


isEqual : Int -> Int -> Grid -> Bool
isEqual a b { layouts } =
    a == b || Sync.isEqualLayout (Layouts.get a layouts) (Layouts.get b layouts)


{-| Brings the layout in step with new props.
-}
synchronize :
    Props
    -> { authored : Int, propsLayout : Int, layout : Int, hasNewChildren : Bool }
    -> List Child
    -> Grid
    -> ( Maybe Int, Grid )
synchronize props { authored, propsLayout, layout, hasNewChildren } children grid =
    let
        { cols, compactor } =
            props

        maxRows =
            grid.settings.maxRows

        previous =
            grid.synced

        hasNewLayout =
            not (isEqual authored previous.authored grid)

        hasNewBounds =
            cols /= previous.cols

        current =
            Layouts.get layout grid.layouts

        fromProps =
            Layouts.get propsLayout grid.layouts

        base =
            if hasNewLayout then
                fromProps

            else if hasNewBounds then
                Sync.rebound cols maxRows children { authored = fromProps, state = current }

            else
                current

        synced =
            { grid | synced = { authored = authored, cols = cols, compactor = compactor } }
    in
    if hasNewLayout || hasNewBounds || hasNewChildren || compactor /= previous.compactor then
        let
            next =
                Sync.synchronize compactor cols maxRows children base
        in
        if Sync.isEqualLayout next current then
            ( Nothing, synced )

        else
            store next synced |> Tuple.mapFirst Just

    else
        ( Nothing, synced )


{-| Whether the application has yet to hear of this layout.
-}
notify : Int -> Grid -> ( Bool, Grid )
notify number grid =
    if
        (number == grid.previousLayout)
            || Sync.isSameLayout (Layouts.get number grid.layouts) (Layouts.get grid.previousLayout grid.layouts)
    then
        ( False, grid )

    else
        ( True, { grid | previousLayout = number } )



-- Gestures


{-| The item in the current layout, which can be newer than the rendered one.
-}
currentItem : String -> Grid -> Maybe Item
currentItem i grid =
    if grid.layout == grid.rendered.layout then
        renderedItem i grid

    else
        find i (Layouts.get grid.layout grid.layouts)


{-| The item that the gesture started with, if that is `i`.
-}
heldBy : String -> Maybe Item -> Maybe Item
heldBy i held =
    case held of
        Just item ->
            if item.i == i then
                held

            else
                Nothing

        Nothing ->
            Nothing


rules : Grid -> Drag.Rules
rules { props } =
    { kind = props.compactor.kind
    , preventCollision = props.compactor.preventCollision
    , allowOverlap = props.compactor.allowOverlap
    }


{-| Compacts a layout whose items others share: what the compaction pushes moves there, too.
-}
compactShared : Layout -> Grid -> ( Compaction.Compacted, Grid )
compactShared layout grid =
    let
        compacted =
            Compaction.compact grid.props.compactor grid.props.cols layout

        pushed =
            List.filterMap (\slot -> Array.get slot compacted.input) compacted.pushed
    in
    ( compacted, { grid | layouts = Layouts.disturb pushed grid.layouts } )


{-| The cell is for the callback of the original, which does not use it either.
-}
startDrag : String -> Cell -> Grid -> ( Grid, List Effect )
startDrag i _ grid =
    case renderedItem i grid of
        Just item ->
            let
                layout =
                    Layouts.get grid.layout grid.layouts

                placeholder =
                    placeholderOf item
            in
            ( { grid
                | settled = Nothing
                , oldDragItem = Just item
                , horizontalBase = Drag.startBase grid.props.compactor grid.props.cols grid.layout layout item
                , activeDrag = Just placeholder
              }
            , [ SetActiveDrag (Just placeholder), Tell OnDragStart (Event layout (Just item) (Just item) Nothing) ]
            )

        Nothing ->
            ( grid, [] )


type alias Resolved =
    { newLayout : Layout, compacted : Int, moved : Item }


resolveDrag : Item -> Cell -> Grid -> ( Resolved, Grid )
resolveDrag item { x, y } grid =
    let
        { cols, compactor } =
            grid.props

        current =
            Layouts.get grid.layout grid.layouts

        finish slot newLayout ( number, next ) =
            ( { newLayout = newLayout, compacted = number, moved = Array.get slot newLayout |> Maybe.withDefault item }, next )
    in
    case Maybe.andThen (coveringBase item grid) grid.horizontalBase of
        Just base ->
            let
                step =
                    Drag.resolve x y compactor cols (Layouts.get base.start grid.layouts) base
            in
            finish base.slot step.newLayout <|
                case step.compacted of
                    Drag.Stored number ->
                        ( number, grid )

                    Drag.Fresh layout ->
                        let
                            ( number, next ) =
                                store layout grid
                        in
                        ( number, { next | horizontalBase = Just (Drag.own number base) } )

        Nothing ->
            let
                ( compacted, next ) =
                    compactShared (Drag.moveWithoutMutation (rules grid) x y item current) grid

                slot =
                    slotOf item.i current |> Maybe.withDefault -1
            in
            finish slot compacted.input (store compacted.layout next)


coveringBase : Item -> Grid -> Drag.Base -> Maybe Drag.Base
coveringBase item grid base =
    if Drag.covers grid.layout item grid.props.compactor grid.props.cols base then
        Just base

    else
        Nothing


settledStep : String -> Grid -> Maybe Settled
settledStep key grid =
    case grid.settled of
        Just settled ->
            if settled.key == key && settled.layout == grid.layout then
                Just settled

            else
                Nothing

        Nothing ->
            Nothing


commit : String -> Resolved -> Placeholder -> Grid -> ( Grid, List Effect )
commit key { newLayout, compacted, moved } placeholder grid =
    let
        isSettled =
            compacted
                == grid.layout
                || Sync.isSamePositions (Layouts.get compacted grid.layouts) (Layouts.get grid.layout grid.layouts)

        settledAt number =
            Just { key = key, layout = number, newLayout = newLayout, moved = moved, placeholder = placeholder }
    in
    if isSettled && grid.activeDrag == Just placeholder then
        ( { grid | settled = settledAt grid.layout }, [] )

    else
        ( { grid
            | settled =
                if isSettled then
                    settledAt compacted

                else
                    Nothing
            , activeDrag = Just placeholder
            , layout = compacted
          }
        , [ SetLayout compacted, SetActiveDrag (Just placeholder) ]
        )


drag : String -> Cell -> Grid -> ( Grid, List Effect )
drag i cell grid =
    let
        key =
            String.join "," [ i, String.fromFloat cell.x, String.fromFloat cell.y ]
    in
    case ( heldBy i grid.oldDragItem, settledStep key grid, currentItem i grid ) of
        ( Just _, Just { newLayout, moved, placeholder }, _ ) ->
            ( grid, [ Tell OnDrag (Event newLayout grid.oldDragItem (Just moved) (Just placeholder)) ] )

        ( Just _, Nothing, Just item ) ->
            let
                ( resolved, next ) =
                    resolveDrag item cell grid

                placeholder =
                    find i (Layouts.get resolved.compacted next.layouts) |> Maybe.withDefault item |> placeholderOf

                ( committed, effects ) =
                    commit key resolved placeholder next
            in
            ( committed
            , Tell OnDrag (Event resolved.newLayout grid.oldDragItem (Just resolved.moved) (Just placeholder)) :: effects
            )

        _ ->
            ( grid, [] )


stopDrag : String -> Cell -> Grid -> ( Grid, List Effect )
stopDrag i cell grid =
    case ( heldBy i grid.oldDragItem, currentItem i grid ) of
        ( Just _, Just item ) ->
            let
                ( { compacted, moved }, next ) =
                    resolveDrag item cell grid

                event =
                    Event (Layouts.get compacted next.layouts) grid.oldDragItem (Just moved) Nothing
            in
            finishGesture compacted { next | oldDragItem = Nothing, horizontalBase = Nothing }
                |> Tuple.mapSecond ((::) (Tell OnDragStop event))

        _ ->
            ( grid, [] )


finishGesture : Int -> Grid -> ( Grid, List Effect )
finishGesture layout grid =
    let
        ( isNew, next ) =
            notify layout { grid | settled = Nothing, activeDrag = Nothing }
    in
    ( next
    , [ SetActiveDrag Nothing, SetLayout layout ]
        ++ (if isNew then
                [ NotifyLayoutChange layout ]

            else
                []
           )
    )


startResize : { isKeyPress : Bool } -> String -> GridSize -> Grid -> ( Grid, List Effect )
startResize { isKeyPress } i _ grid =
    case renderedItem i grid of
        Just item ->
            if isKeyPress && (grid.oldDragItem /= Nothing || grid.oldResizeItem /= Nothing) then
                ( grid, [] )

            else
                ( { grid | settled = Nothing, oldResizeItem = Just item }
                , [ SetResizing True
                  , Tell OnResizeStart (Event (Layouts.get grid.layout grid.layouts) (Just item) (Just item) Nothing)
                  ]
                )

        Nothing ->
            ( grid, [] )


resize : String -> GridSize -> Handle -> Grid -> ( Grid, List Effect )
resize i size handle grid =
    let
        key =
            String.join "," [ i, String.fromFloat size.w, String.fromFloat size.h, handleCode handle ]
    in
    case ( heldBy i grid.oldResizeItem, settledStep key grid, currentItem i grid ) of
        ( Just _, Just { newLayout, moved, placeholder }, _ ) ->
            ( grid, [ Tell OnResize (Event newLayout grid.oldResizeItem (Just moved) (Just placeholder)) ] )

        ( Just _, Nothing, Just item ) ->
            resizeItem key item size handle grid

        _ ->
            ( grid, [] )


resizeItem : String -> Item -> GridSize -> Handle -> Grid -> ( Grid, List Effect )
resizeItem key item size handle grid =
    let
        current =
            Layouts.get grid.layout grid.layouts

        wanted =
            anchored handle item size

        isBlocked =
            grid.props.compactor.preventCollision
                && not grid.props.compactor.allowOverlap
                && List.any (\other -> other.i /= item.i) (Array.toList (allCollisions current wanted))

        target =
            if isBlocked then
                item

            else
                wanted

        change found =
            if isNorth handle then
                { found | w = target.w, h = target.h, y = target.y }

            else
                { found | w = target.w, h = target.h }
    in
    case withLayoutItem item.i change current of
        Just ( withResized, resized ) ->
            let
                newLayout =
                    if (isWest handle || isNorth handle) && not isBlocked then
                        Drag.moveWithoutMutation (rules grid) target.x target.y resized withResized

                    else
                        withResized
            in
            settleResize key handle resized (slotOf item.i withResized |> Maybe.withDefault -1) newLayout grid

        Nothing ->
            ( grid, [] )


settleResize : String -> Handle -> Item -> Int -> Layout -> Grid -> ( Grid, List Effect )
settleResize key handle resized slot newLayout grid =
    let
        moved =
            Array.get slot newLayout |> Maybe.withDefault resized

        placeholder =
            placeholderOf moved

        ( compacted, next ) =
            compactShared newLayout grid

        ( number, stored ) =
            store
                (case ( slotOf resized.i compacted.layout, isNorth handle ) of
                    ( Just place, True ) ->
                        setRow place moved.y compacted.layout

                    _ ->
                        compacted.layout
                )
                next

        ( committed, effects ) =
            commit key
                { newLayout = compacted.input
                , compacted = number
                , moved = Array.get slot compacted.input |> Maybe.withDefault moved
                }
                placeholder
                stored
    in
    ( committed, Tell OnResize (Event newLayout grid.oldResizeItem (Just moved) (Just placeholder)) :: effects )


{-| A west or north handle moves the item, but not out of the grid.
-}
anchored : Handle -> Item -> GridSize -> Item
anchored handle item size =
    let
        x =
            item.x + (item.w - size.w)

        y =
            item.y + (item.h - size.h)

        horizontal =
            if not (isWest handle) then
                { item | w = size.w }

            else if x < 0 then
                { item | x = 0 }

            else
                { item | x = x, w = size.w }
    in
    if not (isNorth handle) then
        { horizontal | h = size.h }

    else if y < 0 then
        { horizontal | y = 0 }

    else
        { horizontal | y = y, h = size.h }


setRow : Int -> Float -> Layout -> Layout
setRow slot y layout =
    case Array.get slot layout of
        Just item ->
            Array.set slot { item | y = y } layout

        Nothing ->
            layout


stopResize : String -> GridSize -> Grid -> ( Grid, List Effect )
stopResize i _ grid =
    case heldBy i grid.oldResizeItem of
        Just _ ->
            let
                ( compacted, next ) =
                    compactShared (Layouts.get grid.layout grid.layouts) grid

                ( number, stored ) =
                    store compacted.layout next

                item =
                    if grid.layout == grid.rendered.layout then
                        renderedItem i stored

                    else
                        find i compacted.layout

                ( finished, effects ) =
                    finishGesture number { stored | oldResizeItem = Nothing }
            in
            ( finished
            , Tell OnResizeStop (Event compacted.layout grid.oldResizeItem item Nothing) :: SetResizing False :: effects
            )

        Nothing ->
            ( grid, [] )
