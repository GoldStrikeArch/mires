module Virtualizer exposing
    ( Align(..)
    , Config
    , Notify(..)
    , OffsetForIndex(..)
    , Virtualizer
    , attach
    , attached
    , cleanup
    , getOffsetForIndex
    , getTotalSize
    , getVirtualItems
    , measure
    , needsScrollRange
    , observeRect
    , onElementOffset
    , resetUnscrollableOffset
    , resizeItem
    , setOptions
    , virtualizer
    , writeOffset
    )

{-| The Virtualizer of @tanstack/virtual-core for one vertical lane anchored at the start, as a
value. The host reads the element and passes the numbers in. Where upstream calls `notify`, a
function returns what to notify, and the host calls `onChange`; it is always the last thing it does.
-}

import Dict exposing (Dict)
import Measurements exposing (MeasurementOptions, Measurements, Range, VirtualItem)


type Direction
    = Idle
    | Forward
    | Backward


type Align
    = Start
    | Center
    | End
    | Auto


type Notify
    = Quiet
    | Changed Bool


type alias Extent =
    { startIndex : Int, endIndex : Int, overscan : Int, count : Int, lanes : Int }


type alias Rect =
    { width : Float, height : Float }


{-| What the caller passes on every render.
-}
type alias Config =
    { count : Int
    , estimateSize : Int -> Float
    , overscan : Maybe Int
    , initialOffset : Maybe Float
    , shouldAdjustScrollPositionOnItemSizeChange : Maybe (VirtualItem -> Float -> Bool)
    }


{-| The defaults of virtual-core with the caller's options.
-}
type alias Options =
    { count : Int
    , estimateSize : Int -> Float
    , overscan : Int
    , initialOffset : Float
    , shouldAdjustScrollPositionOnItemSizeChange : Maybe (VirtualItem -> Float -> Bool)
    , paddingStart : Float
    , paddingEnd : Float
    , scrollPaddingStart : Float
    , scrollPaddingEnd : Float
    , getItemKey : { id : Int, extract : Int -> Int }
    , rangeExtractor : { id : Int, extract : Extent -> List Int }
    , initialRect : Rect
    , scrollMargin : Float
    , gap : Float
    , lanes : Int
    , enabled : Bool
    , measuredLanes : Bool
    }


type alias RangeDeps =
    { measurements : Int
    , outerSize : Float
    , scrollOffset : Float
    , lanes : Int
    , listEnd : Float
    , trailing : Float
    }


type alias NotifyDeps =
    { isScrolling : Bool, range : Maybe Range }


type alias IndexDeps =
    { rangeExtractor : Int
    , overscan : Int
    , count : Int
    , range : Maybe Range
    , lanes : Int
    }


type alias ItemDeps =
    { indexes : Int, measurements : Int, hold : Float }


type alias Virtualizer =
    { options : Options
    , ownInitialOffset : Bool
    , lastSeenOffset : Maybe Float
    , isScrolling : Bool
    , scrollDirection : Direction
    , scrollRect : Maybe Rect
    , scrollOffset : Maybe Float
    , itemSizeCache : Dict Int Float
    , itemSizeCacheVersion : Int
    , pendingResizes : List Int
    , pendingMin : Maybe Int
    , holdOffset : Float
    , reportedOverscroll : Bool
    , trailing : Float
    , drawnListEnd : Float
    , pendingWrite : Maybe Float

    -- The memos: the last dependencies and the last result.
    , measurementOptions : Maybe MeasurementOptions
    , builtMeasurementOptions : Int
    , builtItemSizeCacheVersion : Int
    , measurements : Measurements
    , rangeDeps : Maybe RangeDeps
    , range : Maybe Range
    , notifyDeps : NotifyDeps
    , indexDeps : Maybe IndexDeps
    , indexes : { id : Int, list : List Int }
    , itemDeps : Maybe ItemDeps
    , virtualItems : List VirtualItem

    -- The next id for a memo result.
    , nextId : Int
    }


virtualizer : Config -> Virtualizer
virtualizer config =
    { options = mergeOptions config
    , ownInitialOffset = config.initialOffset /= Nothing
    , lastSeenOffset = Nothing
    , isScrolling = False
    , scrollDirection = Idle
    , scrollRect = Nothing
    , scrollOffset = Nothing
    , itemSizeCache = Dict.empty
    , itemSizeCacheVersion = 0
    , pendingResizes = []
    , pendingMin = Nothing
    , holdOffset = 0
    , reportedOverscroll = False
    , trailing = 0
    , drawnListEnd = 1 / 0
    , pendingWrite = Nothing
    , measurementOptions = Nothing
    , builtMeasurementOptions = -1
    , builtItemSizeCacheVersion = -1
    , measurements = Measurements.none 0
    , rangeDeps = Nothing
    , range = Nothing
    , notifyDeps = NotifyDeps False Nothing
    , indexDeps = Nothing
    , indexes = { id = 0, list = [] }
    , itemDeps = Nothing
    , virtualItems = []
    , nextId = 1
    }


setOptions : Config -> Virtualizer -> Virtualizer
setOptions config v =
    { v | ownInitialOffset = config.initialOffset /= Nothing, options = mergeOptions config }


mergeOptions : Config -> Options
mergeOptions config =
    { count = config.count
    , estimateSize = config.estimateSize
    , overscan = Maybe.withDefault 1 config.overscan
    , initialOffset = Maybe.withDefault 0 config.initialOffset
    , shouldAdjustScrollPositionOnItemSizeChange = config.shouldAdjustScrollPositionOnItemSizeChange
    , paddingStart = 0
    , paddingEnd = 0
    , scrollPaddingStart = 0
    , scrollPaddingEnd = 0
    , getItemKey = { id = 0, extract = identity }
    , rangeExtractor = { id = 0, extract = defaultRangeExtractor }
    , initialRect = Rect 0 0
    , scrollMargin = 0
    , gap = 0
    , lanes = 1
    , enabled = True
    , measuredLanes = False
    }


defaultRangeExtractor : Extent -> List Int
defaultRangeExtractor extent =
    let
        overscan =
            extent.overscan * max extent.lanes 1
    in
    List.range (max (extent.startIndex - overscan) 0) (min (extent.endIndex + overscan) (extent.count - 1))


maybeNotify : Virtualizer -> ( Notify, Virtualizer )
maybeNotify v0 =
    let
        v =
            calculateRange v0

        deps =
            NotifyDeps v.isScrolling v.range
    in
    if deps == v.notifyDeps then
        ( Quiet, v )

    else
        ( Changed v.isScrolling, { v | notifyDeps = deps } )


getSize : Virtualizer -> Float
getSize v =
    if v.options.enabled then
        (Maybe.withDefault v.options.initialRect v.scrollRect).height

    else
        0


getScrollOffset : Virtualizer -> Float
getScrollOffset v =
    if v.options.enabled then
        Maybe.withDefault v.options.initialOffset v.scrollOffset

    else
        0


getMeasurementOptions : Virtualizer -> ( MeasurementOptions, Virtualizer )
getMeasurementOptions v =
    let
        options =
            v.options

        deps =
            { id = v.nextId
            , count = options.count
            , paddingStart = options.paddingStart
            , scrollMargin = options.scrollMargin
            , getItemKey = options.getItemKey
            , enabled = options.enabled
            , lanes = options.lanes
            , measuredLanes = options.measuredLanes
            , gap = options.gap
            }

        renewed _ =
            ( deps, { v | measurementOptions = Just deps, pendingMin = Nothing, nextId = v.nextId + 1 } )
    in
    case v.measurementOptions of
        Just previous ->
            if sameMeasurementOptions previous deps then
                ( previous, v )

            else
                renewed ()

        Nothing ->
            renewed ()


sameMeasurementOptions : MeasurementOptions -> MeasurementOptions -> Bool
sameMeasurementOptions a b =
    (a.count == b.count)
        && (a.paddingStart == b.paddingStart)
        && (a.scrollMargin == b.scrollMargin)
        && (a.getItemKey.id == b.getItemKey.id)
        && (a.enabled == b.enabled)
        && (a.lanes == b.lanes)
        && (a.measuredLanes == b.measuredLanes)
        && (a.gap == b.gap)


onlyPendingResizesSinceBuild : Virtualizer -> Bool
onlyPendingResizesSinceBuild v =
    v.itemSizeCacheVersion == v.builtItemSizeCacheVersion + List.length v.pendingResizes


getMeasurements : Virtualizer -> Virtualizer
getMeasurements v0 =
    let
        ( options, v ) =
            getMeasurementOptions v0
    in
    if options.id == v.builtMeasurementOptions && v.itemSizeCacheVersion == v.builtItemSizeCacheVersion then
        v

    else
        let
            keepsKey index =
                Measurements.keyAt index v.measurements == options.getItemKey.extract index

            canShift =
                not (List.isEmpty v.pendingResizes)
                    && (options.lanes == 1)
                    && (options.id == v.builtMeasurementOptions)
                    && onlyPendingResizesSinceBuild v
                    && List.all keepsKey v.pendingResizes

            measurements =
                if not options.enabled then
                    Measurements.none v.nextId

                else if canShift then
                    Measurements.shift v.nextId v.options.estimateSize v.itemSizeCache v.pendingResizes v.measurements

                else
                    Measurements.rebuild v.nextId v.options.estimateSize v.itemSizeCache options (Maybe.withDefault 0 v.pendingMin) v.measurements
        in
        { v
            | measurements = measurements
            , builtMeasurementOptions = options.id
            , builtItemSizeCacheVersion = v.itemSizeCacheVersion
            , pendingResizes = []
            , pendingMin =
                if options.enabled then
                    Nothing

                else
                    v.pendingMin
            , itemSizeCache =
                if options.enabled then
                    v.itemSizeCache

                else
                    Dict.empty
            , nextId = v.nextId + 1
        }


calculateRange : Virtualizer -> Virtualizer
calculateRange v0 =
    let
        measured =
            getMeasurements v0

        ( layoutTotalSize, v ) =
            getLayoutTotalSize measured

        deps =
            { measurements = measured.measurements.id
            , outerSize = getSize v
            , scrollOffset = getScrollOffset v
            , lanes = v.options.lanes
            , listEnd = layoutTotalSize + v.options.scrollMargin
            , trailing = v.trailing
            }

        computed _ =
            { v
                | rangeDeps = Just deps
                , range =
                    if v.measurements.count == 0 || deps.outerSize == 0 then
                        Nothing

                    else
                        Just (visibleRange deps v.measurements)
            }
    in
    case v.rangeDeps of
        Just previous ->
            if sameRangeDeps previous deps then
                v

            else
                computed ()

        Nothing ->
            computed ()


visibleRange : RangeDeps -> Measurements -> Range
visibleRange deps measurements =
    let
        maxScrollOffset =
            max (deps.listEnd + deps.trailing - deps.outerSize) 0
    in
    Measurements.findRange measurements deps.outerSize (min deps.scrollOffset maxScrollOffset) deps.lanes


sameRangeDeps : RangeDeps -> RangeDeps -> Bool
sameRangeDeps a b =
    (a.measurements == b.measurements)
        && (a.outerSize == b.outerSize)
        && (a.scrollOffset == b.scrollOffset)
        && (a.lanes == b.lanes)
        && (a.listEnd == b.listEnd)
        && (a.trailing == b.trailing)


getVirtualIndexes : Virtualizer -> Virtualizer
getVirtualIndexes v0 =
    let
        v =
            calculateRange v0

        options =
            v.options

        rendered =
            NotifyDeps v.isScrolling v.range

        deps =
            Just (IndexDeps options.rangeExtractor.id options.overscan options.count v.range options.lanes)
    in
    if deps == v.indexDeps then
        { v | notifyDeps = rendered }

    else
        let
            list =
                case v.range of
                    Nothing ->
                        []

                    Just { startIndex, endIndex } ->
                        options.rangeExtractor.extract
                            (Extent startIndex endIndex options.overscan options.count options.lanes)
        in
        { v
            | notifyDeps = rendered
            , indexDeps = deps
            , indexes = { id = v.nextId, list = list }
            , nextId = v.nextId + 1
        }


getVirtualItems : Virtualizer -> ( List VirtualItem, Virtualizer )
getVirtualItems v0 =
    let
        v =
            getMeasurements (getVirtualIndexes v0)

        deps =
            Just (ItemDeps v.indexes.id v.measurements.id v.holdOffset)
    in
    if deps == v.itemDeps then
        ( v.virtualItems, v )

    else
        let
            read index ( items, measurements ) =
                let
                    ( item, next ) =
                        Measurements.itemAt index measurements
                in
                ( held v.holdOffset item :: items, next )

            ( reversed, read_ ) =
                List.foldl read ( [], v.measurements ) v.indexes.list

            virtualItems =
                List.reverse reversed
        in
        ( virtualItems, { v | itemDeps = deps, virtualItems = virtualItems, measurements = read_ } )


held : Float -> VirtualItem -> VirtualItem
held hold item =
    if hold == 0 then
        item

    else
        { item | start = item.start - hold, end = item.end - hold }


getLayoutTotalSize : Virtualizer -> ( Float, Virtualizer )
getLayoutTotalSize v0 =
    let
        v =
            getMeasurements v0

        end =
            Maybe.withDefault (v.options.scrollMargin + v.options.paddingStart) (Measurements.end v.measurements)
    in
    ( max (end - v.options.scrollMargin + v.options.paddingEnd) 0, v )


getTotalSize : Virtualizer -> ( Float, Virtualizer )
getTotalSize v0 =
    let
        ( layoutTotalSize, v ) =
            getLayoutTotalSize v0

        total =
            max (layoutTotalSize - v.holdOffset) 0
    in
    ( total, { v | drawnListEnd = total + v.options.scrollMargin } )


{-| Space the element scrolls past the drawn list, such as its padding.
-}
readTrailing : Maybe Float -> Virtualizer -> Virtualizer
readTrailing elementMax v =
    case elementMax of
        Just scrollRange ->
            { v | trailing = max (scrollRange + getSize v - v.drawnListEnd) 0 }

        Nothing ->
            v


type ScrollEventKind
    = Spurious
    | ReadBack Float
    | External


classifyScrollEvent : Float -> Bool -> Virtualizer -> ScrollEventKind
classifyScrollEvent offset isScrolling v =
    case v.pendingWrite of
        Nothing ->
            if isScrolling && v.scrollOffset == Just offset then
                Spurious

            else
                External

        Just target ->
            if abs (offset - target) < 1.5 then
                ReadBack target

            else
                External


{-| A scroll event, or with `isScrolling` false the end of the reset delay. `elementMax` is the
element's scroll range, read for scroll events only.
-}
onElementOffset : Float -> Maybe Float -> Bool -> Virtualizer -> ( Notify, Virtualizer )
onElementOffset elementOffset elementMax isScrolling v0 =
    let
        trailed =
            readTrailing elementMax v0

        v =
            { trailed
                | reportedOverscroll = elementOffset < 0 || Maybe.withDefault False (Maybe.map (\scrollRange -> elementOffset > scrollRange + 1) elementMax)
                , lastSeenOffset = Just elementOffset
            }

        offset =
            elementOffset + v.holdOffset
    in
    case classifyScrollEvent offset isScrolling v of
        Spurious ->
            ( Quiet, v )

        ReadBack target ->
            adoptOffset target isScrolling v

        External ->
            adoptOffset offset isScrolling v


adoptOffset : Float -> Bool -> Virtualizer -> ( Notify, Virtualizer )
adoptOffset offset isScrolling v =
    let
        prevOffset =
            getScrollOffset v
    in
    maybeNotify
        { v
            | pendingWrite = Nothing
            , scrollDirection =
                if not isScrolling then
                    Idle

                else if prevOffset < offset then
                    Forward

                else if prevOffset > offset then
                    Backward

                else
                    v.scrollDirection
            , scrollOffset = Just offset
            , isScrolling = isScrolling
        }


cleanup : Virtualizer -> Virtualizer
cleanup v =
    { v
        | isScrolling = False
        , scrollDirection = Idle
        , holdOffset = 0
        , reportedOverscroll = False
        , trailing = 0
        , pendingWrite = Nothing
    }


{-| The first steps for a new scroll element. `again` is true for the element of the last cleanup.
-}
attach : Bool -> Float -> Virtualizer -> Virtualizer
attach again scrollTop v =
    if not v.ownInitialOffset then
        { v | scrollOffset = Just scrollTop }

    else if again && v.scrollOffset /= Nothing && Maybe.withDefault False (Maybe.map (\seen -> abs (scrollTop - seen) > 1) v.lastSeenOffset) then
        { v | scrollOffset = Just scrollTop }

    else
        v


observeRect : Rect -> Virtualizer -> ( Notify, Virtualizer )
observeRect rect v =
    maybeNotify { v | scrollRect = Just rect }


{-| Where the host scrolls a new element to.
-}
writeOffset : Virtualizer -> ( Float, Virtualizer )
writeOffset v =
    let
        offset =
            getScrollOffset v
    in
    ( offset - v.holdOffset, { v | scrollOffset = Just offset, pendingWrite = Just offset } )


{-| The last steps for a new scroll element, after the scroll.
-}
attached : Float -> Float -> Virtualizer -> ( Notify, Virtualizer )
attached scrollTop elementMax v =
    maybeNotify (readTrailing (Just elementMax) { v | lastSeenOffset = Just scrollTop })


{-| Whether the list no longer fills its element, as far as it can be told without the element.
Only then does upstream read the element's scroll range.
-}
needsScrollRange : Virtualizer -> ( Bool, Virtualizer )
needsScrollRange v0 =
    if not v0.options.enabled || v0.reportedOverscroll || Maybe.withDefault 0 v0.scrollOffset <= 0 || v0.holdOffset /= 0 then
        ( False, v0 )

    else
        let
            ( layoutTotalSize, v ) =
                getLayoutTotalSize v0

            scrollMargin =
                v.options.scrollMargin
        in
        ( (layoutTotalSize + scrollMargin - getSize v <= 0) && (v.drawnListEnd == layoutTotalSize + scrollMargin), v )


{-| Such a list is back at the top, without a scroll event.
-}
resetUnscrollableOffset : Float -> Virtualizer -> ( Notify, Virtualizer )
resetUnscrollableOffset elementMax v =
    case v.scrollOffset of
        Just target ->
            if elementMax <= 0.5 then
                ( Changed False
                , { v
                    | scrollOffset = Just 0
                    , pendingWrite =
                        case v.pendingWrite of
                            Just write ->
                                if abs (write - target) < 1.01 then
                                    Just 0

                                else
                                    v.pendingWrite

                            Nothing ->
                                Nothing
                  }
                )

            else
                ( Quiet, v )

        Nothing ->
            ( Quiet, v )


{-| The item as the caller of the predicate may see it: pending resizes make the cached one stale.
-}
callbackItem : Int -> Int -> Float -> Float -> Measurements -> ( VirtualItem, Measurements )
callbackItem index key start size measurements =
    let
        ( cached, read ) =
            Measurements.itemAt index measurements
    in
    if cached.start == start && cached.size == size then
        ( cached, read )

    else
        ( VirtualItem index key start size (start + size) cached.lane, read )


{-| Nothing for a resize that would move the scroll position, which is outside this port.
-}
resizeItem : Int -> Float -> Virtualizer -> Maybe ( Notify, Virtualizer )
resizeItem index size v0 =
    if index < 0 || index >= v0.options.count then
        Just ( Quiet, v0 )

    else
        let
            ( options, checked ) =
                getMeasurementOptions v0

            v =
                if options.id == checked.builtMeasurementOptions && onlyPendingResizesSinceBuild checked then
                    checked

                else
                    getMeasurements checked

            key =
                v.options.getItemKey.extract index

            itemStart =
                Measurements.rowStart index v.measurements

            measured =
                Dict.get key v.itemSizeCache

            itemSize =
                case measured of
                    Just cached ->
                        cached

                    Nothing ->
                        Measurements.rowSize index v.measurements

            delta =
                size - itemSize
        in
        if delta == 0 then
            if measured == Nothing then
                Just ( Quiet, { v | itemSizeCache = Dict.insert key size v.itemSizeCache } )

            else
                Just ( Quiet, v )

        else
            let
                offset =
                    getScrollOffset v

                shouldAdjustByDefault =
                    if measured == Nothing then
                        itemStart < offset

                    else
                        itemStart + itemSize <= offset && v.scrollDirection /= Backward

                ( shouldAdjust, measurements ) =
                    case v.options.shouldAdjustScrollPositionOnItemSizeChange of
                        Just predicate ->
                            let
                                ( item, read ) =
                                    callbackItem index key itemStart itemSize v.measurements
                            in
                            ( predicate item delta, read )

                        Nothing ->
                            ( shouldAdjustByDefault, v.measurements )
            in
            if shouldAdjust then
                Nothing

            else
                Just
                    ( Changed False
                    , { v
                        | measurements = measurements
                        , pendingMin = Just (min index (Maybe.withDefault index v.pendingMin))
                        , itemSizeCache = Dict.insert key size v.itemSizeCache
                        , itemSizeCacheVersion = v.itemSizeCacheVersion + 1
                        , pendingResizes = index :: v.pendingResizes
                      }
                    )


{-| The offset that brings a row to its edge, or a function of the element's scroll range for the
host to read.
-}
type OffsetForIndex
    = InView Float
    | FromScrollRange Align (Float -> Float)


getOffsetForIndex : Int -> Align -> Virtualizer -> ( Maybe OffsetForIndex, Virtualizer )
getOffsetForIndex requested align v0 =
    let
        ( autoEdge, v1 ) =
            if align == Auto then
                getAutoEdge requested v0

            else
                ( Nothing, v0 )

        index =
            clampIndex requested v1

        size =
            getSize v1

        offset =
            getScrollOffset v1

        v =
            getMeasurements v1

        options =
            v.options
    in
    if v.measurements.count == 0 then
        ( Nothing, v )

    else
        let
            ( item, measurements ) =
                Measurements.itemAt index v.measurements

            fits =
                size <= 0 || item.size <= size - options.scrollPaddingStart - options.scrollPaddingEnd

            fromEdge edge =
                FromScrollRange edge (offsetForEdge edge index item size offset v)

            result =
                case ( align, autoEdge ) of
                    ( Auto, Nothing ) ->
                        InView offset

                    ( Auto, Just End ) ->
                        if fits then
                            fromEdge End

                        else
                            fromEdge Start

                    ( Auto, Just _ ) ->
                        fromEdge Start

                    _ ->
                        fromEdge align
        in
        ( Just result, { v | measurements = measurements } )


offsetForEdge : Align -> Int -> VirtualItem -> Float -> Float -> Virtualizer -> Float -> Float
offsetForEdge edge index item size offset v elementMax =
    let
        options =
            v.options

        maxOffset =
            elementMax + v.holdOffset
    in
    if edge == End && index == options.count - 1 then
        getOffsetForEnd item size maxOffset options.paddingEnd options.scrollPaddingStart options.scrollPaddingEnd

    else if edge == End then
        max (min maxOffset (alignOffset edge item.size size offset (item.end + options.scrollPaddingEnd))) 0

    else
        max (min maxOffset (alignOffset edge item.size size offset (item.start - options.scrollPaddingStart))) 0


{-| The last row scrolls to the end of the element, unless that is past the row's own end.
-}
getOffsetForEnd : VirtualItem -> Float -> Float -> Float -> Float -> Float -> Float
getOffsetForEnd item size maxOffset paddingEnd scrollPaddingStart scrollPaddingEnd =
    let
        toEnd =
            min (maxOffset - paddingEnd + scrollPaddingEnd) maxOffset

        toOffset =
            if toEnd + scrollPaddingStart >= item.end then
                item.end + scrollPaddingEnd - size

            else
                toEnd
    in
    max (min toOffset maxOffset) 0


alignOffset : Align -> Float -> Float -> Float -> Float -> Float
alignOffset align itemSize size offset toOffset =
    case align of
        Start ->
            toOffset

        Center ->
            toOffset + (itemSize - size) / 2

        End ->
            toOffset - size

        Auto ->
            if toOffset >= offset + size then
                toOffset - size

            else
                toOffset


clampIndex : Int -> Virtualizer -> Int
clampIndex index v =
    max 0 (min index (v.options.count - 1))


{-| The edge of the viewport an item is past; nothing for an item in view or one that fills it.
-}
getAutoEdge : Int -> Virtualizer -> ( Maybe Align, Virtualizer )
getAutoEdge index v0 =
    let
        v =
            getMeasurements v0
    in
    if v.measurements.count == 0 then
        ( Nothing, v )

    else
        let
            ( item, measurements ) =
                Measurements.itemAt (clampIndex index v) v.measurements

            size =
                getSize v

            offset =
                getScrollOffset v

            viewStart =
                offset + v.options.scrollPaddingStart

            viewEnd =
                offset + size - v.options.scrollPaddingEnd

            isLarger =
                size > 0 && item.size > viewEnd - viewStart

            edge =
                if isLarger && item.start <= viewStart && item.end >= viewEnd then
                    Nothing

                else if item.end >= viewEnd then
                    Just End

                else if item.start <= viewStart then
                    Just Start

                else
                    Nothing
        in
        ( edge, { v | measurements = measurements } )


measure : Virtualizer -> ( Notify, Virtualizer )
measure v =
    ( Changed False
    , { v | pendingMin = Nothing, itemSizeCache = Dict.empty, itemSizeCacheVersion = v.itemSizeCacheVersion + 1 }
    )
