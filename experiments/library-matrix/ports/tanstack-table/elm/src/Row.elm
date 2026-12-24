module Row exposing
    ( AggregationFn(..)
    , Column
    , FilterFn(..)
    , Group
    , Mark(..)
    , Row
    , SortFn(..)
    , Store
    , blank
    , getValue
    , new
    , noMarks
    , setFilters
    , setGroup
    , setPlace
    , setSubRows
    , update
    )

{-| Columns, rows and `row.getValue`, with the aggregation functions that a group row's values need.

The original shares mutable row objects between its models. Here a row is an index into the
`Store`, the models hold such indices, and every function that may fill a cache or place a row
takes the store and returns the next one.

-}

import Array exposing (Array)
import Cell exposing (Cell(..))
import Set exposing (Set)


type SortFn
    = SortText
    | SortAlphanumeric
    | SortBasic


type FilterFn
    = IncludesString
    | StartsWith
    | EqualsString
    | InNumberRange


type AggregationFn
    = Sum
    | Mean
    | Median
    | Max
    | Count
    | UniqueCount
    | First


{-| A column definition. `index` is its slot in the data rows and in the caches; `sortUndefined` is
the order of an undefined value against a defined one, 0 to leave it to `sortFn`.
-}
type alias Column =
    { index : Int
    , id : String
    , sortFn : SortFn
    , filterFn : FilterFn
    , aggregationFn : AggregationFn
    , enableGlobalFilter : Bool
    , sortUndefined : Int
    , invertSorting : Bool
    }


{-| Whether a row passes a filter.
-}
type Mark
    = Untested
    | Passed
    | Failed


type alias Row =
    { id : String
    , index : Int
    , original : Array Cell
    , depth : Int
    , parentId : Maybe String
    , subRows : Array Int
    , valuesCache : Array Cell
    , uniqueValuesCache : Array (Maybe (List Cell))
    , groupingValuesCache : Array Cell
    , columnFilters : Array Mark
    , columnFiltersMeta : Array Cell
    , group : Maybe Group
    }


{-| What makes a row a group. `owner` is the group row as grouped: a sorted copy of it reads and
fills the caches of its owner. `rows` are the rows of the group before the next level of grouping,
and `subRows` the sub-rows as grouped, not as sorted.
-}
type alias Group =
    { owner : Int
    , groupingColumn : Column
    , groupingValue : String
    , leafRows : Array Int
    , grouping : List Column
    , depth : Int
    , rows : Array Int
    , subRows : Array Int
    , aggregationValuesCache : Maybe (Array Cell)
    }


type alias Store =
    Array Row


{-| One mark per column, and the global filter's in the last slot.
-}
noMarks : Int -> Array Mark
noMarks columnCount =
    Array.repeat (columnCount + 1) Untested


new : Int -> String -> Array Cell -> Int -> Int -> Maybe String -> Row
new columnCount id original index depth parentId =
    { id = id
    , index = index
    , original = original
    , depth = depth
    , parentId = parentId
    , subRows = Array.empty
    , valuesCache = Cell.slots columnCount
    , uniqueValuesCache = Array.repeat columnCount Nothing
    , groupingValuesCache = Cell.slots columnCount
    , columnFilters = noMarks columnCount
    , columnFiltersMeta = Cell.slots columnCount
    , group = Nothing
    }


{-| Holds the place of a group row whose sub-rows are not known yet.
-}
blank : Row
blank =
    new 0 "" Array.empty 0 0 Nothing



-- The setters write the record out because Elm copies `{ row | .. }` in a generic loop.


setPlace : Int -> Maybe String -> Row -> Row
setPlace depth parentId row =
    { id = row.id
    , index = row.index
    , original = row.original
    , depth = depth
    , parentId = parentId
    , subRows = row.subRows
    , valuesCache = row.valuesCache
    , uniqueValuesCache = row.uniqueValuesCache
    , groupingValuesCache = row.groupingValuesCache
    , columnFilters = row.columnFilters
    , columnFiltersMeta = row.columnFiltersMeta
    , group = row.group
    }


setSubRows : Array Int -> Row -> Row
setSubRows subRows row =
    { id = row.id
    , index = row.index
    , original = row.original
    , depth = row.depth
    , parentId = row.parentId
    , subRows = subRows
    , valuesCache = row.valuesCache
    , uniqueValuesCache = row.uniqueValuesCache
    , groupingValuesCache = row.groupingValuesCache
    , columnFilters = row.columnFilters
    , columnFiltersMeta = row.columnFiltersMeta
    , group = row.group
    }


setValues : Array Cell -> Row -> Row
setValues valuesCache row =
    { id = row.id
    , index = row.index
    , original = row.original
    , depth = row.depth
    , parentId = row.parentId
    , subRows = row.subRows
    , valuesCache = valuesCache
    , uniqueValuesCache = row.uniqueValuesCache
    , groupingValuesCache = row.groupingValuesCache
    , columnFilters = row.columnFilters
    , columnFiltersMeta = row.columnFiltersMeta
    , group = row.group
    }


setFilters : Array Mark -> Array Cell -> Row -> Row
setFilters columnFilters columnFiltersMeta row =
    { id = row.id
    , index = row.index
    , original = row.original
    , depth = row.depth
    , parentId = row.parentId
    , subRows = row.subRows
    , valuesCache = row.valuesCache
    , uniqueValuesCache = row.uniqueValuesCache
    , groupingValuesCache = row.groupingValuesCache
    , columnFilters = columnFilters
    , columnFiltersMeta = columnFiltersMeta
    , group = row.group
    }


setGroup : Group -> Row -> Row
setGroup group row =
    { row | subRows = group.subRows, group = Just group }


update : Int -> (Row -> Row) -> Store -> Store
update handle change store =
    case Array.get handle store of
        Just row ->
            Array.set handle (change row) store

        Nothing ->
            store



-- VALUES


getValue : Column -> Int -> Store -> ( Cell, Store )
getValue column handle store =
    case Array.get handle store of
        Just row ->
            case row.group of
                Nothing ->
                    case Cell.at column.index row.valuesCache of
                        Unset ->
                            let
                                value =
                                    Cell.at column.index row.original
                            in
                            ( value
                            , Array.set handle (setValues (Array.set column.index value row.valuesCache) row) store
                            )

                        value ->
                            ( value, store )

                Just group ->
                    getGroupValue column group store

        Nothing ->
            ( Undefined, store )


getGroupValue : Column -> Group -> Store -> ( Cell, Store )
getGroupValue column { owner } store =
    case Array.get owner store of
        Just row ->
            case row.group of
                Just group ->
                    if isGroupedBy column (group.depth + 1) group.grouping then
                        case Cell.at column.index row.valuesCache of
                            Unset ->
                                let
                                    ( value, next ) =
                                        firstValue column group.rows store
                                in
                                ( value
                                , update owner (cacheValue column.index value) next
                                )

                            value ->
                                ( value, store )

                    else
                        case cachedAggregation column.index group of
                            Unset ->
                                let
                                    ( value, next ) =
                                        aggregate column group store
                                in
                                ( value
                                , update owner (cacheAggregation column.index value) next
                                )

                            value ->
                                ( value, store )

                Nothing ->
                    ( Undefined, store )

        Nothing ->
            ( Undefined, store )


{-| Whether the column is one of the first `count` grouping columns.
-}
isGroupedBy : Column -> Int -> List Column -> Bool
isGroupedBy column count grouping =
    case grouping of
        grouped :: rest ->
            if count == 0 then
                False

            else if grouped.index - column.index == 0 then
                True

            else
                isGroupedBy column (count - 1) rest

        [] ->
            False


cacheValue : Int -> Cell -> Row -> Row
cacheValue index value row =
    setValues (Array.set index value row.valuesCache) row


cachedAggregation : Int -> Group -> Cell
cachedAggregation index group =
    case group.aggregationValuesCache of
        Just cache ->
            Cell.at index cache

        Nothing ->
            Unset


{-| Allocates the cache with the first aggregation.
-}
cacheAggregation : Int -> Cell -> Row -> Row
cacheAggregation index value row =
    case row.group of
        Just group ->
            let
                cache =
                    case group.aggregationValuesCache of
                        Just values ->
                            values

                        Nothing ->
                            Cell.slots (Array.length row.valuesCache)
            in
            { row | group = Just { group | aggregationValuesCache = Just (Array.set index value cache) } }

        Nothing ->
            row


firstValue : Column -> Array Int -> Store -> ( Cell, Store )
firstValue column rows store =
    case Array.get 0 rows of
        Just handle ->
            getValue column handle store

        Nothing ->
            ( Undefined, store )


{-| Folds the values of the rows in one column.
-}
foldValues : (Cell -> a -> a) -> a -> Column -> Array Int -> Store -> ( a, Store )
foldValues step start column rows store =
    Array.foldl
        (\handle ( result, current ) ->
            let
                ( value, next ) =
                    getValue column handle current
            in
            ( step value result, next )
        )
        ( start, store )
        rows



-- AGGREGATION


aggregate : Column -> Group -> Store -> ( Cell, Store )
aggregate column group store =
    let
        fold step start rows finish =
            let
                ( result, next ) =
                    foldValues step start column rows store
            in
            ( finish result, next )

        -- The results of the sub-groups, folded in a second pass as upstream collects them first.
        merge step start finish =
            fold (::) [] group.subRows (\results -> finish (List.foldr step start results))
    in
    case column.aggregationFn of
        Sum ->
            if canMerge column group store then
                merge addNumber 0 Number

            else
                fold addNumber 0 group.rows Number

        Mean ->
            fold addToMean { count = 0, sum = 0 } group.rows mean

        Median ->
            fold collectNumber [] group.rows (List.reverse >> Array.fromList >> median)

        Max ->
            if canMerge column group store then
                merge larger Undefined identity

            else
                fold larger Undefined group.rows identity

        Count ->
            if canMerge column group store then
                merge addNumber 0 Number

            else
                ( Number (toFloat (Array.length group.rows)), store )

        UniqueCount ->
            fold addDistinct noValues group.rows distinctCount

        First ->
            if canMerge column group store then
                fold (::) [] group.subRows (List.reverse >> List.head >> Maybe.withDefault Undefined)

            else
                firstValue column group.rows store


{-| Whether the sub-rows are groups by another column, whose own results can be merged.
-}
canMerge : Column -> Group -> Store -> Bool
canMerge column group store =
    Array.length group.subRows > 0 && areMergeable column (Array.toList group.subRows) store


areMergeable : Column -> List Int -> Store -> Bool
areMergeable column handles store =
    case handles of
        handle :: rest ->
            case Maybe.andThen .group (Array.get handle store) of
                Just group ->
                    if group.groupingColumn.index - column.index == 0 then
                        False

                    else
                        areMergeable column rest store

                Nothing ->
                    False

        [] ->
            True


addNumber : Cell -> Float -> Float
addNumber cell sum =
    case cell of
        Number number ->
            sum + number

        _ ->
            sum


addToMean : Cell -> { count : Int, sum : Float } -> { count : Int, sum : Float }
addToMean cell state =
    case cell of
        Undefined ->
            state

        _ ->
            let
                number =
                    Cell.toNumber cell
            in
            if isNaN number then
                state

            else
                { count = state.count + 1, sum = state.sum + number }


mean : { count : Int, sum : Float } -> Cell
mean { count, sum } =
    if count > 0 then
        Number (sum / toFloat count)

    else
        Undefined


collectNumber : Cell -> List Float -> List Float
collectNumber cell numbers =
    case cell of
        Number number ->
            number :: numbers

        _ ->
            numbers


{-| The larger of a value and a running maximum; only numbers count.
-}
larger : Cell -> Cell -> Cell
larger cell max =
    case cell of
        Number number ->
            case max of
                Number current ->
                    if number - current > 0 then
                        cell

                    else
                        max

                _ ->
                    cell

        _ ->
            max


{-| Distinct values. A set per type stands for the JS `Set` of mixed values.
-}
type alias Distinct =
    { texts : Set String, numbers : Set Float, undefined : Int }


noValues : Distinct
noValues =
    { texts = Set.empty, numbers = Set.empty, undefined = 0 }


addDistinct : Cell -> Distinct -> Distinct
addDistinct cell { texts, numbers, undefined } =
    case cell of
        Text text ->
            { texts = Set.insert text texts, numbers = numbers, undefined = undefined }

        Number number ->
            { texts = texts, numbers = Set.insert number numbers, undefined = undefined }

        _ ->
            { texts = texts, numbers = numbers, undefined = 1 }


distinctCount : Distinct -> Cell
distinctCount { texts, numbers, undefined } =
    Number (toFloat (Set.size texts + Set.size numbers + undefined))



-- MEDIAN


median : Array Float -> Cell
median values =
    let
        length =
            Array.length values
    in
    if length == 0 then
        Undefined

    else
        let
            budget =
                if List.any isNaN (Array.toList values) then
                    0

                else
                    length * 8
        in
        Number (select (length // 2) 0 (length - 1) budget values)


numberAt : Int -> Array Float -> Float
numberAt index values =
    case Array.get index values of
        Just value ->
            value

        Nothing ->
            0


{-| The bounded quickselect.
-}
select : Int -> Int -> Int -> Int -> Array Float -> Float
select mid left right budget values =
    if left - right < 0 then
        let
            remaining =
                budget - (right - left + 1)
        in
        if remaining < 0 then
            middle mid (Array.fromList (List.sort (Array.toList values)))

        else
            let
                split =
                    partition (numberAt ((left + right) // 2) values) left right values
            in
            if mid - split.j <= 0 then
                select mid left split.j remaining split.values

            else if mid - split.i >= 0 then
                select mid split.i right remaining split.values

            else
                selected mid split.values

    else
        selected mid values


partition : Float -> Int -> Int -> Array Float -> { i : Int, j : Int, values : Array Float }
partition pivot i j values =
    if i - j <= 0 then
        let
            low =
                skipSmaller pivot i values

            high =
                skipLarger pivot j values
        in
        if low - high <= 0 then
            partition pivot
                (low + 1)
                (high - 1)
                (values
                    |> Array.set low (numberAt high values)
                    |> Array.set high (numberAt low values)
                )

        else
            { i = low, j = high, values = values }

    else
        { i = i, j = j, values = values }


skipSmaller : Float -> Int -> Array Float -> Int
skipSmaller pivot i values =
    if numberAt i values - pivot < 0 then
        skipSmaller pivot (i + 1) values

    else
        i


skipLarger : Float -> Int -> Array Float -> Int
skipLarger pivot j values =
    if numberAt j values - pivot > 0 then
        skipLarger pivot (j - 1) values

    else
        j


{-| The median once the middle value is in place and no smaller one is after it.
-}
selected : Int -> Array Float -> Float
selected mid values =
    if modBy 2 (Array.length values) == 1 then
        numberAt mid values

    else
        (largestBefore mid 1 (numberAt 0 values) values + numberAt mid values) / 2


largestBefore : Int -> Int -> Float -> Array Float -> Float
largestBefore mid i largest values =
    if i - mid < 0 then
        let
            value =
                numberAt i values
        in
        largestBefore mid
            (i + 1)
            (if value - largest > 0 then
                value

             else
                largest
            )
            values

    else
        largest


{-| The median of sorted values.
-}
middle : Int -> Array Float -> Float
middle mid values =
    if modBy 2 (Array.length values) == 1 then
        numberAt mid values

    else
        (numberAt (mid - 1) values + numberAt mid values) / 2
