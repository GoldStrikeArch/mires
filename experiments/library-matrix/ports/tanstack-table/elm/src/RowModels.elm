module RowModels exposing
    ( ColumnFilter
    , ColumnSort
    , Expanded(..)
    , Pagination
    , RowModel
    , core
    , expanded
    , filtered
    , grouped
    , paginated
    , sorted
    )

{-| The row models. Each function computes one model from its inputs; `Table` memoises them.

A function that changes rows takes the store and returns the next one. `Nothing` in place of a
model means that the input model is the result, as when the original returns the object it got.
`inputEnd` is the size of the store when the input model was complete: the rows after it belong to
the previous results and are dropped when a new model is made. They stay when the input model is
the result again, as later models that still hold may use them.

-}

import Array exposing (Array)
import Cell exposing (Cell)
import Dict exposing (Dict)
import FilterFns exposing (FilterValue(..), ResolvedFilter)
import Row exposing (Column, FilterFn(..), Mark(..), Row, Store)
import Set exposing (Set)
import SortFns


type alias RowModel =
    { rows : Array Int, flatRows : Array Int, rowsById : Dict String Int }


type alias ColumnSort =
    { id : String, desc : Bool }


type alias ColumnFilter =
    { id : String, value : FilterValue }


type alias Pagination =
    { pageIndex : Int, pageSize : Int }


type Expanded
    = All
    | Rows (Dict String Bool)


fromReversed : List Int -> Array Int
fromReversed rows =
    Array.fromList (List.reverse rows)


core : Int -> List (Array Cell) -> ( RowModel, Store )
core columnCount data =
    let
        store =
            data
                |> List.indexedMap
                    (\index original -> Row.new columnCount (String.fromInt index) original index 0 Nothing)
                |> Array.fromList

        rows =
            Array.initialize (Array.length store) identity
    in
    ( { rows = rows
      , flatRows = rows
      , rowsById =
            Array.foldl (\row rowsById -> Dict.insert row.id row.index rowsById) Dict.empty store
      }
    , store
    )



-- FILTERING


maxLeafRowFilterDepth : Int
maxLeafRowFilterDepth =
    100


{-| The leaf columns are in display order; no global filter is the empty text.
-}
filtered : RowModel -> List ColumnFilter -> String -> List Column -> Dict String Column -> Int -> Store -> ( Maybe RowModel, Store )
filtered rowModel columnFilters globalFilter leafColumns columnsById inputEnd store =
    let
        columnCount =
            List.length leafColumns
    in
    if Array.isEmpty rowModel.rows || (List.isEmpty columnFilters && String.isEmpty globalFilter) then
        ( Nothing
        , Array.foldl
            (\handle -> Row.update handle (Row.setFilters (Row.noMarks columnCount) (Cell.slots columnCount)))
            store
            rowModel.flatRows
        )

    else
        let
            resolvedColumnFilters =
                List.filterMap
                    (\{ id, value } ->
                        Dict.get id columnsById
                            |> Maybe.map (\column -> FilterFns.resolve column.filterFn value column)
                    )
                    columnFilters

            resolvedGlobalFilters =
                if String.isEmpty globalFilter then
                    []

                else
                    leafColumns
                        |> List.filter .enableGlobalFilter
                        |> List.map (FilterFns.resolve IncludesString (Search globalFilter))

            columnSlots =
                List.map (\filter -> filter.column.index) resolvedColumnFilters

            filterableSlots =
                if List.isEmpty resolvedGlobalFilters then
                    columnSlots

                else
                    columnSlots ++ [ columnCount ]

            marked =
                Array.foldl (markRow columnCount resolvedColumnFilters resolvedGlobalFilters)
                    (Array.slice 0 inputEnd store)
                    rowModel.flatRows

            result =
                filterRows columnCount
                    filterableSlots
                    0
                    (Array.toList rowModel.rows)
                    []
                    { store = marked, flatRows = [], rowsById = Dict.empty }
        in
        ( Just
            { rows = result.rows
            , flatRows = fromReversed result.model.flatRows
            , rowsById = result.model.rowsById
            }
        , result.model.store
        )


{-| Tests a row with every column filter, and with the global filters up to the first that passes.
-}
markRow : Int -> List ResolvedFilter -> List ResolvedFilter -> Int -> Store -> Store
markRow columnCount columnFilters globalFilters handle store =
    let
        columnMarks =
            markColumns columnFilters handle (Row.noMarks columnCount) store

        marks =
            if List.isEmpty globalFilters then
                columnMarks

            else
                markGlobal columnCount globalFilters handle columnMarks.marks columnMarks.store
    in
    Row.update handle (Row.setFilters marks.marks (Cell.slots columnCount)) marks.store


type alias Marks =
    { marks : Array Mark, store : Store }


markColumns : List ResolvedFilter -> Int -> Array Mark -> Store -> Marks
markColumns filters handle marks store =
    case filters of
        filter :: rest ->
            let
                ( passes, next ) =
                    FilterFns.test filter handle store
            in
            markColumns rest
                handle
                (Array.set filter.column.index
                    (if passes then
                        Passed

                     else
                        Failed
                    )
                    marks
                )
                next

        [] ->
            { marks = marks, store = store }


markGlobal : Int -> List ResolvedFilter -> Int -> Array Mark -> Store -> Marks
markGlobal slot filters handle marks store =
    case filters of
        filter :: rest ->
            let
                ( passes, next ) =
                    FilterFns.test filter handle store
            in
            if passes then
                { marks = Array.set slot Passed marks, store = next }

            else
                markGlobal slot rest handle marks next

        [] ->
            { marks = Array.set slot Failed marks, store = store }


{-| A row model while it is built. The flat rows are in reverse order.
-}
type alias Draft =
    { store : Store, flatRows : List Int, rowsById : Dict String Int }


addRow : String -> Int -> Draft -> Draft
addRow id handle draft =
    { store = draft.store
    , flatRows = handle :: draft.flatRows
    , rowsById = Dict.insert id handle draft.rowsById
    }


passesFilters : List Int -> Array Mark -> Bool
passesFilters slots marks =
    case slots of
        slot :: rest ->
            case Array.get slot marks of
                Just Failed ->
                    False

                _ ->
                    passesFilters rest marks

        [] ->
            True


{-| Keeps the rows that no filter rejected, from the root down.
-}
filterRows : Int -> List Int -> Int -> List Int -> List Int -> Draft -> { rows : Array Int, model : Draft }
filterRows columnCount slots level rows filteredRows draft =
    case rows of
        handle :: rest ->
            case Array.get handle draft.store of
                Just row ->
                    if not (passesFilters slots row.columnFilters) then
                        filterRows columnCount slots level rest filteredRows draft

                    else if Array.isEmpty row.subRows then
                        filterRows columnCount slots level rest (handle :: filteredRows) (addRow row.id handle draft)

                    else if level < maxLeafRowFilterDepth then
                        let
                            newHandle =
                                Array.length draft.store

                            newRow =
                                Row.new columnCount row.id row.original row.index row.depth row.parentId
                                    |> Row.setFilters row.columnFilters row.columnFiltersMeta

                            added =
                                addRow row.id
                                    newHandle
                                    { store = Array.push newRow draft.store
                                    , flatRows = draft.flatRows
                                    , rowsById = draft.rowsById
                                    }

                            below =
                                filterRows columnCount slots (level + 1) (Array.toList row.subRows) [] added
                        in
                        filterRows columnCount
                            slots
                            level
                            rest
                            (newHandle :: filteredRows)
                            { store = Row.update newHandle (Row.setSubRows below.rows) below.model.store
                            , flatRows = below.model.flatRows
                            , rowsById = below.model.rowsById
                            }

                    else
                        filterRows columnCount
                            slots
                            level
                            rest
                            (handle :: filteredRows)
                            (addSubRows row.subRows (addRow row.id handle draft))

                Nothing ->
                    filterRows columnCount slots level rest filteredRows draft

        [] ->
            { rows = fromReversed filteredRows, model = draft }


addSubRows : Array Int -> Draft -> Draft
addSubRows subRows draft =
    Array.foldl
        (\handle current ->
            case Array.get handle current.store of
                Just row ->
                    addSubRows row.subRows (addRow row.id handle current)

                Nothing ->
                    current
        )
        draft
        subRows



-- GROUPING


subRowsOf : Int -> Store -> Array Int
subRowsOf handle store =
    case Array.get handle store of
        Just row ->
            row.subRows

        Nothing ->
            Array.empty


resetRowRelationships : Int -> Maybe String -> Array Int -> Store -> Store
resetRowRelationships depth parentId rows store =
    Array.foldl
        (\handle current ->
            case Array.get handle current of
                Just row ->
                    let
                        next =
                            Array.set handle (Row.setPlace depth parentId row) current
                    in
                    if Array.isEmpty row.subRows then
                        next

                    else
                        resetRowRelationships (depth + 1) (Just row.id) row.subRows next

                Nothing ->
                    current
        )
        store
        rows


{-| Puts the leaf rows below `rows` in front of `result`, in reverse order.
-}
collectLeafRows : Store -> Array Int -> List Int -> List Int
collectLeafRows store rows result =
    Array.foldl
        (\handle leaves ->
            let
                subRows =
                    subRowsOf handle store
            in
            if Array.isEmpty subRows then
                handle :: leaves

            else
                collectLeafRows store subRows leaves
        )
        result
        rows


type alias Grouping =
    { columnCount : Int, columns : List Column, sourceRowsById : Dict String Int }


{-| The grouped model while it is built. `indexed` tells whether the rows of the first level are the
source rows in order, ungrouped and complete.
-}
type alias GroupDraft =
    { indexed : Bool, model : Draft }


grouped : List String -> RowModel -> Int -> Dict String Column -> Int -> Store -> ( Maybe RowModel, Store )
grouped grouping rowModel columnCount columnsById inputEnd store =
    if Array.isEmpty rowModel.rows || List.isEmpty grouping then
        ( Nothing, resetRowRelationships 0 Nothing rowModel.rows store )

    else
        let
            existingGrouping =
                List.filterMap (\id -> Dict.get id columnsById) grouping

            ( rows, { model } ) =
                groupUpRecursively
                    { columnCount = columnCount
                    , columns = existingGrouping
                    , sourceRowsById = rowModel.rowsById
                    }
                    0
                    Nothing
                    existingGrouping
                    rowModel.rows
                    { indexed = True
                    , model =
                        { store = Array.slice 0 inputEnd store, flatRows = [], rowsById = Dict.empty }
                    }
        in
        ( Just { rows = rows, flatRows = fromReversed model.flatRows, rowsById = model.rowsById }
        , model.store
        )


appendRow : Int -> Maybe String -> Int -> Draft -> Draft
appendRow depth parentId handle draft =
    case Array.get handle draft.store of
        Just row ->
            let
                placed =
                    Row.setPlace depth
                        (case parentId of
                            Just _ ->
                                parentId

                            Nothing ->
                                row.parentId
                        )
                        row

                added =
                    addRow row.id
                        handle
                        { store = Array.set handle placed draft.store
                        , flatRows = draft.flatRows
                        , rowsById = draft.rowsById
                        }
            in
            if Array.isEmpty row.subRows then
                added

            else
                appendRows (depth + 1) Nothing row.subRows added

        Nothing ->
            draft


appendRows : Int -> Maybe String -> Array Int -> Draft -> Draft
appendRows depth parentId rows draft =
    Array.foldl (appendRow depth parentId) draft rows


{-| The rows with one value of the grouping column, in reverse order.
-}
type alias GroupRows =
    { rows : List Int, hasSubRows : Bool }


{-| `keys` are the keys of the groups in the reverse order of their first rows.
-}
type alias Groups =
    { draft : GroupDraft, keys : List String, byKey : Dict String GroupRows }


{-| Groups the rows by the first of `columns` and what is below them by the others.
-}
groupUpRecursively : Grouping -> Int -> Maybe String -> List Column -> Array Int -> GroupDraft -> ( Array Int, GroupDraft )
groupUpRecursively grouping depth parentId columns rows draft =
    case columns of
        [] ->
            ( rows
            , { indexed = draft.indexed, model = appendRows depth Nothing rows draft.model }
            )

        column :: rest ->
            let
                groups =
                    collectGroups grouping
                        column
                        (depth == 0)
                        0
                        (Array.toList rows)
                        { draft = draft, keys = [], byKey = Dict.empty }

                ( groupRows, result ) =
                    makeGroupRows grouping depth parentId column rest groups.byKey 0 (List.reverse groups.keys) [] groups.draft
            in
            ( groupRows, result )


collectGroups : Grouping -> Column -> Bool -> Int -> List Int -> Groups -> Groups
collectGroups grouping column isRoot index rows groups =
    case rows of
        handle :: rest ->
            let
                { indexed, model } =
                    groups.draft

                ( value, store ) =
                    Row.getValue column handle model.store

                hasSubRows =
                    not (Array.isEmpty (subRowsOf handle store))

                id =
                    String.fromInt index

                isSource =
                    isRoot && indexed && Dict.get id grouping.sourceRowsById == Just handle

                draft =
                    { indexed = (isSource || not isRoot) && indexed && not hasSubRows
                    , model =
                        { store = store
                        , flatRows = model.flatRows
                        , rowsById =
                            if isSource then
                                Dict.insert id handle model.rowsById

                            else
                                model.rowsById
                        }
                    }

                key =
                    Cell.toText value
            in
            collectGroups grouping
                column
                isRoot
                (index + 1)
                rest
                (case Dict.get key groups.byKey of
                    Just group ->
                        { draft = draft
                        , keys = groups.keys
                        , byKey =
                            Dict.insert key
                                { rows = handle :: group.rows, hasSubRows = group.hasSubRows || hasSubRows }
                                groups.byKey
                        }

                    Nothing ->
                        { draft = draft
                        , keys = key :: groups.keys
                        , byKey = Dict.insert key { rows = [ handle ], hasSubRows = hasSubRows } groups.byKey
                        }
                )

        [] ->
            groups


makeGroupRows : Grouping -> Int -> Maybe String -> Column -> List Column -> Dict String GroupRows -> Int -> List String -> List Int -> GroupDraft -> ( Array Int, GroupDraft )
makeGroupRows grouping depth parentId column columns byKey index keys groupRows draft =
    case keys of
        key :: rest ->
            case Dict.get key byKey of
                Just group ->
                    let
                        ( handle, next ) =
                            makeGroupRow grouping depth parentId column columns index key group draft
                    in
                    makeGroupRows grouping depth parentId column columns byKey (index + 1) rest (handle :: groupRows) next

                Nothing ->
                    makeGroupRows grouping depth parentId column columns byKey index rest groupRows draft

        [] ->
            ( fromReversed groupRows, draft )


makeGroupRow : Grouping -> Int -> Maybe String -> Column -> List Column -> Int -> String -> GroupRows -> GroupDraft -> ( Int, GroupDraft )
makeGroupRow grouping depth parentId column columns index key group draft =
    let
        ownId =
            column.id ++ ":" ++ key

        id =
            case parentId of
                Just parent ->
                    parent ++ ">" ++ ownId

                Nothing ->
                    ownId

        rows =
            fromReversed group.rows

        handle =
            Array.length draft.model.store

        -- The group's own row comes before its sub-rows and is written after them.
        reserved =
            { store = Array.push Row.blank draft.model.store
            , flatRows = handle :: draft.model.flatRows
            , rowsById = draft.model.rowsById
            }

        ( subRows, below ) =
            case columns of
                [] ->
                    ( rows
                    , { indexed = draft.indexed
                      , model =
                            if draft.indexed then
                                Array.foldl (placeRow (depth + 1) (Just id)) reserved rows

                            else
                                appendRows (depth + 1) (Just id) rows reserved
                      }
                    )

                _ ->
                    groupUpRecursively grouping
                        (depth + 1)
                        (Just id)
                        columns
                        rows
                        { indexed = draft.indexed, model = reserved }

        store =
            below.model.store

        leafRows =
            if group.hasSubRows then
                fromReversed (collectLeafRows store rows [])

            else
                rows

        original =
            Array.get 0 leafRows
                |> Maybe.andThen (\leaf -> Array.get leaf store)
                |> Maybe.map .original
                |> Maybe.withDefault Array.empty

        row =
            Row.new grouping.columnCount id original index depth parentId
                |> Row.setGroup
                    { owner = handle
                    , groupingColumn = column
                    , groupingValue = key
                    , leafRows = leafRows
                    , grouping = grouping.columns
                    , depth = depth
                    , rows = rows
                    , subRows = subRows
                    , aggregationValuesCache = Nothing
                    }
    in
    ( handle
    , { indexed = below.indexed
      , model =
            { store = Array.set handle row store
            , flatRows = below.model.flatRows
            , rowsById = Dict.insert id handle below.model.rowsById
            }
      }
    )


{-| Places a row that `rowsById` holds already.
-}
placeRow : Int -> Maybe String -> Int -> Draft -> Draft
placeRow depth parentId handle draft =
    { store = Row.update handle (Row.setPlace depth parentId) draft.store
    , flatRows = handle :: draft.flatRows
    , rowsById = draft.rowsById
    }



-- SORTING


type alias ResolvedSort =
    { column : Column, desc : Bool }


compareRows : List ResolvedSort -> Int -> Int -> Store -> ( Int, Store )
compareRows sorting rowA rowB store =
    case sorting of
        [] ->
            ( indexOf rowA store - indexOf rowB store, store )

        { column, desc } :: rest ->
            let
                ( order, next ) =
                    if column.sortUndefined == 0 then
                        SortFns.compareByColumn column rowA rowB store

                    else
                        let
                            ( a, storeA ) =
                                Row.getValue column rowA store

                            ( b, storeB ) =
                                Row.getValue column rowB storeA
                        in
                        case a of
                            Cell.Undefined ->
                                case b of
                                    Cell.Undefined ->
                                        ( 0, storeB )

                                    _ ->
                                        ( column.sortUndefined, storeB )

                            _ ->
                                case b of
                                    Cell.Undefined ->
                                        ( -column.sortUndefined, storeB )

                                    _ ->
                                        SortFns.compareByColumn column rowA rowB storeB
            in
            if order == 0 then
                compareRows rest rowA rowB next

            else if desc /= column.invertSorting then
                ( -order, next )

            else
                ( order, next )


indexOf : Int -> Store -> Int
indexOf handle store =
    case Array.get handle store of
        Just row ->
            row.index

        Nothing ->
            0


sorted : List ColumnSort -> RowModel -> Dict String Column -> Int -> Store -> ( Maybe RowModel, Store )
sorted sorting rowModel columnsById inputEnd store =
    let
        resolvedSorting =
            List.filterMap
                (\{ id, desc } ->
                    Dict.get id columnsById |> Maybe.map (\column -> { column = column, desc = desc })
                )
                sorting
    in
    if Array.isEmpty rowModel.rows || List.isEmpty resolvedSorting then
        ( Nothing, store )

    else
        let
            result =
                sortData resolvedSorting rowModel.rows (Array.slice 0 inputEnd store)
        in
        ( Just
            { rows = result.rows
            , flatRows = fromReversed result.flatRows
            , rowsById = rowModel.rowsById
            }
        , result.store
        )


{-| Sorted rows with the flat rows below them in reverse order. `changed` tells whether any row
moved or was copied.
-}
type alias Sorted =
    { rows : Array Int, flatRows : List Int, changed : Bool, store : Store }


sortData : List ResolvedSort -> Array Int -> Store -> Sorted
sortData sorting rows store =
    let
        original =
            Array.toList rows

        ( sortedRows, _, next ) =
            mergeSort sorting (Array.length rows) original store
    in
    sortSubRows sorting sortedRows original [] [] False next


{-| Sorts the sub-rows of the sorted rows. A row whose sub-rows changed is replaced with a copy.
-}
sortSubRows : List ResolvedSort -> List Int -> List Int -> List Int -> List Int -> Bool -> Store -> Sorted
sortSubRows sorting sortedRows originalRows rows flatRows changed store =
    case sortedRows of
        handle :: rest ->
            let
                ( moved, originalRest ) =
                    case originalRows of
                        original :: others ->
                            ( original - handle /= 0, others )

                        [] ->
                            ( True, [] )

                subRows =
                    subRowsOf handle store
            in
            if Array.isEmpty subRows then
                sortSubRows sorting rest originalRest (handle :: rows) (handle :: flatRows) (changed || moved) store

            else
                let
                    below =
                        sortData sorting subRows store
                in
                if below.changed then
                    let
                        cloned =
                            Array.length below.store
                    in
                    sortSubRows sorting
                        rest
                        originalRest
                        (cloned :: rows)
                        (below.flatRows ++ (cloned :: flatRows))
                        True
                        (clone handle below.rows below.store)

                else
                    sortSubRows sorting
                        rest
                        originalRest
                        (handle :: rows)
                        (below.flatRows ++ (handle :: flatRows))
                        (changed || moved)
                        below.store

        [] ->
            { rows = fromReversed rows, flatRows = flatRows, changed = changed, store = store }


{-| Appends a copy of a row with other sub-rows. Its group still names the owner of the caches.
-}
clone : Int -> Array Int -> Store -> Store
clone handle subRows store =
    case Array.get handle store of
        Just row ->
            Array.push (Row.setSubRows subRows row) store

        Nothing ->
            store


{-| Sorts the first `count` rows; also returns the other rows. `List.sortWith` cannot pass the store
from one comparison to the next, and a comparison may fill caches.
-}
mergeSort : List ResolvedSort -> Int -> List Int -> Store -> ( List Int, List Int, Store )
mergeSort sorting count rows store =
    if count <= 1 then
        case rows of
            row :: rest ->
                if count == 1 then
                    ( [ row ], rest, store )

                else
                    ( [], rows, store )

            [] ->
                ( [], [], store )

    else
        let
            half =
                count // 2

            ( left, afterLeft, storeLeft ) =
                mergeSort sorting half rows store

            ( right, rest, storeRight ) =
                mergeSort sorting (count - half) afterLeft storeLeft

            ( reversed, next ) =
                merge sorting left right [] storeRight
        in
        ( List.reverse reversed, rest, next )


{-| Merges two sorted lists into a list in reverse order.
-}
merge : List ResolvedSort -> List Int -> List Int -> List Int -> Store -> ( List Int, Store )
merge sorting left right result store =
    case left of
        [] ->
            ( prepend right result, store )

        rowA :: restA ->
            case right of
                [] ->
                    ( prepend left result, store )

                rowB :: restB ->
                    let
                        ( order, next ) =
                            compareRows sorting rowA rowB store
                    in
                    if order <= 0 then
                        merge sorting restA right (rowA :: result) next

                    else
                        merge sorting left restB (rowB :: result) next


prepend : List a -> List a -> List a
prepend items result =
    case items of
        item :: rest ->
            prepend rest (item :: result)

        [] ->
            result



-- EXPANDING


expanded : Expanded -> RowModel -> Store -> Maybe RowModel
expanded state rowModel store =
    let
        nothingExpanded =
            case state of
                All ->
                    False

                Rows ids ->
                    Dict.isEmpty ids
    in
    if Array.isEmpty rowModel.rows || nothingExpanded then
        Nothing

    else
        Just
            { rows = fromReversed (expandRows state store rowModel.rows [])
            , flatRows = rowModel.flatRows
            , rowsById = rowModel.rowsById
            }


expandRows : Expanded -> Store -> Array Int -> List Int -> List Int
expandRows state store rows result =
    Array.foldl
        (\handle current ->
            case Array.get handle store of
                Just row ->
                    if not (Array.isEmpty row.subRows) && isExpanded state row then
                        expandRows state store row.subRows (handle :: current)

                    else
                        handle :: current

                Nothing ->
                    current
        )
        result
        rows


isExpanded : Expanded -> Row -> Bool
isExpanded state row =
    case state of
        All ->
            True

        Rows ids ->
            Maybe.withDefault False (Dict.get row.id ids)



-- PAGINATION


paginated : RowModel -> Pagination -> Store -> Maybe RowModel
paginated rowModel { pageIndex, pageSize } store =
    if Array.isEmpty rowModel.rows then
        Nothing

    else
        let
            start =
                pageSize * pageIndex

            rows =
                Array.slice start (start + pageSize) rowModel.rows
        in
        Just
            { rows = rows
            , flatRows = fromReversed (flattenRows store rows { seen = Set.empty, flatRows = [] }).flatRows
            , rowsById = rowModel.rowsById
            }


type alias Page =
    { seen : Set String, flatRows : List Int }


flattenRows : Store -> Array Int -> Page -> Page
flattenRows store rows page =
    Array.foldl
        (\handle current ->
            case Array.get handle store of
                Just row ->
                    if Set.member row.id current.seen then
                        current

                    else
                        flattenRows store
                            row.subRows
                            { seen = Set.insert row.id current.seen, flatRows = handle :: current.flatRows }

                Nothing ->
                    current
        )
        page
        rows
