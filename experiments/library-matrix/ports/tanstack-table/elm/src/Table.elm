module Table exposing
    ( Table
    , getFilteredRowModel
    , getGroupedRowModel
    , getPrePaginatedRowModel
    , getRowModel
    , getSortedRowModel
    , init
    , setColumnFilters
    , setExpanded
    , setGlobalFilter
    , setGrouping
    , setPagination
    , setSorting
    )

{-| The table: its state slices and the memoised pipeline of row models.

The original memoises on the identity of its inputs. Elm has no identity, so each state slice and
each row model carries a version, which is new whenever the original would have a new object.

-}

import Array exposing (Array)
import Cell exposing (Cell)
import Dict exposing (Dict)
import FilterFns
import Row exposing (Column, Store)
import RowModels exposing (ColumnFilter, ColumnSort, Expanded(..), Pagination, RowModel)


type alias Versioned a =
    { version : Int, value : a }


{-| The last result of a function, and the versions of the inputs it came from.
-}
type alias Memo a =
    { a : Int, b : Int, c : Int, result : Versioned a }


{-| `coreEnd`, `filteredEnd` and `groupedEnd` are the sizes of the store after those models were
made. The rows behind them belong to later models and are dropped when such a model is made again.
-}
type alias Table =
    { data : List (Array Cell)
    , columns : List Column
    , columnCount : Int
    , columnsById : Dict String Column
    , store : Store
    , coreEnd : Int
    , filteredEnd : Int
    , groupedEnd : Int
    , nextVersion : Int
    , sorting : Versioned (List ColumnSort)
    , columnFilters : Versioned (List ColumnFilter)
    , globalFilter : Versioned (Maybe String)
    , grouping : Versioned (List String)
    , expanded : Versioned Expanded
    , pagination : Versioned Pagination
    , leafColumns : Maybe (Memo (List Column))
    , leafColumnsById : Maybe (Memo (Dict String Column))
    , core : Maybe (Versioned RowModel)
    , filtered : Maybe (Memo RowModel)
    , grouped : Maybe (Memo RowModel)
    , sorted : Maybe (Memo RowModel)
    , expandedRows : Maybe (Memo RowModel)
    , paginated : Maybe (Memo RowModel)
    }


byId : List Column -> Dict String Column
byId columns =
    List.foldl (\column -> Dict.insert column.id column) Dict.empty columns


init : List (Array Cell) -> List Column -> Pagination -> Table
init data columns pagination =
    { data = data
    , columns = columns
    , columnCount = List.length columns
    , columnsById = byId columns
    , store = Array.empty
    , coreEnd = 0
    , filteredEnd = 0
    , groupedEnd = 0
    , nextVersion = 1
    , sorting = { version = 0, value = [] }
    , columnFilters = { version = 0, value = [] }
    , globalFilter = { version = 0, value = Nothing }
    , grouping = { version = 0, value = [] }
    , expanded = { version = 0, value = Rows Dict.empty }
    , pagination = { version = 0, value = pagination }
    , leafColumns = Nothing
    , leafColumnsById = Nothing
    , core = Nothing
    , filtered = Nothing
    , grouped = Nothing
    , sorted = Nothing
    , expandedRows = Nothing
    , paginated = Nothing
    }


recall : Int -> Int -> Int -> Maybe (Memo a) -> Maybe (Versioned a)
recall a b c memo =
    case memo of
        Just last ->
            if last.a == a && last.b == b && last.c == c then
                Just last.result

            else
                Nothing

        Nothing ->
            Nothing


remember : Int -> Int -> Int -> Versioned a -> Maybe (Memo a)
remember a b c result =
    Just { a = a, b = b, c = c, result = result }


{-| A new model with the next version, or the input model with its own version.
-}
versioned : Table -> Versioned RowModel -> Maybe RowModel -> Versioned RowModel
versioned table input model =
    case model of
        Just value ->
            { version = table.nextVersion, value = value }

        Nothing ->
            input


{-| The size of the store when a model was complete. The input model as result adds no rows.
-}
endOf : Int -> Maybe RowModel -> Store -> Int
endOf inputEnd model store =
    case model of
        Just _ ->
            Array.length store

        Nothing ->
            inputEnd


{-| The leaf columns in display order: the grouped ones first.
-}
getAllLeafColumns : Table -> ( Versioned (List Column), Table )
getAllLeafColumns table =
    let
        grouping =
            table.grouping
    in
    case recall grouping.version 0 0 table.leafColumns of
        Just columns ->
            ( columns, table )

        Nothing ->
            let
                isOther column =
                    not (List.member column.id grouping.value)

                columns =
                    { version = table.nextVersion
                    , value =
                        if List.isEmpty grouping.value then
                            table.columns

                        else
                            List.filterMap (\id -> Dict.get id table.columnsById) grouping.value
                                ++ List.filter isOther table.columns
                    }
            in
            ( columns
            , { table
                | leafColumns = remember grouping.version 0 0 columns
                , nextVersion = table.nextVersion + 1
              }
            )


getAllLeafColumnsById : Table -> ( Dict String Column, Table )
getAllLeafColumnsById table =
    let
        ( leafColumns, next ) =
            getAllLeafColumns table
    in
    case recall leafColumns.version 0 0 next.leafColumnsById of
        Just columns ->
            ( columns.value, next )

        Nothing ->
            let
                columns =
                    { version = next.nextVersion, value = byId leafColumns.value }
            in
            ( columns.value
            , { next
                | leafColumnsById = remember leafColumns.version 0 0 columns
                , nextVersion = next.nextVersion + 1
              }
            )



-- ROW MODELS


getCoreRowModel : Table -> ( Versioned RowModel, Table )
getCoreRowModel table =
    case table.core of
        Just model ->
            ( model, table )

        Nothing ->
            let
                ( rowModel, store ) =
                    RowModels.core table.columnCount table.data

                model =
                    { version = table.nextVersion, value = rowModel }
            in
            ( model
            , { table
                | store = store
                , coreEnd = Array.length store
                , core = Just model
                , nextVersion = table.nextVersion + 1
              }
            )


getFilteredRowModel : Table -> ( Versioned RowModel, Table )
getFilteredRowModel table =
    let
        ( input, afterInput ) =
            getCoreRowModel table

        { columnFilters, globalFilter } =
            table
    in
    case recall input.version columnFilters.version globalFilter.version afterInput.filtered of
        Just model ->
            ( model, afterInput )

        Nothing ->
            let
                ( leafColumns, next ) =
                    getAllLeafColumns afterInput

                ( rowModel, store ) =
                    RowModels.filtered input.value
                        columnFilters.value
                        (Maybe.withDefault "" globalFilter.value)
                        leafColumns.value
                        next.columnsById
                        next.coreEnd
                        next.store

                model =
                    versioned next input rowModel
            in
            ( model
            , { next
                | store = store
                , filteredEnd = endOf next.coreEnd rowModel store
                , filtered = remember input.version columnFilters.version globalFilter.version model
                , nextVersion = next.nextVersion + 1
              }
            )


getGroupedRowModel : Table -> ( Versioned RowModel, Table )
getGroupedRowModel table =
    let
        ( input, next ) =
            getFilteredRowModel table

        grouping =
            table.grouping
    in
    case recall grouping.version input.version 0 next.grouped of
        Just model ->
            ( model, next )

        Nothing ->
            let
                ( rowModel, store ) =
                    RowModels.grouped grouping.value
                        input.value
                        next.columnCount
                        next.columnsById
                        next.filteredEnd
                        next.store

                model =
                    versioned next input rowModel
            in
            ( model
            , { next
                | store = store
                , groupedEnd = endOf next.filteredEnd rowModel store
                , grouped = remember grouping.version input.version 0 model
                , nextVersion = next.nextVersion + 1
              }
            )


getSortedRowModel : Table -> ( Versioned RowModel, Table )
getSortedRowModel table =
    let
        ( input, next ) =
            getGroupedRowModel table

        sorting =
            table.sorting
    in
    case recall sorting.version input.version 0 next.sorted of
        Just model ->
            ( model, next )

        Nothing ->
            let
                ( rowModel, store ) =
                    RowModels.sorted sorting.value
                        input.value
                        next.columnsById
                        next.groupedEnd
                        next.store

                model =
                    versioned next input rowModel
            in
            ( model
            , { next
                | store = store
                , sorted = remember sorting.version input.version 0 model
                , nextVersion = next.nextVersion + 1
              }
            )


getPrePaginatedRowModel : Table -> ( Versioned RowModel, Table )
getPrePaginatedRowModel table =
    let
        ( input, next ) =
            getSortedRowModel table

        expanded =
            table.expanded
    in
    case recall expanded.version input.version 0 next.expandedRows of
        Just model ->
            ( model, next )

        Nothing ->
            let
                model =
                    versioned next input (RowModels.expanded expanded.value input.value next.store)
            in
            ( model
            , { next
                | expandedRows = remember expanded.version input.version 0 model
                , nextVersion = next.nextVersion + 1
              }
            )


getRowModel : Table -> ( Versioned RowModel, Table )
getRowModel table =
    let
        ( input, next ) =
            getPrePaginatedRowModel table

        pagination =
            table.pagination
    in
    case recall input.version pagination.version 0 next.paginated of
        Just model ->
            ( model, next )

        Nothing ->
            let
                model =
                    versioned next input (RowModels.paginated input.value pagination.value next.store)
            in
            ( model
            , { next
                | paginated = remember input.version pagination.version 0 model
                , nextVersion = next.nextVersion + 1
              }
            )



-- SETTERS
-- A slice that is equal to the current one leaves the current one, with its version, in place.


replace : Table -> a -> Versioned a -> Versioned a
replace table value slice =
    if slice.value == value then
        slice

    else
        { version = table.nextVersion, value = value }


setSorting : List ColumnSort -> Table -> Table
setSorting sorting table =
    { table | sorting = replace table sorting table.sorting, nextVersion = table.nextVersion + 1 }


setColumnFilters : (List ColumnFilter -> List ColumnFilter) -> Table -> Table
setColumnFilters updater table =
    let
        ( columnsById, next ) =
            getAllLeafColumnsById table

        isKept { id, value } =
            not (Dict.member id columnsById && FilterFns.autoRemove value)

        columnFilters =
            List.filter isKept (updater next.columnFilters.value)
    in
    { next
        | columnFilters = replace next columnFilters next.columnFilters
        , nextVersion = next.nextVersion + 1
    }


setGlobalFilter : Maybe String -> Table -> Table
setGlobalFilter globalFilter table =
    { table
        | globalFilter = replace table globalFilter table.globalFilter
        , nextVersion = table.nextVersion + 1
    }


setGrouping : List String -> Table -> Table
setGrouping grouping table =
    { table | grouping = replace table grouping table.grouping, nextVersion = table.nextVersion + 1 }


{-| The expanded state is replaced without a comparison, as upstream, where only `true` on `true` is
no change.
-}
setExpanded : Expanded -> Table -> Table
setExpanded expanded table =
    case ( table.expanded.value, expanded ) of
        ( All, All ) ->
            table

        _ ->
            { table
                | expanded = { version = table.nextVersion, value = expanded }
                , nextVersion = table.nextVersion + 1
            }


setPagination : Pagination -> Table -> Table
setPagination pagination table =
    { table
        | pagination = replace table pagination table.pagination
        , nextVersion = table.nextVersion + 1
    }
