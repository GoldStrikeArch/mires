port module Main exposing (main)

{-| The seeded program of libraries/tanstack-table/reference.mjs. The JS host (js/index.js) sends
the input through the `request` port and returns what comes back through `response`.
-}

import Array exposing (Array)
import Bitwise
import Cell exposing (Cell(..))
import Dict
import FilterFns exposing (FilterValue(..))
import Json.Decode as D
import Json.Encode as E
import Platform
import Random
import Row exposing (AggregationFn(..), Column, FilterFn(..), SortFn(..))
import RowModels exposing (Expanded(..))
import Table exposing (Table)


port request : (D.Value -> msg) -> Sub msg


port response : E.Value -> Cmd msg


type alias Input =
    { seed : Int
    , salt : Int
    , rows : Int
    , pageSize : Int
    , repeat : Int
    , script : List String
    , detail : Bool
    }


decoder : D.Decoder Input
decoder =
    D.map7 Input
        (D.field "seed" D.int)
        (D.field "salt" D.int)
        (D.field "rows" D.int)
        (D.field "pageSize" D.int)
        (D.field "repeat" D.int)
        (D.field "script" (D.list D.string))
        (D.field "detail" D.bool)


{-| `(Math.imul(hash, 31) + value) | 0` for a value that may be fractional.
-}
mix : Int -> Float -> Int
mix hash value =
    truncate (toFloat (Bitwise.or 0 (hash * 31)) + value)


mixText : Int -> String -> Int
mixText hash text =
    String.foldl (\char current -> Bitwise.or 0 (current * 31 + Char.toCode char)) hash text



-- RANDOM CHOICES


{-| A random integer below `n`, and the next seed.
-}
int : Int -> Int -> ( Int, Int )
int n seed =
    let
        next =
            Random.advance seed
    in
    ( floor (Random.draw next * toFloat n), next )


pick : a -> Array a -> Int -> ( a, Int )
pick default items seed =
    let
        ( index, next ) =
            int (Array.length items) seed
    in
    ( Maybe.withDefault default (Array.get index items), next )


pickText : Array String -> Int -> ( String, Int )
pickText =
    pick ""


firstNames : Array String
firstNames =
    Array.fromList
        [ "Ada", "Alan", "Barbara", "Claude", "Dennis", "Donald", "Edsger", "Frances", "Grace", "Guido", "Hedy", "Jean", "John", "Karen", "Katherine", "Ken", "Leslie", "Linus", "Margaret", "Niklaus", "Radia", "Robin", "Shafi", "Tony" ]


lastNames : Array String
lastNames =
    Array.fromList
        [ "Allen", "Backus", "Dijkstra", "Goldwasser", "Hamilton", "Hoare", "Hopper", "Johnson", "Kernighan", "Knuth", "Lamarr", "Lamport", "Liskov", "Lovelace", "Milner", "Perlman", "Ritchie", "Shannon", "Thompson", "Torvalds", "Turing", "Wirth" ]


statuses : Array String
statuses =
    Array.fromList [ "relationship", "complicated", "single" ]


regions : Array String
regions =
    Array.fromList [ "north", "south", "east", "west", "central", "coast", "island" ]


searches : Array String
searches =
    Array.fromList [ "an", "er", "th", "on", "li", "gr", "zz", "a1", "7" ]


groupings : Array (List String)
groupings =
    Array.fromList
        [ [ "status" ], [ "region" ], [ "region", "status" ], [ "status", "region", "firstName" ] ]


columns : List Column
columns =
    [ column 0 "firstName" SortText IncludesString UniqueCount True
    , column 1 "lastName" SortText IncludesString Count True
    , column 2 "code" SortAlphanumeric StartsWith First True
    , column 3 "age" SortBasic InNumberRange Mean False
    , column 4 "visits" SortBasic InNumberRange Sum False
    , column 5 "progress" SortBasic InNumberRange Median False
    , column 6 "status" SortText EqualsString Count True
    , column 7 "region" SortText EqualsString Max True
    ]


column : Int -> String -> SortFn -> FilterFn -> AggregationFn -> Bool -> Column
column index id sortFn filterFn aggregationFn enableGlobalFilter =
    { index = index
    , id = id
    , sortFn = sortFn
    , filterFn = filterFn
    , aggregationFn = aggregationFn
    , enableGlobalFilter = enableGlobalFilter
    , sortUndefined = 1
    , invertSorting = False
    }


columnIds : Array String
columnIds =
    Array.fromList (List.map .id columns)


columnId : Int -> String
columnId index =
    Maybe.withDefault "" (Array.get index columnIds)


{-| One value per column, in the order of `columns`.
-}
makePerson : Int -> ( Array Cell, Int )
makePerson seed0 =
    let
        ( firstName, seed1 ) =
            pickText firstNames seed0

        ( lastName, seed2 ) =
            pickText lastNames seed1

        ( letter, seed3 ) =
            int 8 seed2

        ( major, seed4 ) =
            int 400 seed3

        ( minor, seed5 ) =
            int 30 seed4

        ( missing, seed6 ) =
            int 40 seed5

        ( age, seed7 ) =
            if missing == 0 then
                ( Undefined, seed6 )

            else
                Tuple.mapFirst (\years -> Number (toFloat (18 + years))) (int 60 seed6)

        ( visits, seed8 ) =
            int 1000 seed7

        ( progress, seed9 ) =
            int 10000 seed8

        ( status, seed10 ) =
            pickText statuses seed9

        ( region, seed11 ) =
            pickText regions seed10
    in
    ( Array.fromList
        [ Text firstName
        , Text lastName
        , Text (String.slice letter (letter + 1) "abcdefgh" ++ String.fromInt major ++ "-" ++ String.fromInt minor)
        , age
        , Number (toFloat visits)
        , Number (toFloat progress / 100)
        , Text status
        , Text region
        ]
    , seed11
    )


makePeople : Int -> Int -> List (Array Cell) -> List (Array Cell)
makePeople count seed people =
    if count == 0 then
        List.reverse people

    else
        let
            ( person, next ) =
                makePerson seed
        in
        makePeople (count - 1) next (person :: people)


filterValue : String -> Int -> ( FilterValue, Int )
filterValue id seed =
    case id of
        "firstName" ->
            pickText firstNames seed |> Tuple.mapFirst (String.slice 0 2 >> Search)

        "lastName" ->
            pickText lastNames seed |> Tuple.mapFirst (String.slice 1 3 >> Search)

        "code" ->
            let
                ( letter, seed1 ) =
                    int 8 seed

                ( digit, seed2 ) =
                    int 9 seed1
            in
            ( Search (String.slice letter (letter + 1) "ABCDEFGH" ++ String.fromInt (1 + digit)), seed2 )

        "age" ->
            let
                ( low, seed1 ) =
                    int 40 seed

                ( width, seed2 ) =
                    int 30 seed1
            in
            ( Range (toFloat (18 + low)) (toFloat (18 + low + 5 + width)), seed2 )

        "visits" ->
            int 700 seed |> Tuple.mapFirst (\low -> Range (toFloat (low + 300)) (toFloat low))

        "progress" ->
            int 60 seed |> Tuple.mapFirst (\low -> Range (toFloat low + 0.5) (toFloat low + 40.25))

        "status" ->
            pickText statuses seed |> Tuple.mapFirst Search

        _ ->
            pickText regions seed |> Tuple.mapFirst Search



-- THE PROGRAM


{-| `out` holds the steps in reverse order.
-}
type alias State =
    { table : Table, seed : Int, hash : Int, out : List E.Value }


act : Input -> String -> State -> State
act input op state =
    let
        -- Every change but paging returns to the first page, as a grid does.
        table =
            if op == "page" then
                state.table

            else
                Table.setPagination { pageIndex = 0, pageSize = input.pageSize } state.table

        become ( value, seed ) set =
            { state | table = set value table, seed = seed }
    in
    case op of
        "sort" ->
            become (columnSort 0 (int 8 state.seed)) (\sort -> Table.setSorting [ sort ])

        "multisort" ->
            let
                ( first, seed1 ) =
                    int 8 state.seed

                ( firstSort, seed2 ) =
                    columnSort 0 ( first, seed1 )
            in
            become (columnSort (first + 1) (int 7 seed2)) (\second -> Table.setSorting [ firstSort, second ])

        "unsort" ->
            { state | table = Table.setSorting [] table }

        "filter" ->
            become (columnFilter state.seed) (\filter -> Table.setColumnFilters (\_ -> [ filter ]))

        "narrow" ->
            become (columnFilter state.seed)
                (\filter ->
                    Table.setColumnFilters (\old -> List.filter (\{ id } -> id /= filter.id) old ++ [ filter ])
                )

        "unfilter" ->
            { state | table = Table.setColumnFilters (\_ -> []) table }

        "search" ->
            become (pickText searches state.seed) (Just >> Table.setGlobalFilter)

        "unsearch" ->
            { state | table = Table.setGlobalFilter Nothing table }

        "group" ->
            become (pick [] groupings state.seed) Table.setGrouping

        "ungroup" ->
            { state | table = Table.setGrouping [] table }

        "expand" ->
            { state | table = Table.setExpanded All table }

        "open" ->
            let
                ( model, next ) =
                    Table.getSortedRowModel table

                ids =
                    Array.slice 0 5 model.value.rows
                        |> Array.toList
                        |> List.filterMap (\handle -> Array.get handle next.store)
                        |> List.map (\row -> ( row.id, True ))
            in
            { state | table = Table.setExpanded (Rows (Dict.fromList ids)) next }

        "collapse" ->
            { state | table = Table.setExpanded (Rows Dict.empty) table }

        "page" ->
            let
                ( model, next ) =
                    Table.getPrePaginatedRowModel table

                pages =
                    ceiling (toFloat (Array.length model.value.rows) / toFloat input.pageSize)

                ( pageIndex, seed ) =
                    int (max pages 1) state.seed
            in
            { state
                | table = Table.setPagination { pageIndex = pageIndex, pageSize = input.pageSize } next
                , seed = seed
            }

        _ ->
            { state | table = table }


columnSort : Int -> ( Int, Int ) -> ( RowModels.ColumnSort, Int )
columnSort offset ( index, seed ) =
    int 2 seed |> Tuple.mapFirst (\desc -> { id = columnId (modBy 8 (offset + index)), desc = desc == 1 })


columnFilter : Int -> ( RowModels.ColumnFilter, Int )
columnFilter seed =
    let
        ( index, next ) =
            int 8 seed

        id =
            columnId index
    in
    filterValue id next |> Tuple.mapFirst (\value -> { id = id, value = value })


{-| Reads every cell of the visible page, and reports on the step.
-}
render : Input -> String -> State -> State
render input op state =
    let
        ( rowModel, table1 ) =
            Table.getRowModel state.table

        model =
            rowModel.value

        page =
            Array.foldl (renderRow input.detail)
                { store = table1.store, hash = state.hash, lines = [] }
                model.rows

        ( filtered, table2 ) =
            Table.getFilteredRowModel { table1 | store = page.store }

        ( grouped, table3 ) =
            Table.getGroupedRowModel table2

        ( prePaginated, table4 ) =
            Table.getPrePaginatedRowModel table3

        step =
            [ E.string op
            , E.int (Array.length filtered.value.flatRows)
            , E.int (Array.length grouped.value.rows)
            , E.int (Array.length prePaginated.value.rows)
            , E.int (Array.length model.rows)
            , E.int (Array.length model.flatRows)
            , E.int page.hash
            ]
    in
    { table = table4
    , seed = state.seed
    , hash = page.hash
    , out =
        E.list identity
            (if input.detail then
                step ++ [ E.list identity (List.reverse page.lines) ]

             else
                step
            )
            :: state.out
    }


type alias Page =
    { store : Row.Store, hash : Int, lines : List E.Value }


renderRow : Bool -> Int -> Page -> Page
renderRow detail handle page =
    case Array.get handle page.store of
        Just row ->
            let
                line =
                    renderCells detail handle columns page.store (mix (mixText page.hash row.id) (toFloat row.depth)) []
            in
            { store = line.store
            , hash = line.hash
            , lines =
                if detail then
                    E.list identity
                        (E.string row.id
                            :: E.int row.depth
                            :: E.int (Array.length row.subRows)
                            :: List.reverse line.lines
                        )
                        :: page.lines

                else
                    page.lines
            }

        Nothing ->
            page


renderCells : Bool -> Int -> List Column -> Row.Store -> Int -> List E.Value -> Page
renderCells detail handle rest store hash cells =
    case rest of
        first :: others ->
            let
                ( value, next ) =
                    Row.getValue first handle store
            in
            renderCells detail
                handle
                others
                next
                (case value of
                    Text text ->
                        mixText hash text

                    Number number ->
                        mix hash number

                    _ ->
                        hash
                )
                (if detail then
                    encodeCell value :: cells

                 else
                    cells
                )

        [] ->
            { store = store, hash = hash, lines = cells }


encodeCell : Cell -> E.Value
encodeCell cell =
    case cell of
        Text text ->
            E.string text

        Number number ->
            E.float number

        _ ->
            E.null


run : Input -> E.Value
run input =
    let
        data =
            makePeople input.rows (input.seed + input.salt) []

        start =
            { table = Table.init data columns { pageIndex = 0, pageSize = input.pageSize }
            , seed = input.seed
            , hash = 0
            , out = []
            }

        script =
            List.concat (List.repeat input.repeat input.script)
    in
    List.foldl (\op state -> render input op (act input op state)) (render input "mount" start) script
        |> .out
        |> List.reverse
        |> E.list identity


main : Program () () D.Value
main =
    Platform.worker
        { init = \_ -> ( (), Cmd.none )
        , update =
            \value model ->
                ( model
                , case D.decodeValue decoder value of
                    Ok input ->
                        response (E.object [ ( "ok", run input ) ])

                    Err error ->
                        response (E.object [ ( "error", E.string (D.errorToString error) ) ])
                )
        , subscriptions = \_ -> request identity
        }
