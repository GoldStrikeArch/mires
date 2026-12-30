module Store exposing (Action(..), Env, Row, Table, emptyTable, reduce, sample, seed)

{-| The table's state: js-framework-benchmark's row data, seeded, with more kinds of reorder.
-}

import Array exposing (Array)
import Random exposing (Seed)


type alias Row =
    { id : Int, label : String }


type alias Table =
    { rows : Array Row, selected : Int }


type Action
    = Create Int
    | Append Int
    | Update
    | Edit
    | Shuffle
    | Swap
    | Insert
    | Drop
    | Reverse
    | Clear
    | Remove Int
    | Select Int


{-| Where the next random number and the next id come from.
-}
type alias Env =
    { random : Seed, nextId : Int }


seed : Int -> Int -> Env
seed value firstId =
    { random = Random.seed value, nextId = firstId }


emptyTable : Table
emptyTable =
    { rows = Array.empty, selected = 0 }


below : Int -> Env -> ( Int, Env )
below limit env =
    let
        ( value, random ) =
            Random.below limit env.random
    in
    ( value, { env | random = random } )


adjectives : Array String
adjectives =
    Array.fromList
        [ "pretty", "large", "big", "small", "tall", "short", "long", "handsome", "plain", "quaint", "clean"
        , "elegant", "easy", "angry", "crazy", "helpful", "mushy", "odd", "unsightly", "adorable", "important"
        , "inexpensive", "cheap", "expensive", "fancy", "naïve"
        ]


colors : Array String
colors =
    Array.fromList
        [ "red", "yellow", "blue", "green", "pink", "brown", "purple", "brown", "white", "black", "orange", "紫色" ]


nouns : Array String
nouns =
    Array.fromList
        [ "table", "chair", "house", "bbq", "desk", "car", "pony", "cookie", "sandwich", "burger", "pizza", "mouse"
        , "keyboard", "🦊"
        ]


pick : Array String -> Env -> ( String, Env )
pick words env =
    below (Array.length words) env
        |> Tuple.mapFirst (\index -> Array.get index words |> Maybe.withDefault "")


label : Env -> ( String, Env )
label env =
    let
        ( adjective, env1 ) =
            pick adjectives env

        ( color, env2 ) =
            pick colors env1

        ( noun, env3 ) =
            pick nouns env2
    in
    ( adjective ++ " " ++ color ++ " " ++ noun, env3 )


createRow : Env -> ( Row, Env )
createRow env =
    label { env | nextId = env.nextId + 1 } |> Tuple.mapFirst (Row env.nextId)


pushRows : Int -> Array Row -> Env -> ( Array Row, Env )
pushRows count rows env =
    if count <= 0 then
        ( rows, env )

    else
        let
            ( row, next ) =
                createRow env
        in
        pushRows (count - 1) (Array.push row rows) next


swap : Int -> Int -> Array a -> Array a
swap i j items =
    case ( Array.get i items, Array.get j items ) of
        ( Just a, Just b ) ->
            items |> Array.set i b |> Array.set j a

        _ ->
            items


shuffled : Array a -> Env -> ( Array a, Env )
shuffled items =
    shuffleTo (Array.length items - 1) items


shuffleTo : Int -> Array a -> Env -> ( Array a, Env )
shuffleTo i items env =
    if i > 0 then
        let
            ( j, next ) =
                below (i + 1) env
        in
        shuffleTo (i - 1) (swap i j items) next

    else
        ( items, env )


sample : Array a -> Int -> Env -> ( Array a, Env )
sample items least env =
    let
        ( mixed, env1 ) =
            shuffled items env

        ( extra, env2 ) =
            below (Array.length items - least + 1) env1
    in
    ( Array.slice 0 (least + extra) mixed, env2 )


editRows : Int -> Array Row -> Env -> ( Array Row, Env )
editRows edits rows env =
    if edits > 0 then
        let
            ( index, env1 ) =
                below (Array.length rows) env

            ( text, env2 ) =
                label env1

            edited =
                case Array.get index rows of
                    Just row ->
                        Array.set index { row | label = text } rows

                    Nothing ->
                        rows
        in
        editRows (edits - 1) edited env2

    else
        ( rows, env )


swapped : Array Row -> Env -> ( Array Row, Env )
swapped rows env =
    if Array.length rows < 2 then
        ( rows, env )

    else
        let
            ( i, env1 ) =
                below (Array.length rows) env

            ( j, env2 ) =
                below (Array.length rows) env1
        in
        ( swap i j rows, env2 )


inserted : Array Row -> Env -> ( Array Row, Env )
inserted rows env =
    let
        step row ( out, before ) =
            let
                ( roll, rolled ) =
                    below 10 before

                ( grown, after ) =
                    pushRows
                        (if roll == 0 then
                            1

                         else
                            0
                        )
                        out
                        rolled
            in
            ( Array.push row grown, after )

        ( all, last ) =
            Array.foldl step ( Array.empty, env ) rows
    in
    pushRows 1 all last


dropped : Array Row -> Env -> ( Array Row, Env )
dropped rows env =
    let
        step row ( kept, before ) =
            let
                ( roll, after ) =
                    below 10 before
            in
            if roll == 0 then
                ( kept, after )

            else
                ( Array.push row kept, after )
    in
    Array.foldl step ( Array.empty, env ) rows


updated : Int -> Row -> Row
updated index row =
    if modBy 10 index == 0 then
        { row | label = row.label ++ " !!!" }

    else
        row


reduce : Action -> Table -> Env -> ( Table, Env )
reduce action table env =
    let
        withRows =
            Tuple.mapFirst (\rows -> { table | rows = rows })
    in
    case action of
        Create count ->
            pushRows count Array.empty env |> Tuple.mapFirst (\rows -> { rows = rows, selected = 0 })

        Append count ->
            withRows (pushRows count table.rows env)

        Update ->
            withRows ( Array.indexedMap updated table.rows, env )

        Edit ->
            withRows (editRows (ceiling (toFloat (Array.length table.rows) / 10)) table.rows env)

        Shuffle ->
            withRows (shuffled table.rows env)

        Swap ->
            withRows (swapped table.rows env)

        Insert ->
            withRows (inserted table.rows env)

        Drop ->
            withRows (dropped table.rows env)

        Reverse ->
            withRows ( Array.foldl (::) [] table.rows |> Array.fromList, env )

        Clear ->
            ( emptyTable, env )

        Remove id ->
            withRows ( Array.filter (\row -> row.id /= id) table.rows, env )

        Select id ->
            ( { table | selected = id }, env )
