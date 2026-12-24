port module Main exposing (main)

{-| The seeded program of libraries/rbush/reference.mjs. The JS host (js/index.js) sends the input
through the `request` port and returns what comes back through `response`.
-}

import Array exposing (Array)
import Bitwise
import Json.Decode as D
import Json.Encode as E
import Platform
import RBush exposing (Children(..), Item, Node, Tree)
import Random


port request : (D.Value -> msg) -> Sub msg


port response : E.Value -> Cmd msg


type alias Input =
    { seed : Int
    , salt : Float
    , maxEntries : Int
    , world : Float
    , size : Float
    , loads : List Int
    , rounds : Int
    , inserts : Int
    , removes : Int
    , searches : Int
    , collides : Int
    , query : Float
    , detail : Bool
    }


decoder : D.Decoder Input
decoder =
    let
        field name fieldDecoder =
            D.map2 (|>) (D.field name fieldDecoder)
    in
    D.succeed Input
        |> field "seed" D.int
        |> field "salt" D.float
        |> field "maxEntries" D.int
        |> field "world" D.float
        |> field "size" D.float
        |> field "loads" (D.list D.int)
        |> field "rounds" D.int
        |> field "inserts" D.int
        |> field "removes" D.int
        |> field "searches" D.int
        |> field "collides" D.int
        |> field "query" D.float
        |> field "detail" D.bool


{-| What changes from operation to operation: the generator's state, the next id, the tree and the
items that are in it.
-}
type alias World =
    { seed : Int, id : Int, tree : Tree, live : Array Item }


type alias Tally =
    { seed : Int, id : Int, hits : Int, hash : Int, collisions : Int }


{-| The next random box. It takes four draws.
-}
box : Input -> Float -> Int -> Int -> Item
box input size seed id =
    let
        s1 =
            Random.advance seed

        s2 =
            Random.advance s1

        s3 =
            Random.advance s2

        s4 =
            Random.advance s3

        minX =
            Random.draw s1 * input.world + input.salt

        minY =
            Random.draw s2 * input.world + input.salt
    in
    { minX = minX, minY = minY, maxX = minX + Random.draw s3 * size, maxY = minY + Random.draw s4 * size, id = id }


afterBox : Int -> Int
afterBox seed =
    Random.advance (Random.advance (Random.advance (Random.advance seed)))


mix : Int -> Int -> Int
mix hash value =
    Bitwise.or 0 (hash * 31 + value)


mixIds : List Item -> Int -> Int
mixIds items hash =
    case items of
        item :: rest ->
            mixIds rest (mix hash item.id)

        [] ->
            hash


loadBoxes : Input -> Int -> World -> World
loadBoxes input size world =
    let
        generated =
            generate input size world.seed world.id Array.empty
    in
    { seed = generated.seed
    , id = world.id + size
    , tree = RBush.load generated.items world.tree
    , live = Array.append world.live generated.items
    }


generate : Input -> Int -> Int -> Int -> Array Item -> { seed : Int, items : Array Item }
generate input count seed id items =
    if count == 0 then
        { seed = seed, items = items }

    else
        generate input (count - 1) (afterBox seed) (id + 1) (Array.push (box input input.size seed id) items)


insertBoxes : Input -> Int -> World -> World
insertBoxes input count world =
    if count == 0 then
        world

    else
        let
            item =
                box input input.size world.seed world.id
        in
        insertBoxes input
            (count - 1)
            { seed = afterBox world.seed
            , id = world.id + 1
            , tree = RBush.insert item world.tree
            , live = Array.push item world.live
            }


removeBoxes : Int -> World -> World
removeBoxes count world =
    let
        length =
            Array.length world.live
    in
    if count == 0 || length == 0 then
        world

    else
        let
            seed =
                Random.advance world.seed

            index =
                floor (Random.draw seed * toFloat length)
        in
        case ( Array.get index world.live, Array.get (length - 1) world.live ) of
            ( Just item, Just last ) ->
                removeBoxes (count - 1)
                    { seed = seed
                    , id = world.id
                    , tree = RBush.remove item world.tree
                    , live = Array.slice 0 -1 (Array.set index last world.live)
                    }

            _ ->
                world


searchBoxes : Input -> Tree -> Int -> Tally -> Tally
searchBoxes input tree count tally =
    if count == 0 then
        tally

    else
        let
            found =
                RBush.search (box input input.query tally.seed tally.id) tree
        in
        searchBoxes input
            tree
            (count - 1)
            { seed = afterBox tally.seed
            , id = tally.id + 1
            , hits = tally.hits + List.length found
            , hash = mixIds found tally.hash
            , collisions = tally.collisions
            }


collideBoxes : Input -> Tree -> Int -> Tally -> Tally
collideBoxes input tree count tally =
    if count == 0 then
        tally

    else
        collideBoxes input
            tree
            (count - 1)
            { seed = afterBox tally.seed
            , id = tally.id + 1
            , hits = tally.hits
            , hash = tally.hash
            , collisions =
                if RBush.collides (box input input.query tally.seed tally.id) tree then
                    tally.collisions + 1

                else
                    tally.collisions
            }


{-| Runs the rounds; `out` holds the rows in reverse.
-}
play : Input -> Int -> World -> Tally -> List E.Value -> ( World, Tally, List E.Value )
play input rounds world tally out =
    if rounds == 0 then
        ( world, tally, out )

    else
        let
            changed =
                world |> insertBoxes input input.inserts |> removeBoxes input.removes

            counted =
                { seed = changed.seed, id = changed.id, hits = tally.hits, hash = tally.hash, collisions = tally.collisions }
                    |> searchBoxes input changed.tree input.searches
                    |> collideBoxes input changed.tree input.collides
        in
        play input
            (rounds - 1)
            { seed = counted.seed, id = counted.id, tree = changed.tree, live = changed.live }
            counted
            (if input.detail then
                E.list E.int [ counted.hits, counted.hash, counted.collisions ] :: out

             else
                out
            )


run : Input -> E.Value
run input =
    let
        loaded =
            List.foldl (loadBoxes input)
                { seed = input.seed, id = 0, tree = RBush.empty input.maxEntries, live = Array.empty }
                input.loads

        ( world, tally, rounds ) =
            play input input.rounds loaded { seed = 0, id = 0, hits = 0, hash = 0, collisions = 0 } []

        items =
            RBush.all world.tree

        root =
            world.tree.root

        totals =
            E.list identity
                [ E.int tally.hits
                , E.int tally.hash
                , E.int tally.collisions
                , E.int (List.length items)
                , E.int (mixIds items 0)
                , E.int root.height
                , E.float root.minX
                , E.float root.minY
                , E.float root.maxX
                , E.float root.maxY
                ]
    in
    E.list identity
        (List.reverse
            (if input.detail then
                visit root (totals :: rounds)

             else
                totals :: rounds
            )
        )


{-| Adds a row per node in pre-order.
-}
visit : Node -> List E.Value -> List E.Value
visit node out =
    let
        row leaf =
            E.list identity
                [ E.int node.height
                , E.bool leaf
                , E.int (RBush.childCount node.children)
                , E.float node.minX
                , E.float node.minY
                , E.float node.maxX
                , E.float node.maxY
                ]
    in
    case node.children of
        Items _ ->
            row True :: out

        Nodes nodes ->
            List.foldl visit (row False :: out) nodes


handle : D.Value -> E.Value
handle value =
    case D.decodeValue decoder value of
        Ok input ->
            E.object [ ( "ok", run input ) ]

        Err error ->
            E.object [ ( "error", E.string (D.errorToString error) ) ]


main : Program () () D.Value
main =
    Platform.worker
        { init = \_ -> ( (), Cmd.none )
        , update = \value model -> ( model, response (handle value) )
        , subscriptions = \_ -> request identity
        }
