module Program exposing (Input, run)

{-| The seeded program of `libraries/alien-signals/reference.mjs`.
-}

import Array exposing (Array)
import Bitwise
import Signals exposing (Dispose, SignalHandle)
import System exposing (Getter, Runtime(..))


type alias Input =
    { seed : Int
    , salt : Int
    , width : Int
    , layers : Int
    , scopes : Int
    , effects : Int
    , steps : Int
    , writes : Int
    , churn : Int
    , detail : Bool
    }


{-| What the callbacks change.
-}
type alias Counters =
    { sink : Int
    , computes : Int
    , runs : Int
    , cleanups : Int
    }


type alias Rt =
    Runtime Counters


type alias Graph =
    { input : Input
    , offset : Int
    , sources : Array (SignalHandle Counters)
    , top : Array (Getter Counters)
    }



-- NUMBERS


int32 : Int -> Int
int32 x =
    Bitwise.or x 0


{-| `Math.imul` from two products that stay below 2^53.
-}
imul : Int -> Int -> Int
imul a b =
    int32 (Bitwise.and a 0xFFFF * b + Bitwise.shiftLeftBy 16 (Bitwise.shiftRightZfBy 16 a * b))


{-| One step of mulberry32 is `advance` on the state and `random` of the new state.
-}
advance : Int -> Int
advance state =
    int32 (state + 0x6D2B79F5)


random : Int -> Int -> Int
random n state =
    let
        t =
            imul (Bitwise.xor state (Bitwise.shiftRightZfBy 15 state)) (Bitwise.or 1 state)

        u =
            Bitwise.xor (t + imul (Bitwise.xor t (Bitwise.shiftRightZfBy 7 t)) (Bitwise.or 61 t)) t
    in
    floor (toFloat (Bitwise.shiftRightZfBy 0 (Bitwise.xor u (Bitwise.shiftRightZfBy 14 u))) / 4294967296 * toFloat n)


value : Int -> Int -> Int
value offset state =
    int32 (random 1000 state + offset)


mix : Int -> Int -> Int
mix hash x =
    int32 (hash * 31 + x)



-- CALLBACKS


countCompute : Rt -> Rt
countCompute (Runtime nodes links state c) =
    Runtime nodes links state { sink = c.sink, computes = c.computes + 1, runs = c.runs, cleanups = c.cleanups }


countRun : Rt -> Rt
countRun (Runtime nodes links state c) =
    Runtime nodes links state { sink = c.sink, computes = c.computes, runs = c.runs + 1, cleanups = c.cleanups }


countCleanup : Rt -> Rt
countCleanup (Runtime nodes links state c) =
    Runtime nodes links state { sink = c.sink, computes = c.computes, runs = c.runs, cleanups = c.cleanups + 1 }


sink : Int -> Rt -> Rt
sink x (Runtime nodes links state c) =
    Runtime nodes links state { sink = mix c.sink x, computes = c.computes, runs = c.runs, cleanups = c.cleanups }


compute : Int -> Getter Counters -> Getter Counters -> Getter Counters -> Getter Counters
compute kind a b c =
    \rt ->
        let
            ( x, rt1 ) =
                a (countCompute rt)
        in
        case kind of
            0 ->
                if Bitwise.and x 1 == 1 then
                    let
                        ( y, rt2 ) =
                            b rt1
                    in
                    ( int32 (x + y), rt2 )

                else
                    let
                        ( z, rt2 ) =
                            c rt1
                    in
                    ( int32 (x - z), rt2 )

            1 ->
                let
                    ( y, rt2 ) =
                        b rt1

                    ( z, rt3 ) =
                        c rt2
                in
                ( int32 (x + y + z), rt3 )

            2 ->
                ( Bitwise.and x 15, rt1 )

            _ ->
                ( int32 (x + 1), rt1 )


inner : Getter Counters -> System.EffectFn Counters
inner c =
    \rt ->
        let
            ( x, rt1 ) =
                c (countRun rt)
        in
        ( Nothing, sink x rt1 )


outer : Bool -> Getter Counters -> Getter Counters -> Getter Counters -> System.EffectFn Counters
outer nested a b c =
    \rt ->
        let
            ( x, rt1 ) =
                a (countRun rt)

            ( y, rt2 ) =
                b rt1

            rt3 =
                sink (int32 (x + y)) rt2
        in
        if nested then
            let
                ( _, rt4 ) =
                    Signals.effect (inner c) rt3
            in
            ( Just countCleanup, rt4 )

        else
            ( Just countCleanup, rt3 )



-- CONSTRUCTION


getterAt : Int -> Array (Getter Counters) -> Getter Counters
getterAt index getters =
    case Array.get index getters of
        Just getter ->
            getter

        Nothing ->
            \rt -> ( 0, rt )


readerAt : Int -> Array (SignalHandle Counters) -> Getter Counters
readerAt index sources =
    case Array.get index sources of
        Just source ->
            source.read

        Nothing ->
            \rt -> ( 0, rt )


makeSources : Int -> Int -> List (SignalHandle Counters) -> Int -> Rt -> ( Array (SignalHandle Counters), Int, Rt )
makeSources left offset built seed rt =
    if left <= 0 then
        ( Array.fromList (List.reverse built), seed, rt )

    else
        let
            state =
                advance seed

            ( source, next ) =
                Signals.signal (value offset state) rt
        in
        makeSources (left - 1) offset (source :: built) state next


makeLayers : Int -> Int -> Array (Getter Counters) -> Int -> Rt -> ( Array (Getter Counters), Int, Rt )
makeLayers left width below seed rt =
    if left <= 0 then
        ( below, seed, rt )

    else
        let
            ( layer, state, next ) =
                makeLayer 0 width below [] seed rt
        in
        makeLayers (left - 1) width layer state next


makeLayer : Int -> Int -> Array (Getter Counters) -> List (Getter Counters) -> Int -> Rt -> ( Array (Getter Counters), Int, Rt )
makeLayer index width below built seed rt =
    if index - width >= 0 then
        ( Array.fromList (List.reverse built), seed, rt )

    else
        let
            forB =
                advance seed

            forC =
                advance forB

            forKind =
                advance forC

            ( read, next ) =
                Signals.computed
                    (compute (random 4 forKind)
                        (getterAt index below)
                        (getterAt (random width forB) below)
                        (getterAt (random width forC) below)
                    )
                    rt
        in
        makeLayer (index + 1) width below (read :: built) forKind next


watch : Graph -> Int -> Int -> Rt -> ( Int, Rt )
watch graph index seed rt =
    if index - graph.input.effects >= 0 then
        ( seed, rt )

    else
        let
            width =
                graph.input.width

            forA =
                advance seed

            forB =
                advance forA

            forC =
                advance forB

            ( _, next ) =
                Signals.effect
                    (outer (modBy 4 index == 3)
                        (getterAt (random width forA) graph.top)
                        (getterAt (random width forB) graph.top)
                        (readerAt (random width forC) graph.sources)
                    )
                    rt
        in
        watch graph (index + 1) forC next


group : Graph -> Int -> Rt -> ( Int, Dispose Counters, Rt )
group graph seed rt =
    Signals.effectScope (watch graph 0 seed) rt


makeScopes : Int -> Graph -> List (Dispose Counters) -> Int -> Rt -> ( Array (Dispose Counters), Int, Rt )
makeScopes left graph built seed rt =
    if left <= 0 then
        ( Array.fromList (List.reverse built), seed, rt )

    else
        let
            ( state, dispose, next ) =
                group graph seed rt
        in
        makeScopes (left - 1) graph (dispose :: built) state next



-- STEPS


write : Int -> Graph -> Int -> Rt -> ( Int, Rt )
write left graph seed rt =
    if left <= 0 then
        ( seed, rt )

    else
        let
            forIndex =
                advance seed

            forValue =
                advance forIndex
        in
        write (left - 1) graph forValue (writeAt (random graph.input.width forIndex) graph forValue rt)


writeAt : Int -> Graph -> Int -> Rt -> Rt
writeAt index graph state rt =
    case Array.get index graph.sources of
        Just source ->
            source.write (value graph.offset state) rt

        Nothing ->
            rt


churn : Graph -> Int -> Array (Dispose Counters) -> Int -> Rt -> ( Array (Dispose Counters), Int, Rt )
churn graph step scopes seed rt =
    if graph.input.churn > 0 && Array.length scopes > 0 && modBy graph.input.churn step - graph.input.churn == -1 then
        let
            forIndex =
                advance seed

            index =
                random (Array.length scopes) forIndex
        in
        case Array.get index scopes of
            Just dispose ->
                let
                    ( state, recreated, next ) =
                        group graph forIndex (dispose rt)
                in
                ( Array.set index recreated scopes, state, next )

            Nothing ->
                ( scopes, forIndex, rt )

    else
        ( scopes, seed, rt )


row : Rt -> List Int
row (Runtime _ _ _ c) =
    [ c.sink, c.computes, c.runs, c.cleanups ]


steps : Int -> Graph -> Array (Dispose Counters) -> List (List Int) -> Int -> Rt -> List (List Int)
steps step graph scopes out seed rt =
    if step - graph.input.steps >= 0 then
        finish graph scopes out seed rt

    else
        let
            ( afterBatch, batched ) =
                write graph.input.writes graph seed (Signals.startBatch rt)

            ( afterWrite, written ) =
                write 1 graph afterBatch (Signals.endBatch batched)

            ( nextScopes, state, next ) =
                churn graph step scopes afterWrite written
        in
        steps (step + 1)
            graph
            nextScopes
            (if graph.input.detail then
                row next :: out

             else
                out
            )
            state
            next


finish : Graph -> Array (Dispose Counters) -> List (List Int) -> Int -> Rt -> List (List Int)
finish graph scopes out seed rt =
    let
        ( values, hashed ) =
            Array.foldl
                (\read ( hash, current ) ->
                    let
                        ( x, next ) =
                            read current
                    in
                    ( mix hash x, next )
                )
                ( 0, rt )
                graph.top

        last =
            Array.foldl (\dispose current -> dispose current) hashed scopes
                |> writeAt 0 graph (advance seed)
    in
    List.reverse ((row last ++ [ values ]) :: out)


run : Input -> List (List Int)
run input =
    let
        offset =
            16 * input.salt

        ( sources, afterSources, rt1 ) =
            makeSources input.width offset [] input.seed (System.empty { sink = 0, computes = 0, runs = 0, cleanups = 0 })

        ( top, afterLayers, rt2 ) =
            makeLayers input.layers input.width (Array.map .read sources) afterSources rt1

        graph =
            { input = input, offset = offset, sources = sources, top = top }

        ( scopes, afterScopes, rt3 ) =
            makeScopes input.scopes graph [] afterLayers rt2
    in
    steps 0 graph scopes [] afterScopes rt3
