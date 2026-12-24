module Signals exposing
    ( Dispose
    , SignalHandle
    , computed
    , effect
    , effectScope
    , endBatch
    , signal
    , startBatch
    )

{-| alien-signals 3.2.1 `index.ts` (signal, computed, effect, effectScope, startBatch, endBatch) with
`unlink` and `checkDirty` of `system.ts`, which call back into it. Flags are written as in the
published JavaScript: 1 Mutable, 2 Watching, 4 RecursedCheck, 8 Recursed, 16 Dirty, 32 Pending,
64 HasChildEffect.
-}

import Array
import Bitwise
import System exposing (..)


{-| npm's one bound function with an optional argument is a typed pair here.
-}
type alias SignalHandle app =
    { read : Getter app
    , write : Int -> Runtime app -> Runtime app
    }


type alias Dispose app =
    Runtime app -> Runtime app


signal : Int -> Runtime app -> ( SignalHandle app, Runtime app )
signal value rt =
    let
        ( id, next ) =
            addNode (Signal value value) 1 rt
    in
    ( { read = \r -> readSignal id r, write = \v r -> writeSignal id v r }, next )


computed : Getter app -> Runtime app -> ( Getter app, Runtime app )
computed getter rt =
    let
        ( id, next ) =
            addNode (Computed 0 getter) 0 rt
    in
    ( \r -> readComputed id r, next )


effect : EffectFn app -> Runtime app -> ( Dispose app, Runtime app )
effect fn rt =
    let
        ( id, added ) =
            addNode (Effect fn Nothing) 6 rt

        prevSub =
            activeSub added

        generation =
            generationOf id added

        ( cleanup, ran ) =
            fn (setContext id 1 0 (adopt id prevSub added))
    in
    ( disposer id generation, finishEffect id generation fn cleanup prevSub ran )


{-| The scope's function may return a value, which carries the state of the program's generator.
-}
effectScope : (Runtime app -> ( a, Runtime app )) -> Runtime app -> ( a, Dispose app, Runtime app )
effectScope fn rt =
    let
        ( id, added ) =
            addNode Scope 1 rt

        prevSub =
            activeSub added

        ( result, ran ) =
            fn (setContext id 0 0 (adopt id prevSub added))
    in
    ( result, disposer id (generationOf id added), setContext prevSub 0 0 ran )


disposer : Int -> Int -> Dispose app
disposer id generation rt =
    if generationOf id rt - generation == 0 then
        disposeNode id rt

    else
        rt


startBatch : Runtime app -> Runtime app
startBatch =
    addBatchDepth 1


endBatch : Runtime app -> Runtime app
endBatch rt =
    let
        ((Runtime _ _ state _) as next) =
            addBatchDepth -1 rt
    in
    if state.batchDepth == 0 then
        flush 0 next

    else
        next


addBatchDepth : Int -> Runtime app -> Runtime app
addBatchDepth delta (Runtime nodes links state app) =
    Runtime nodes
        links
        { cycle = state.cycle
        , runDepth = state.runDepth
        , batchDepth = state.batchDepth + delta
        , activeSub = state.activeSub
        , queued = state.queued
        , freeNodes = state.freeNodes
        , freeLinks = state.freeLinks
        }
        app


activeSub : Runtime app -> Int
activeSub (Runtime _ _ state _) =
    state.activeSub


generationOf : Int -> Runtime app -> Int
generationOf id (Runtime nodes _ _ _) =
    (getNode id nodes).generation


{-| Sets the active subscriber and adds to `runDepth` and `cycle`.
-}
setContext : Int -> Int -> Int -> Runtime app -> Runtime app
setContext sub runs cycles (Runtime nodes links state app) =
    Runtime nodes
        links
        { cycle = state.cycle + cycles
        , runDepth = state.runDepth + runs
        , batchDepth = state.batchDepth
        , activeSub = sub
        , queued = state.queued
        , freeNodes = state.freeNodes
        , freeLinks = state.freeLinks
        }
        app


adopt : Int -> Int -> Runtime app -> Runtime app
adopt child parent rt =
    if parent < 0 then
        rt

    else
        let
            ((Runtime nodes _ _ _) as linked) =
                link child parent 0 rt

            node =
                getNode parent nodes
        in
        setNode parent (setFlags (Bitwise.or node.flags 64) node) linked


unlink : Int -> Int -> Runtime app -> Runtime app
unlink linkId subId ((Runtime _ links _ _) as rt) =
    let
        l =
            getLink linkId links

        detached =
            detach linkId l subId rt
    in
    if l.prevSub < 0 && l.nextSub < 0 then
        unwatched l.dep detached

    else
        detached


{-| Removes the link from both lists and frees its slot.
-}
detach : Int -> Link -> Int -> Runtime app -> Runtime app
detach linkId l subId (Runtime nodes links state app) =
    let
        nodes1 =
            if l.nextDep >= 0 && l.prevDep >= 0 then
                nodes

            else
                let
                    sub =
                        getNode subId nodes
                in
                Array.set subId
                    { kind = sub.kind
                    , flags = sub.flags
                    , deps =
                        if l.prevDep >= 0 then
                            sub.deps

                        else
                            l.nextDep
                    , depsTail =
                        if l.nextDep >= 0 then
                            sub.depsTail

                        else
                            l.prevDep
                    , subs = sub.subs
                    , subsTail = sub.subsTail
                    , generation = sub.generation
                    }
                    nodes

        nodes2 =
            if l.nextSub >= 0 && l.prevSub >= 0 then
                nodes1

            else
                let
                    dep =
                        getNode l.dep nodes1
                in
                Array.set l.dep
                    { kind = dep.kind
                    , flags = dep.flags
                    , deps = dep.deps
                    , depsTail = dep.depsTail
                    , subs =
                        if l.prevSub >= 0 then
                            dep.subs

                        else
                            l.nextSub
                    , subsTail =
                        if l.nextSub >= 0 then
                            dep.subsTail

                        else
                            l.prevSub
                    , generation = dep.generation
                    }
                    nodes1
    in
    Runtime nodes2
        (links
            |> setPrevDep l.nextDep l.prevDep
            |> setNextDep l.prevDep l.nextDep
            |> setPrevSub l.nextSub l.prevSub
            |> setNextSub l.prevSub l.nextSub
        )
        { cycle = state.cycle
        , runDepth = state.runDepth
        , batchDepth = state.batchDepth
        , activeSub = state.activeSub
        , queued = state.queued
        , freeNodes = state.freeNodes
        , freeLinks = linkId :: state.freeLinks
        }
        app


unwatched : Int -> Runtime app -> Runtime app
unwatched id ((Runtime nodes _ _ _) as rt) =
    let
        node =
            getNode id nodes
    in
    case node.kind of
        Computed _ _ ->
            if node.depsTail >= 0 then
                disposeDepsInReverse node.depsTail id (setNode id (setFlags 17 node) rt)

            else
                rt

        Signal _ _ ->
            rt

        Effect _ _ ->
            disposeNode id rt

        Scope ->
            disposeNode id rt

        Vacant ->
            rt


disposeDepsInReverse : Int -> Int -> Runtime app -> Runtime app
disposeDepsInReverse linkId subId ((Runtime _ links _ _) as rt) =
    if linkId < 0 then
        rt

    else
        disposeDepsInReverse (getLink linkId links).prevDep subId (unlink linkId subId rt)


{-| `effectScopeOper`, then the cleanup of `effectOper`; frees the slot. The link to the parent goes
through `detach`, since `unlink` would find the node unwatched and dispose it a second time.
-}
disposeNode : Int -> Runtime app -> Runtime app
disposeNode id ((Runtime nodes _ _ _) as rt) =
    let
        node =
            getNode id nodes

        ((Runtime _ links _ _) as cleared) =
            disposeDepsInReverse node.depsTail id (setNode id (setFlags 0 node) rt)

        orphaned =
            if node.subs >= 0 then
                let
                    l =
                        getLink node.subs links
                in
                detach node.subs l l.sub cleared

            else
                cleared
    in
    freeNode id node.generation (runCleanup id orphaned)


freeNode : Int -> Int -> Runtime app -> Runtime app
freeNode id generation (Runtime nodes links state app) =
    Runtime
        (Array.set id
            { kind = Vacant, flags = 0, deps = -1, depsTail = -1, subs = -1, subsTail = -1, generation = generation + 1 }
            nodes
        )
        links
        { cycle = state.cycle
        , runDepth = state.runDepth
        , batchDepth = state.batchDepth
        , activeSub = state.activeSub
        , queued = state.queued
        , freeNodes = id :: state.freeNodes
        , freeLinks = state.freeLinks
        }
        app


runCleanup : Int -> Runtime app -> Runtime app
runCleanup id ((Runtime nodes _ state _) as rt) =
    let
        node =
            getNode id nodes
    in
    case node.kind of
        Effect fn (Just cleanup) ->
            setNode id
                { kind = Effect fn Nothing
                , flags = node.flags
                , deps = node.deps
                , depsTail = node.depsTail
                , subs = node.subs
                , subsTail = node.subsTail
                , generation = node.generation
                }
                rt
                |> setContext -1 0 0
                |> cleanup
                |> setContext state.activeSub 0 0

        _ ->
            rt


purgeDeps : Int -> Runtime app -> Runtime app
purgeDeps id ((Runtime nodes links _ _) as rt) =
    let
        node =
            getNode id nodes
    in
    if node.depsTail >= 0 then
        purgeFrom (getLink node.depsTail links).nextDep id rt

    else
        purgeFrom node.deps id rt


purgeFrom : Int -> Int -> Runtime app -> Runtime app
purgeFrom linkId subId ((Runtime _ links _ _) as rt) =
    if linkId < 0 then
        rt

    else
        purgeFrom (getLink linkId links).nextDep subId (unlink linkId subId rt)


{-| The dispose-children-first walk that `updateComputed` and `run` share.
-}
disposeChildEffects : Int -> Int -> Runtime app -> Runtime app
disposeChildEffects linkId id ((Runtime nodes links _ _) as rt) =
    if linkId < 0 then
        rt

    else
        let
            l =
                getLink linkId links
        in
        case (getNode l.dep nodes).kind of
            Effect _ _ ->
                disposeChildEffects l.prevDep id (unlink linkId id rt)

            Scope ->
                disposeChildEffects l.prevDep id (unlink linkId id rt)

            _ ->
                disposeChildEffects l.prevDep id rt


disposeChildrenOf : Int -> Int -> Runtime app -> Runtime app
disposeChildrenOf id flags ((Runtime nodes _ _ _) as rt) =
    if Bitwise.and flags 64 /= 0 then
        disposeChildEffects (getNode id nodes).depsTail id rt

    else
        rt


{-| Calls the getter with the node as the active subscriber and stores the value.
-}
evaluate : Int -> Int -> Getter app -> Runtime app -> ( Int, Runtime app )
evaluate id cycles getter ((Runtime _ _ state _) as rt) =
    let
        ( value, (Runtime nodes _ _ _) as ran ) =
            getter (setContext id 0 cycles rt)
    in
    ( value
    , setNode id (clearRecursedCheck (Computed value getter) (getNode id nodes)) ran
        |> setContext state.activeSub 0 0
    )


update : Int -> Runtime app -> ( Bool, Runtime app )
update id ((Runtime nodes _ _ _) as rt) =
    let
        node =
            getNode id nodes
    in
    case node.kind of
        Computed oldValue getter ->
            updateComputed id oldValue getter node.flags rt

        Signal current pending ->
            updateSignal id current pending node rt

        _ ->
            ( True, setNode id (setFlags 1 node) rt )


updateComputed : Int -> Int -> Getter app -> Int -> Runtime app -> ( Bool, Runtime app )
updateComputed id oldValue getter flags rt =
    let
        ((Runtime nodes _ _ _) as ready) =
            disposeChildrenOf id flags rt

        ( value, ran ) =
            evaluate id 1 getter (setNode id (setTracking 5 (getNode id nodes)) ready)
    in
    ( value - oldValue /= 0, purgeDeps id ran )


updateSignal : Int -> Int -> Int -> Node app -> Runtime app -> ( Bool, Runtime app )
updateSignal id current pending node rt =
    ( current - pending /= 0
    , setNode id
        { kind = Signal pending pending
        , flags = 1
        , deps = node.deps
        , depsTail = node.depsTail
        , subs = node.subs
        , subsTail = node.subsTail
        , generation = node.generation
        }
        rt
    )


{-| The original reads `subs` before the update. The getter may free that link and reuse its slot here,
so it is read afterwards.
-}
updateAndShallowPropagate : Int -> Runtime app -> ( Bool, Runtime app )
updateAndShallowPropagate id rt =
    let
        ( changed, (Runtime nodes links _ _) as updated ) =
            update id rt
    in
    if changed then
        let
            subs =
                (getNode id nodes).subs
        in
        if subs >= 0 && (getLink subs links).nextSub >= 0 then
            ( True, shallowPropagate subs updated )

        else
            ( True, updated )

    else
        ( False, updated )


{-| `checkDirty`: `unwinding` tells the original's inner loop, which pops the stack, from the outer one.
`dirty` is always false in the outer loop.
-}
checkDirty : Bool -> Int -> Int -> List Int -> Bool -> Runtime app -> ( Bool, Runtime app )
checkDirty unwinding linkId subId stack dirty ((Runtime nodes links _ _) as rt) =
    if unwinding then
        case stack of
            [] ->
                ( dirty && (getNode subId nodes).flags /= 0, rt )

            value :: rest ->
                let
                    ( changed, (Runtime _ nextLinks _ _) as next ) =
                        if dirty then
                            updateAndShallowPropagate subId rt

                        else
                            ( False, clearPending subId rt )

                    l =
                        getLink value nextLinks
                in
                if changed then
                    checkDirty True value l.sub rest True next

                else if l.nextDep >= 0 then
                    checkDirty False l.nextDep l.sub rest False next

                else
                    checkDirty True value l.sub rest False next

    else
        let
            l =
                getLink linkId links

            dep =
                getNode l.dep nodes
        in
        if Bitwise.and (getNode subId nodes).flags 16 /= 0 then
            checkDirty True linkId subId stack True rt

        else if Bitwise.and dep.flags 17 == 17 then
            let
                ( changed, (Runtime _ nextLinks _ _) as next ) =
                    updateAndShallowPropagate l.dep rt

                nextDep =
                    (getLink linkId nextLinks).nextDep
            in
            if changed then
                checkDirty True linkId subId stack True next

            else if nextDep >= 0 then
                checkDirty False nextDep subId stack False next

            else
                checkDirty True linkId subId stack False next

        else if Bitwise.and dep.flags 33 == 33 then
            checkDirty False dep.deps l.dep (linkId :: stack) False rt

        else if l.nextDep >= 0 then
            checkDirty False l.nextDep subId stack False rt

        else
            checkDirty True linkId subId stack False rt


isStale : Int -> Node app -> Runtime app -> ( Bool, Runtime app )
isStale id node rt =
    if Bitwise.and node.flags 16 /= 0 then
        ( True, rt )

    else if Bitwise.and node.flags 32 /= 0 then
        checkDirty False node.deps id [] False rt

    else
        ( False, rt )


finishEffect : Int -> Int -> EffectFn app -> Maybe (Cleanup app) -> Int -> Runtime app -> Runtime app
finishEffect id generation fn cleanup prevSub ((Runtime nodes _ _ _) as rt) =
    let
        node =
            getNode id nodes
    in
    if node.generation - generation == 0 then
        setNode id (clearRecursedCheck (Effect fn cleanup) node) rt
            |> setContext prevSub -1 0

    else
        -- the effect disposed itself
        setContext prevSub -1 0 rt


run : Int -> Int -> Runtime app -> Runtime app
run id generation ((Runtime nodes _ _ _) as rt) =
    let
        node =
            getNode id nodes
    in
    if node.generation - generation /= 0 then
        -- A disposed effect is still in the queue; in the original its cleared flags stop it.
        rt

    else
        let
            ( stale, (Runtime checkedNodes _ _ _) as checked ) =
                isStale id node rt
        in
        if stale then
            execute id generation (runCleanup id (disposeChildrenOf id node.flags checked))

        else if (getNode id checkedNodes).deps >= 0 then
            setNode id (setFlags (Bitwise.or 2 (Bitwise.and node.flags 64)) (getNode id checkedNodes)) checked

        else
            checked


execute : Int -> Int -> Runtime app -> Runtime app
execute id generation ((Runtime nodes _ state _) as rt) =
    let
        node =
            getNode id nodes
    in
    case node.kind of
        Effect fn _ ->
            if node.generation - generation == 0 then
                let
                    ( cleanup, ran ) =
                        fn (setContext id 1 1 (setNode id (setTracking 6 node) rt))
                in
                purgeDeps id (finishEffect id generation fn cleanup state.activeSub ran)

            else
                rt

        _ ->
            rt


flush : Int -> Runtime app -> Runtime app
flush notifyIndex ((Runtime nodes links state app) as rt) =
    case Array.get notifyIndex state.queued of
        Just ( id, generation ) ->
            flush (notifyIndex + 1) (run id generation rt)

        Nothing ->
            Runtime nodes
                links
                { cycle = state.cycle
                , runDepth = state.runDepth
                , batchDepth = state.batchDepth
                , activeSub = state.activeSub
                , queued = Array.empty
                , freeNodes = state.freeNodes
                , freeLinks = state.freeLinks
                }
                app


track : Int -> Runtime app -> Runtime app
track id ((Runtime _ _ state _) as rt) =
    if state.activeSub >= 0 then
        link id state.activeSub state.cycle rt

    else
        rt


readComputed : Int -> Runtime app -> ( Int, Runtime app )
readComputed id ((Runtime nodes _ _ _) as rt) =
    let
        node =
            getNode id nodes
    in
    case node.kind of
        Computed value getter ->
            if node.flags == 0 then
                let
                    ( first, ran ) =
                        evaluate id 0 getter (setNode id (setFlags 5 node) rt)
                in
                ( first, track id ran )

            else if Bitwise.and node.flags 48 == 0 then
                ( value, track id rt )

            else
                refresh id node rt

        _ ->
            ( 0, rt )


refresh : Int -> Node app -> Runtime app -> ( Int, Runtime app )
refresh id node rt =
    let
        ( stale, checked ) =
            isStale id node rt

        next =
            if stale then
                let
                    ( changed, (Runtime updatedNodes _ _ _) as updated ) =
                        update id checked
                in
                if changed then
                    shallowPropagate (getNode id updatedNodes).subs updated

                else
                    updated

            else
                clearPending id checked
    in
    ( valueOf id next, track id next )


valueOf : Int -> Runtime app -> Int
valueOf id (Runtime nodes _ _ _) =
    case (getNode id nodes).kind of
        Computed value _ ->
            value

        Signal current _ ->
            current

        _ ->
            0


readSignal : Int -> Runtime app -> ( Int, Runtime app )
readSignal id ((Runtime nodes _ _ _) as rt) =
    let
        node =
            getNode id nodes
    in
    case node.kind of
        Signal current pending ->
            if Bitwise.and node.flags 16 /= 0 then
                let
                    ( changed, updated ) =
                        updateSignal id current pending node rt
                in
                if changed then
                    ( pending, track id (shallowPropagate node.subs updated) )

                else
                    ( pending, track id updated )

            else
                ( current, track id rt )

        _ ->
            ( 0, rt )


writeSignal : Int -> Int -> Runtime app -> Runtime app
writeSignal id value ((Runtime nodes _ state _) as rt) =
    let
        node =
            getNode id nodes
    in
    case node.kind of
        Signal current pending ->
            if pending - value == 0 then
                rt

            else
                let
                    written =
                        setNode id
                            { kind = Signal current value
                            , flags = 17
                            , deps = node.deps
                            , depsTail = node.depsTail
                            , subs = node.subs
                            , subsTail = node.subsTail
                            , generation = node.generation
                            }
                            rt
                in
                if node.subs >= 0 then
                    let
                        (Runtime _ links _ _) =
                            written

                        propagated =
                            propagate node.subs (getLink node.subs links).nextSub [] (state.runDepth /= 0) written
                    in
                    if state.batchDepth == 0 then
                        flush 0 propagated

                    else
                        propagated

                else
                    written

        _ ->
            rt
