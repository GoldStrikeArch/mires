module System exposing
    ( Cleanup
    , EffectFn
    , Getter
    , Kind(..)
    , Link
    , Node
    , Runtime(..)
    , State
    , addNode
    , clearPending
    , clearRecursedCheck
    , empty
    , getLink
    , getNode
    , link
    , propagate
    , setFlags
    , setNextDep
    , setNextSub
    , setNode
    , setPrevDep
    , setPrevSub
    , setTracking
    , shallowPropagate
    )

{-| alien-signals 3.2.1 `system.ts`: the graph and the walks that never call user code.

Elm has no mutable records, so nodes and links are records in two arrays and point at each other by
index; -1 is `undefined`. Every function takes the runtime and returns the next one, and so do the
user's getters and effects.

Two notes on the generated code. Records are rebuilt as literals because `{ r | x = y }` copies the
fields in a loop. Int variables are compared as `a - b == 0` because `a == b` is a call to the
structural equality.

-}

import Array exposing (Array)
import Bitwise


type alias Getter app =
    Runtime app -> ( Int, Runtime app )


type alias Cleanup app =
    Runtime app -> Runtime app


type alias EffectFn app =
    Runtime app -> ( Maybe (Cleanup app), Runtime app )


type Kind app
    = Signal Int Int
    | Computed Int (Getter app)
    | Effect (EffectFn app) (Maybe (Cleanup app))
    | Scope
    | Vacant


{-| `generation` counts the reuses of the slot: a queue entry or a handle can tell it is stale.
-}
type alias Node app =
    { kind : Kind app
    , flags : Int
    , deps : Int
    , depsTail : Int
    , subs : Int
    , subsTail : Int
    , generation : Int
    }


type alias Link =
    { version : Int
    , dep : Int
    , sub : Int
    , prevSub : Int
    , nextSub : Int
    , prevDep : Int
    , nextDep : Int
    }


{-| The module state of `index.ts` and the free slots of the two arrays.
-}
type alias State =
    { cycle : Int
    , runDepth : Int
    , batchDepth : Int
    , activeSub : Int
    , queued : Array ( Int, Int )
    , freeNodes : List Int
    , freeLinks : List Int
    }


{-| The nodes, the links, the state and the values that the callbacks of the program change.
-}
type Runtime app
    = Runtime (Array (Node app)) (Array Link) State app


empty : app -> Runtime app
empty app =
    Runtime Array.empty
        Array.empty
        { cycle = 0
        , runDepth = 0
        , batchDepth = 0
        , activeSub = -1
        , queued = Array.empty
        , freeNodes = []
        , freeLinks = []
        }
        app


vacant : Node app
vacant =
    { kind = Vacant, flags = 0, deps = -1, depsTail = -1, subs = -1, subsTail = -1, generation = 0 }


noLink : Link
noLink =
    { version = -1, dep = -1, sub = -1, prevSub = -1, nextSub = -1, prevDep = -1, nextDep = -1 }


getNode : Int -> Array (Node app) -> Node app
getNode id nodes =
    case Array.get id nodes of
        Just node ->
            node

        Nothing ->
            vacant


getLink : Int -> Array Link -> Link
getLink id links =
    case Array.get id links of
        Just l ->
            l

        Nothing ->
            noLink


setNode : Int -> Node app -> Runtime app -> Runtime app
setNode id node (Runtime nodes links state app) =
    Runtime (Array.set id node nodes) links state app


addNode : Kind app -> Int -> Runtime app -> ( Int, Runtime app )
addNode kind flags (Runtime nodes links state app) =
    case state.freeNodes of
        id :: rest ->
            ( id
            , Runtime
                (Array.set id
                    { kind = kind
                    , flags = flags
                    , deps = -1
                    , depsTail = -1
                    , subs = -1
                    , subsTail = -1
                    , generation = (getNode id nodes).generation
                    }
                    nodes
                )
                links
                { cycle = state.cycle
                , runDepth = state.runDepth
                , batchDepth = state.batchDepth
                , activeSub = state.activeSub
                , queued = state.queued
                , freeNodes = rest
                , freeLinks = state.freeLinks
                }
                app
            )

        [] ->
            ( Array.length nodes
            , Runtime
                (Array.push
                    { kind = kind, flags = flags, deps = -1, depsTail = -1, subs = -1, subsTail = -1, generation = 0 }
                    nodes
                )
                links
                state
                app
            )


setFlags : Int -> Node app -> Node app
setFlags flags node =
    { kind = node.kind
    , flags = flags
    , deps = node.deps
    , depsTail = node.depsTail
    , subs = node.subs
    , subsTail = node.subsTail
    , generation = node.generation
    }


{-| Starts a tracked run: `depsTail` forgotten and `flags` replaced.
-}
setTracking : Int -> Node app -> Node app
setTracking flags node =
    { kind = node.kind
    , flags = flags
    , deps = node.deps
    , depsTail = -1
    , subs = node.subs
    , subsTail = node.subsTail
    , generation = node.generation
    }


clearRecursedCheck : Kind app -> Node app -> Node app
clearRecursedCheck kind node =
    { kind = kind
    , flags = Bitwise.and node.flags -5
    , deps = node.deps
    , depsTail = node.depsTail
    , subs = node.subs
    , subsTail = node.subsTail
    , generation = node.generation
    }


clearPending : Int -> Runtime app -> Runtime app
clearPending id ((Runtime nodes _ _ _) as rt) =
    let
        node =
            getNode id nodes
    in
    setNode id (setFlags (Bitwise.and node.flags -33) node) rt


{-| Queues an effect after its watching ancestors: consing them while climbing is the reversal.
-}
notify : Int -> Runtime app -> Runtime app
notify id (Runtime nodes links state app) =
    climb id [] nodes links state app


climb : Int -> List ( Int, Int ) -> Array (Node app) -> Array Link -> State -> app -> Runtime app
climb id inserted nodes links state app =
    let
        node =
            getNode id nodes

        nextNodes =
            Array.set id (setFlags (Bitwise.and node.flags -3) node) nodes

        nextInserted =
            ( id, node.generation ) :: inserted

        parent =
            if node.subs >= 0 then
                (getLink node.subs links).sub

            else
                -1
    in
    if parent >= 0 && Bitwise.and (getNode parent nextNodes).flags 2 /= 0 then
        climb parent nextInserted nextNodes links state app

    else
        Runtime nextNodes
            links
            { cycle = state.cycle
            , runDepth = state.runDepth
            , batchDepth = state.batchDepth
            , activeSub = state.activeSub
            , queued = List.foldl Array.push state.queued nextInserted
            , freeNodes = state.freeNodes
            , freeLinks = state.freeLinks
            }
            app


link : Int -> Int -> Int -> Runtime app -> Runtime app
link depId subId version ((Runtime nodes links state app) as rt) =
    let
        sub =
            getNode subId nodes

        prevDep =
            sub.depsTail

        prevDepLink =
            if prevDep >= 0 then
                getLink prevDep links

            else
                noLink
    in
    if prevDepLink.dep - depId == 0 then
        rt

    else
        let
            nextDep =
                if prevDep >= 0 then
                    prevDepLink.nextDep

                else
                    sub.deps

            nextDepLink =
                if nextDep >= 0 then
                    getLink nextDep links

                else
                    noLink
        in
        if nextDepLink.dep - depId == 0 then
            Runtime
                (Array.set subId
                    { kind = sub.kind
                    , flags = sub.flags
                    , deps = sub.deps
                    , depsTail = nextDep
                    , subs = sub.subs
                    , subsTail = sub.subsTail
                    , generation = sub.generation
                    }
                    nodes
                )
                (Array.set nextDep
                    { version = version
                    , dep = nextDepLink.dep
                    , sub = nextDepLink.sub
                    , prevSub = nextDepLink.prevSub
                    , nextSub = nextDepLink.nextSub
                    , prevDep = nextDepLink.prevDep
                    , nextDep = nextDepLink.nextDep
                    }
                    links
                )
                state
                app

        else
            let
                dep =
                    getNode depId nodes

                prevSub =
                    dep.subsTail

                prevSubLink =
                    if prevSub >= 0 then
                        getLink prevSub links

                    else
                        noLink
            in
            if prevSub >= 0 && prevSubLink.version - version == 0 && prevSubLink.sub - subId == 0 then
                rt

            else
                insertLink
                    { version = version
                    , dep = depId
                    , sub = subId
                    , prevSub = prevSub
                    , nextSub = -1
                    , prevDep = prevDep
                    , nextDep = nextDep
                    }
                    sub
                    dep
                    rt


insertLink : Link -> Node app -> Node app -> Runtime app -> Runtime app
insertLink new sub dep (Runtime nodes links state app) =
    case state.freeLinks of
        id :: rest ->
            connect id
                new
                sub
                dep
                nodes
                (Array.set id new links)
                { cycle = state.cycle
                , runDepth = state.runDepth
                , batchDepth = state.batchDepth
                , activeSub = state.activeSub
                , queued = state.queued
                , freeNodes = state.freeNodes
                , freeLinks = rest
                }
                app

        [] ->
            connect (Array.length links) new sub dep nodes (Array.push new links) state app


connect : Int -> Link -> Node app -> Node app -> Array (Node app) -> Array Link -> State -> app -> Runtime app
connect id new sub dep nodes links state app =
    Runtime
        (nodes
            |> Array.set new.sub
                { kind = sub.kind
                , flags = sub.flags
                , deps =
                    if new.prevDep >= 0 then
                        sub.deps

                    else
                        id
                , depsTail = id
                , subs = sub.subs
                , subsTail = sub.subsTail
                , generation = sub.generation
                }
            |> Array.set new.dep
                { kind = dep.kind
                , flags = dep.flags
                , deps = dep.deps
                , depsTail = dep.depsTail
                , subs =
                    if new.prevSub >= 0 then
                        dep.subs

                    else
                        id
                , subsTail = id
                , generation = dep.generation
                }
        )
        (links
            |> setPrevDep new.nextDep id
            |> setNextDep new.prevDep id
            |> setNextSub new.prevSub id
        )
        state
        app


setPrevDep : Int -> Int -> Array Link -> Array Link
setPrevDep id value links =
    if id < 0 then
        links

    else
        let
            l =
                getLink id links
        in
        Array.set id
            { version = l.version
            , dep = l.dep
            , sub = l.sub
            , prevSub = l.prevSub
            , nextSub = l.nextSub
            , prevDep = value
            , nextDep = l.nextDep
            }
            links


setNextDep : Int -> Int -> Array Link -> Array Link
setNextDep id value links =
    if id < 0 then
        links

    else
        let
            l =
                getLink id links
        in
        Array.set id
            { version = l.version
            , dep = l.dep
            , sub = l.sub
            , prevSub = l.prevSub
            , nextSub = l.nextSub
            , prevDep = l.prevDep
            , nextDep = value
            }
            links


setPrevSub : Int -> Int -> Array Link -> Array Link
setPrevSub id value links =
    if id < 0 then
        links

    else
        let
            l =
                getLink id links
        in
        Array.set id
            { version = l.version
            , dep = l.dep
            , sub = l.sub
            , prevSub = value
            , nextSub = l.nextSub
            , prevDep = l.prevDep
            , nextDep = l.nextDep
            }
            links


setNextSub : Int -> Int -> Array Link -> Array Link
setNextSub id value links =
    if id < 0 then
        links

    else
        let
            l =
                getLink id links
        in
        Array.set id
            { version = l.version
            , dep = l.dep
            , sub = l.sub
            , prevSub = l.prevSub
            , nextSub = value
            , prevDep = l.prevDep
            , nextDep = l.nextDep
            }
            links


nextSubOf : Int -> Runtime app -> Int
nextSubOf id (Runtime _ links _ _) =
    if id < 0 then
        -1

    else
        (getLink id links).nextSub


{-| `next` is the pending sibling and `stack` the siblings of the levels above, as in the original; an
absent link pops the stack.
-}
propagate : Int -> Int -> List Int -> Bool -> Runtime app -> Runtime app
propagate linkId next stack innerWrite ((Runtime nodes links _ _) as rt) =
    if linkId < 0 then
        case stack of
            [] ->
                rt

            value :: rest ->
                propagate value (nextSubOf value rt) rest innerWrite rt

    else
        let
            subId =
                (getLink linkId links).sub

            sub =
                getNode subId nodes

            flags =
                sub.flags

            untouched =
                Bitwise.and flags 60 == 0

            recursedOnly =
                Bitwise.and flags 12 /= 0 && Bitwise.and flags 4 == 0

            revalidated =
                Bitwise.and flags 4 /= 0 && Bitwise.and flags 48 == 0 && isValidLink linkId sub.depsTail links

            kept =
                if untouched || recursedOnly then
                    flags

                else if revalidated then
                    Bitwise.and flags 1

                else
                    0

            marked =
                if untouched then
                    if innerWrite then
                        setNode subId (setFlags (Bitwise.or flags 40) sub) rt

                    else
                        setNode subId (setFlags (Bitwise.or flags 32) sub) rt

                else if recursedOnly then
                    setNode subId (setFlags (Bitwise.or (Bitwise.and flags -9) 32) sub) rt

                else if revalidated then
                    setNode subId (setFlags (Bitwise.or flags 40) sub) rt

                else
                    rt

            nextRt =
                if Bitwise.and kept 2 /= 0 then
                    notify subId marked

                else
                    marked
        in
        if Bitwise.and kept 1 /= 0 && sub.subs >= 0 then
            let
                sibling =
                    nextSubOf sub.subs nextRt
            in
            if sibling >= 0 then
                propagate sub.subs sibling (next :: stack) innerWrite nextRt

            else
                propagate sub.subs next stack innerWrite nextRt

        else
            propagate next (nextSubOf next nextRt) stack innerWrite nextRt


shallowPropagate : Int -> Runtime app -> Runtime app
shallowPropagate linkId ((Runtime nodes links _ _) as rt) =
    if linkId < 0 then
        rt

    else
        let
            l =
                getLink linkId links

            sub =
                getNode l.sub nodes

            flags =
                sub.flags
        in
        if Bitwise.and flags 48 == 32 then
            let
                marked =
                    setNode l.sub (setFlags (Bitwise.or flags 16) sub) rt
            in
            if Bitwise.and flags 6 == 2 then
                shallowPropagate l.nextSub (notify l.sub marked)

            else
                shallowPropagate l.nextSub marked

        else
            shallowPropagate l.nextSub rt


isValidLink : Int -> Int -> Array Link -> Bool
isValidLink checkLink linkId links =
    if linkId < 0 then
        False

    else if linkId - checkLink == 0 then
        True

    else
        isValidLink checkLink (getLink linkId links).prevDep links
