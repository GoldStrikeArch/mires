module UseHooks exposing
    ( Context, Render, Slot, useCallback, useContext, useEffect, useLayoutEffect, useMemo, useMemoChild, useReducer, useRef
    , useState
    )

{-| The functions of preact/hooks, as jobs of the render of a function component. The app's state type
`v` is a union; a slot says how one type fits into it.
-}

import Arena
import Array
import Dict
import Job exposing (Job)
import Set
import VNode exposing (Child, Handler, HookId)
import World exposing (Callback(..), Dep, Effect, Hook(..), World, updateComponent)


type alias Render c v msg env a =
    Job (World c v msg env) a


type alias Slot s v =
    { wrap : s -> v, unwrap : v -> Maybe s }


type alias Context s v =
    { id : Int, slot : Slot s v, default : s }


{-| The next hook of the current component, which its first render creates. Hooks are called in the
same order in every render, so each finds the state it created.
-}
nextHook : Hook c v msg env -> Render c v msg env ( HookId, Hook c v msg env )
nextHook initial world =
    let
        ( id, index ) =
            world.current

        after =
            { world | current = ( id, index + 1 ) }
    in
    case Arena.get id world.components of
        Just instance ->
            case Array.get index instance.hooks of
                Just hook ->
                    ( Ok ( world.current, hook ), after )

                Nothing ->
                    ( Ok ( world.current, initial )
                    , updateComponent id (\_ -> { instance | hooks = Array.push initial instance.hooks }) after
                    )

        Nothing ->
            ( Err "Hooks are called while rendering", world )


setHook : HookId -> Hook c v msg env -> World c v msg env -> World c v msg env
setHook ( id, index ) hook =
    updateComponent id (\instance -> { instance | hooks = Array.set index hook instance.hooks })


{-| Preact renders again when the reducer returns another value by `Object.is`. Elm cannot compare
references, so a reducer that always builds a new object passes `isSame = \_ _ -> False`.
-}
useReducer :
    Slot s v
    -> { reduce : msg -> s -> env -> ( s, env ), isSame : s -> s -> Bool }
    -> s
    -> Render c v msg env ( s, HookId )
useReducer slot { reduce, isSame } initial =
    let
        read value =
            Maybe.withDefault initial (slot.unwrap value)

        reducer hook =
            ReducerHook
                { hook
                    | reduce = \message value env -> reduce message (read value) env |> Tuple.mapFirst slot.wrap
                    , isSame = \a b -> isSame (read a) (read b)
                }

        start =
            { value = slot.wrap initial, next = Nothing, reduce = \_ value env -> ( value, env ), isSame = \_ _ -> True }
    in
    nextHook (ReducerHook start)
        |> Job.andThen
            (\( id, hook ) ->
                case hook of
                    ReducerHook state ->
                        Job.modify (setHook id (reducer state)) |> Job.map (\_ -> ( read state.value, id ))

                    _ ->
                        Job.fail "The order of the hooks has changed"
            )


{-| A state that is compared by value and does not depend on the rest of the app.
-}
useState : Slot s v -> (msg -> s -> s) -> s -> Render c v msg env ( s, HookId )
useState slot update =
    useReducer slot { reduce = \message state env -> ( update message state, env ), isSame = (==) }


useEffect : List Dep -> Effect -> Render c v msg env ()
useEffect =
    useEffectHook True (\index instance -> { instance | pendingEffects = instance.pendingEffects ++ [ index ] })


useLayoutEffect : List Dep -> Effect -> Render c v msg env ()
useLayoutEffect =
    useEffectHook False
        (\index instance -> { instance | renderCallbacks = instance.renderCallbacks ++ [ LayoutEffect index ] })


useEffectHook :
    Bool
    -> (Int -> World.Instance c v msg env -> World.Instance c v msg env)
    -> List Dep
    -> Effect
    -> Render c v msg env ()
useEffectHook isPassive enqueue deps effect =
    let
        initial =
            { isPassive = isPassive, effect = effect, cleanup = Nothing, deps = Nothing, pendingDeps = Nothing }
    in
    nextHook (EffectHook initial)
        |> Job.andThen
            (\( ( component, index ), hook ) ->
                case hook of
                    EffectHook old ->
                        Job.when (old.deps /= Just deps)
                            (Job.modify
                                (setHook ( component, index ) (EffectHook { old | effect = effect, pendingDeps = Just deps })
                                    >> updateComponent component (enqueue index)
                                )
                            )

                    _ ->
                        Job.fail "The order of the hooks has changed"
            )


{-| `known` reads the value of a hook with the same deps, `toHook` keeps a new one.
-}
memoize :
    List Dep
    -> (List Dep -> Hook c v msg env -> Maybe a)
    -> (a -> Hook c v msg env)
    -> Render c v msg env a
    -> Render c v msg env a
memoize deps known toHook compute world =
    let
        ( id, index ) =
            world.current

        old =
            Arena.get id world.components
                |> Maybe.andThen (.hooks >> Array.get index)
                |> Maybe.andThen (known deps)

        keep value =
            nextHook (toHook value)
                |> Job.andThen (\( hook, _ ) -> Job.modify (setHook hook (toHook value)))
                |> Job.map (\_ -> value)
    in
    case old of
        Just value ->
            ( Ok value, { world | current = ( id, index + 1 ) } )

        Nothing ->
            Job.andThen keep compute world


useMemo : Slot s v -> List Dep -> (() -> s) -> Render c v msg env s
useMemo slot deps compute =
    let
        known new hook =
            case hook of
                MemoHook old value ->
                    if old == new then
                        slot.unwrap value

                    else
                        Nothing

                _ ->
                    Nothing
    in
    memoize deps known (slot.wrap >> MemoHook deps) (\world -> ( Ok (compute ()), world ))


{-| useMemo for a vnode. The vnode is numbered, so that Preact's "same vnode" test holds for it.
-}
useMemoChild : List Dep -> (() -> Child c v msg) -> Render c v msg env (Child c v msg)
useMemoChild deps compute =
    let
        known new hook =
            case hook of
                ChildHook old child ->
                    if old == new then
                        Just child

                    else
                        Nothing

                _ ->
                    Nothing
    in
    memoize deps known (ChildHook deps) <|
        \world ->
            let
                ( child, last ) =
                    VNode.stamp (compute ()) world.lastOriginal
            in
            ( Ok child, { world | lastOriginal = last } )


useCallback : List Dep -> Handler msg -> Render c v msg env (Handler msg)
useCallback deps handler =
    let
        known new hook =
            case hook of
                HandlerHook old kept ->
                    if old == new then
                        Just kept

                    else
                        Nothing

                _ ->
                    Nothing
    in
    memoize deps known (HandlerHook deps) (Job.succeed handler)


{-| A ref to a DOM node, by the number of its hook.
-}
useRef : Render c v msg env HookId
useRef =
    nextHook RefHook |> Job.map Tuple.first


useContext : Context s v -> Render c v msg env s
useContext context =
    nextHook (ContextHook False)
        |> Job.andThen
            (\( ( id, index ), hook ) world ->
                case Arena.get id world.components |> Maybe.andThen (.context >> Dict.get context.id) of
                    Nothing ->
                        ( Ok context.default, world )

                    Just provider ->
                        ( Ok (valueOf context provider world)
                        , case hook of
                            ContextHook True ->
                                world

                            _ ->
                                world |> setHook ( id, index ) (ContextHook True) |> subscribe id provider
                        )
            )


valueOf : Context s v -> Int -> World c v msg env -> s
valueOf context provider world =
    case Arena.get provider world.components |> Maybe.map .component of
        Just (VNode.Provider _ value) ->
            Maybe.withDefault context.default (context.slot.unwrap value)

        _ ->
            context.default


subscribe : Int -> Int -> World c v msg env -> World c v msg env
subscribe id provider world =
    world
        |> updateComponent provider (\instance -> { instance | subscribers = Set.insert id instance.subscribers })
        |> updateComponent id (\instance -> { instance | providers = provider :: instance.providers })
