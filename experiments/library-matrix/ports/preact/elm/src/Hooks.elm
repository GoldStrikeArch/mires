module Hooks exposing (afterDiff, allowsUpdate, beforeRender, beforeUnmount, flushAfterPaint, flushUnmountCleanups, runLayoutEffects)

{-| The side of preact/hooks that Preact reaches through its options.
-}

import Arena
import Array
import Component exposing (catchError, componentOf, runScript)
import Job exposing (Job)
import Queue
import VNode exposing (Script)
import World exposing (Callback(..), Hook(..), Instance, World, updateComponent, updateScheduler)


getHook : Int -> Int -> World c v msg env -> Maybe (Hook c v msg env)
getHook id index world =
    Arena.get id world.components |> Maybe.andThen (\instance -> Array.get index instance.hooks)


setHook : Int -> Int -> Hook c v msg env -> World c v msg env -> World c v msg env
setHook id index hook =
    updateComponent id (\instance -> { instance | hooks = Array.set index hook instance.hooks })


invokeCleanup : Int -> Int -> Job (World c v msg env) ()
invokeCleanup id index world =
    case getHook id index world of
        Just (EffectHook hook) ->
            world
                |> setHook id index (EffectHook { hook | cleanup = Nothing })
                |> runScript (Maybe.withDefault [] hook.cleanup)

        _ ->
            ( Ok (), world )


invokeEffect : Int -> Int -> Job (World c v msg env) ()
invokeEffect id index world =
    case getHook id index world of
        Just (EffectHook hook) ->
            world
                |> (runScript hook.effect.run
                        |> Job.next
                            (Job.modify (setHook id index (EffectHook { hook | cleanup = hook.effect.cleanup })))
                   )

        _ ->
            ( Ok (), world )


{-| All cleanups before the first effect.
-}
runEffects : Int -> List Int -> Job (World c v msg env) ()
runEffects id effects =
    Job.forEach (invokeCleanup id) effects |> Job.next (Job.forEach (invokeEffect id) effects)


{-| Runs the effects that are still pending from the last render and makes the component current.
-}
beforeRender : Int -> Job (World c v msg env) ()
beforeRender id world =
    let
        pending =
            Arena.get id world.components |> Maybe.map .pendingEffects |> Maybe.withDefault []

        prepare instance =
            { instance | pendingEffects = [], hooks = Array.map applyNext instance.hooks }
    in
    world
        |> (runEffects id pending
                |> Job.next (Job.modify (updateComponent id prepare))
                |> Job.next (Job.modify (\after -> { after | current = ( id, 0 ) }))
           )


applyNext : Hook c v msg env -> Hook c v msg env
applyNext hook =
    case hook of
        ReducerHook state ->
            case state.next of
                Just value ->
                    ReducerHook { state | value = value, next = Nothing }

                Nothing ->
                    hook

        EffectHook effect ->
            EffectHook { effect | pendingDeps = Nothing }

        _ ->
            hook


{-| The shouldComponentUpdate that useReducer adds; `Nothing` without such a hook. Batched updates can
restore the original value, and then need no render.
-}
allowsUpdate : { hasNewProps : Bool } -> Array.Array (Hook c v msg env) -> Maybe Bool
allowsUpdate { hasNewProps } hooks =
    let
        visit hook ( hasState, isUpdated, isChanged ) =
            case hook of
                ReducerHook { value, next, isSame } ->
                    case next of
                        Just new ->
                            ( True, True, isChanged || not (isSame value new) )

                        Nothing ->
                            ( True, isUpdated, isChanged )

                _ ->
                    ( hasState, isUpdated, isChanged )
    in
    case Array.foldl visit ( False, False, hasNewProps ) hooks of
        ( False, _, _ ) ->
            Nothing

        ( True, isUpdated, isChanged ) ->
            Just (not isUpdated || isChanged)


afterDiff : Int -> World c v msg env -> World c v msg env
afterDiff node world =
    case componentOf node world of
        Just ( id, instance ) ->
            if Array.isEmpty instance.hooks then
                world

            else
                world
                    |> queuePending id instance
                    |> updateComponent id (\_ -> { instance | hooks = Array.map applyDeps instance.hooks })

        Nothing ->
            world


{-| Preact asks for a frame when the first effect is queued.
-}
queuePending : Int -> Instance c v msg env -> World c v msg env -> World c v msg env
queuePending id instance world =
    if List.isEmpty instance.pendingEffects then
        world

    else
        updateScheduler
            (\scheduler ->
                { scheduler
                    | afterPaintEffects = Queue.push id scheduler.afterPaintEffects
                    , areEffectsScheduled = scheduler.areEffectsScheduled || Queue.isEmpty scheduler.afterPaintEffects
                }
            )
            world


queueCleanup : { cleanup : Script, survivor : Maybe Int } -> World c v msg env -> World c v msg env
queueCleanup item =
    updateScheduler
        (\scheduler ->
            { scheduler
                | unmountCleanups = Queue.push item scheduler.unmountCleanups
                , areEffectsScheduled = scheduler.areEffectsScheduled || Queue.isEmpty scheduler.unmountCleanups
            }
        )


setCleanups : Queue.Queue { cleanup : Script, survivor : Maybe Int } -> World c v msg env -> World c v msg env
setCleanups cleanups =
    updateScheduler (\scheduler -> { scheduler | unmountCleanups = cleanups })


applyDeps : Hook c v msg env -> Hook c v msg env
applyDeps hook =
    case hook of
        EffectHook effect ->
            if effect.pendingDeps == Nothing then
                hook

            else
                EffectHook { effect | deps = effect.pendingDeps }

        _ ->
            hook


{-| The commit: an error skips only the other effects of its component, whose boundary gets it later.
-}
runLayoutEffects : Int -> World c v msg env -> World c v msg env
runLayoutEffects id world =
    let
        callbacks =
            Arena.get id world.components |> Maybe.map .renderCallbacks |> Maybe.withDefault []

        ( effects, others ) =
            List.foldr split ( [], [] ) callbacks

        ( result, after ) =
            runEffects id effects world

        remaining =
            case result of
                Ok () ->
                    others

                Err error ->
                    [ Call [ VNode.Fail error ] ]
    in
    if List.isEmpty effects then
        world

    else
        updateComponent id (\instance -> { instance | renderCallbacks = remaining }) after


split : Callback c v -> ( List Int, List (Callback c v) ) -> ( List Int, List (Callback c v) )
split callback ( effects, others ) =
    case callback of
        LayoutEffect index ->
            ( index :: effects, others )

        _ ->
            ( effects, callback :: others )


beforeUnmount : Int -> Job (World c v msg env) ()
beforeUnmount node world =
    case componentOf node world of
        Just ( id, instance ) ->
            let
                ( failure, after ) =
                    Array.foldl (unmountHook (survivorAbove node world)) ( Nothing, world ) instance.hooks

                cleared =
                    updateComponent id (\it -> { it | hooks = Array.empty, pendingEffects = [] }) after
            in
            case failure of
                Just error ->
                    catchError error (Arena.get instance.node cleared.nodes |> Maybe.andThen .parent) cleared

                Nothing ->
                    ( Ok (), cleared )

        Nothing ->
            ( Ok (), world )


unmountHook :
    Maybe Int
    -> Hook c v msg env
    -> ( Maybe String, World c v msg env )
    -> ( Maybe String, World c v msg env )
unmountHook survivor hook ( failure, world ) =
    case hook of
        EffectHook { isPassive, cleanup } ->
            case cleanup of
                Nothing ->
                    ( failure, world )

                Just script ->
                    if isPassive then
                        ( failure, queueCleanup { cleanup = script, survivor = survivor } world )

                    else
                        case runScript script world of
                            ( Ok (), after ) ->
                                ( failure, after )

                            ( Err error, after ) ->
                                ( Just error, after )

        _ ->
            ( failure, world )


{-| The mounted component that gets the errors of a passive cleanup after the unmount.
-}
survivorAbove : Int -> World c v msg env -> Maybe Int
survivorAbove node world =
    case Arena.get node world.nodes |> Maybe.andThen .parent of
        Just parent ->
            case componentOf parent world of
                Just ( id, instance ) ->
                    if instance.parentDom /= Nothing then
                        Just id

                    else
                        survivorAbove parent world

                Nothing ->
                    survivorAbove parent world

        Nothing ->
            Nothing


{-| The paint flush reports errors to the surviving component above. The render queue keeps them for
that flush.
-}
flushUnmountCleanups : { isPaint : Bool } -> Job (World c v msg env) ()
flushUnmountCleanups flush world =
    flushCleanups flush Queue.empty world


flushCleanups :
    { isPaint : Bool }
    -> Queue.Queue { cleanup : Script, survivor : Maybe Int }
    -> Job (World c v msg env) ()
flushCleanups flush deferred world =
    case Queue.pop world.scheduler.unmountCleanups of
        Nothing ->
            ( Ok (), setCleanups deferred world )

        Just ( item, rest ) ->
            case runScript item.cleanup (setCleanups rest world) of
                ( Ok (), after ) ->
                    flushCleanups flush deferred after

                ( Err error, after ) ->
                    if flush.isPaint then
                        let
                            node =
                                item.survivor
                                    |> Maybe.andThen (\id -> Arena.get id after.components)
                                    |> Maybe.map .node
                        in
                        after |> (catchError error node |> Job.next (flushCleanups flush deferred))

                    else
                        flushCleanups flush
                            (Queue.push { item | cleanup = [ VNode.Fail error ] } deferred)
                            after


flushAfterPaint : Job (World c v msg env) ()
flushAfterPaint =
    flushUnmountCleanups { isPaint = True }
        |> Job.next flushEffects
        |> Job.next
            (\world ->
                if Queue.isEmpty world.scheduler.unmountCleanups then
                    ( Ok (), world )

                else
                    flushAfterPaint world
            )


flushEffects : Job (World c v msg env) ()
flushEffects world =
    case Queue.pop world.scheduler.afterPaintEffects of
        Nothing ->
            ( Ok (), world )

        Just ( id, rest ) ->
            case flushComponent id (updateScheduler (\scheduler -> { scheduler | afterPaintEffects = rest }) world) of
                ( Ok (), after ) ->
                    flushEffects after

                failed ->
                    failed


flushComponent : Int -> Job (World c v msg env) ()
flushComponent id world =
    case Arena.get id world.components of
        Just instance ->
            let
                clear =
                    updateComponent id (\it -> { it | pendingEffects = [] })
            in
            case runEffects id instance.pendingEffects world of
                ( Ok (), after ) ->
                    ( Ok (), clear after )

                ( Err error, after ) ->
                    catchError error (Arena.get instance.node after.nodes |> Maybe.andThen .parent) (clear after)

        Nothing ->
            ( Ok (), world )
