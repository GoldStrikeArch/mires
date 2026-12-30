module Component exposing
    ( catchError, componentOf, definitionOf, enqueueRender, fire, runScript
    )

{-| setState, forceUpdate and enqueueRender of component.js, and diff/catch-error.js.
-}

import Arena
import Array
import Dict
import Dom
import Job exposing (Job)
import Queue
import VNode exposing (Component(..), HookId, Script, Step(..), Update(..))
import World exposing (Callback(..), Class(..), Event, Hook(..), Instance, Op(..), World, emit, updateComponent, updateScheduler)


{-| The component of a node, with its number.
-}
componentOf : Int -> World c v msg env -> Maybe ( Int, Instance c v msg env )
componentOf node world =
    Arena.get node world.nodes
        |> Maybe.andThen .component
        |> Maybe.andThen (\id -> Arena.get id world.components |> Maybe.map (Tuple.pair id))


{-| Fragments and providers have none; Diff.elm renders them.
-}
definitionOf : Component c v -> World c v msg env -> Maybe (Class c v msg env)
definitionOf component world =
    case component of
        Custom props ->
            Just (world.define props)

        _ ->
            Nothing


enqueueRender : Int -> World c v msg env -> World c v msg env
enqueueRender id world =
    case Arena.get id world.components of
        Just instance ->
            if instance.isDirty then
                world

            else
                let
                    scheduler =
                        world.scheduler
                in
                { world
                    | components = Arena.set id { instance | isDirty = True } world.components
                    , scheduler =
                        { scheduler
                            | renderQueue = Queue.push id scheduler.renderQueue
                            , renderCount = scheduler.renderCount + 1
                            , isRenderScheduled = scheduler.isRenderScheduled || scheduler.renderCount == 0
                        }
                }

        Nothing ->
            world


update : Event -> Update msg -> World c v msg env -> World c v msg env
update event change world =
    case change of
        Dispatch hook message ->
            dispatch hook message world

        SetState id message callback ->
            case Arena.get id world.components of
                Just instance ->
                    world
                        |> updateComponent id
                            (\_ ->
                                { instance
                                    | nextState = Maybe.map (nextState event message instance world) instance.nextState
                                    , stateCallbacks = instance.stateCallbacks ++ present callback
                                }
                            )
                        |> enqueueRender id

                Nothing ->
                    world

        ForceUpdate id callback ->
            world
                |> updateComponent id
                    (\instance ->
                        { instance
                            | isForced = True
                            , renderCallbacks = instance.renderCallbacks ++ List.map Call (present callback)
                        }
                    )
                |> enqueueRender id


{-| An empty script stands for the callback that was not passed.
-}
present : Script -> List Script
present callback =
    if List.isEmpty callback then
        []

    else
        [ callback ]


nextState : Event -> msg -> Instance c v msg env -> World c v msg env -> v -> v
nextState event message instance world state =
    case definitionOf instance.component world of
        Just (Class definition) ->
            definition.update event message state

        Nothing ->
            state


{-| The dispatch function of useReducer.
-}
dispatch : HookId -> msg -> World c v msg env -> World c v msg env
dispatch ( id, index ) message world =
    case Arena.get id world.components |> Maybe.andThen (\instance -> Array.get index instance.hooks) of
        Just (ReducerHook hook) ->
            let
                current =
                    Maybe.withDefault hook.value hook.next

                ( next, env ) =
                    hook.reduce message current world.env

                after =
                    { world | env = env }
            in
            if hook.isSame current next then
                after

            else
                after
                    |> updateComponent id
                        (\instance ->
                            { instance
                                | hooks = Array.set index (ReducerHook { hook | next = Just next }) instance.hooks
                            }
                        )
                    |> enqueueRender id

        _ ->
            world


{-| The event proxy of diff/props.js. An event that is still bubbling does not call a listener that an
earlier one attached above it.
-}
fire : { dom : Int, name : String, dispatched : Maybe Int, event : Event } -> World c v msg env -> World c v msg env
fire { dom, name, dispatched, event } world =
    case Arena.get dom world.doms |> Maybe.andThen (.listeners >> List.filter (\it -> it.name == name) >> List.head) of
        Just listener ->
            let
                run =
                    List.foldl (update event)

                handler =
                    Maybe.withDefault [] listener.handler
            in
            case dispatched of
                Nothing ->
                    run (emit (StampEvent world.eventClock) { world | eventClock = world.eventClock + 1 }) handler

                Just time ->
                    if time < listener.attached then
                        world

                    else
                        run world handler

        Nothing ->
            world


runScript : Script -> Job (World c v msg env) ()
runScript =
    Job.forEach runStep


runStep : Step -> Job (World c v msg env) ()
runStep step world =
    case step of
        Log entry ->
            ( Ok (), { world | journal = entry :: world.journal } )

        SetTitle ref title ->
            case Dict.get ref world.refs of
                Just dom ->
                    ( Ok (), emit (Title dom title) world )

                Nothing ->
                    ( Err "the ref is not attached", world )

        Fail error ->
            ( Err error, world )


{-| Offers the error to the components from the node `parent` up. Without a taker the last error goes
on.
-}
catchError : String -> Maybe Int -> Job (World c v msg env) ()
catchError error parent world =
    case parent of
        Nothing ->
            ( Err error, updateScheduler (\scheduler -> { scheduler | renderCount = 0 }) world )

        Just node ->
            case componentOf node world of
                Nothing ->
                    catchError error (parentOf node world) world

                Just ( id, instance ) ->
                    if instance.isProcessingException then
                        catchError error (parentOf instance.node world) world

                    else
                        case handleError id instance error world of
                            ( Ok True, after ) ->
                                ( Ok ()
                                , updateComponent id (\taker -> { taker | hasPendingError = True }) after
                                )

                            ( Ok False, after ) ->
                                catchError error (parentOf instance.node after) after

                            ( Err next, after ) ->
                                catchError next (parentOf instance.node after) after


parentOf : Int -> World c v msg env -> Maybe Int
parentOf node world =
    Arena.get node world.nodes |> Maybe.andThen .parent


{-| True when the component took the error and is going to render again.
-}
handleError : Int -> Instance c v msg env -> String -> Job (World c v msg env) Bool
handleError id instance error world =
    let
        forced =
            updateComponent id (\it -> { it | isForced = True }) world
    in
    case definitionOf instance.component world of
        Just (Class { stateFromError, didCatch }) ->
            let
                derived =
                    case stateFromError of
                        Just toState ->
                            forced
                                |> updateComponent id (\it -> { it | nextState = Just (toState error) })
                                |> enqueueRender id

                        Nothing ->
                            forced

                isDirty after =
                    Arena.get id after.components |> Maybe.map .isDirty |> Maybe.withDefault False
            in
            derived
                |> (runScript (didCatch |> Maybe.map (\script -> script error) |> Maybe.withDefault [])
                        |> Job.next (Job.get isDirty)
                        |> Job.map ((&&) (stateFromError /= Nothing || didCatch /= Nothing))
                   )

        Nothing ->
            ( Ok False, forced )
