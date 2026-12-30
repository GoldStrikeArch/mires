module Render exposing (render, settle)

{-| render.js, the render queue of component.js, and the loop with which the driver settles it.
-}

import Arena
import Array
import Diff
import Hooks
import Job exposing (Job)
import Queue
import VNode exposing (Child(..), Component(..), Kind(..))
import World exposing (Commit, Instance, Node, World, updateNode, updateScheduler)


container : Int
container =
    0


{-| Renders into the container. Returns the node of the root, which the next render takes as `old`.
-}
render : Child c v msg -> Maybe Int -> Job (World c v msg env) Int
render child old world =
    let
        original =
            world.lastOriginal + 1

        ( id, nodes ) =
            Arena.add
                { vnode = { kind = ComponentKind Fragment (Many [ child ]), key = Nothing, ref = Nothing, original = original }
                , original = original
                , props = original
                , children = Nothing
                , parent = Nothing
                , depth = 0
                , index = -1
                , dom = Nothing
                , component = Nothing
                }
                world.nodes

        oldDom =
            case old |> Maybe.andThen (\it -> Arena.get it world.nodes) of
                Just node ->
                    node.dom

                Nothing ->
                    Arena.get container world.doms |> Maybe.andThen .firstChild
    in
    { world | nodes = nodes, lastOriginal = original, commit = Commit [] [] }
        |> (Diff.diff (placeOf container Nothing world) id old oldDom
                |> Job.next Diff.commitRoot
                |> Job.map (\_ -> id)
           )


placeOf : Int -> Maybe (Instance c v msg env) -> World c v msg env -> Diff.Place
placeOf parentDom instance world =
    { parentDom = parentDom
    , context = instance |> Maybe.map .globalContext |> Maybe.withDefault World.noContext
    , namespace = World.namespaceOf parentDom world
    }


{-| Synchronous rendering as `act` in preact/test-utils does it: runs the scheduled renders, then the
scheduled effects, until there are none.
-}
settle : Job (World c v msg env) ()
settle world =
    if world.scheduler.isRenderScheduled then
        world
            |> updateScheduler (\scheduler -> { scheduler | isRenderScheduled = False })
            |> (process |> Job.next settle)

    else if world.scheduler.areEffectsScheduled then
        world
            |> updateScheduler (\scheduler -> { scheduler | areEffectsScheduled = False })
            |> (Hooks.flushAfterPaint |> Job.next settle)

    else
        ( Ok (), world )


{-| Flushes the queue in the order of depth, then of insertion.
-}
process : Job (World c v msg env) ()
process world =
    let
        ( result, after ) =
            processQueue 1 world

        count =
            Queue.length after.scheduler.renderQueue
    in
    ( result
    , updateScheduler (\scheduler -> { scheduler | renderCount = count, isRenderScheduled = count > 0 }) after
    )


processQueue : Int -> Job (World c v msg env) ()
processQueue length world =
    if Queue.isEmpty world.scheduler.renderQueue then
        ( Ok (), world )

    else
        case renderNext length world of
            ( Ok (), after ) ->
                processQueue (Queue.length after.scheduler.renderQueue) after

            failed ->
                failed


renderNext : Int -> Job (World c v msg env) ()
renderNext length =
    Hooks.flushUnmountCleanups { isPaint = False }
        |> Job.next (Job.modify (sortQueue length))
        |> Job.next popAndRender


sortQueue : Int -> World c v msg env -> World c v msg env
sortQueue length world =
    let
        depth id =
            Arena.get id world.components
                |> Maybe.andThen (\instance -> Arena.get instance.node world.nodes)
                |> Maybe.map .depth
                |> Maybe.withDefault 0
    in
    if Queue.length world.scheduler.renderQueue > length then
        updateScheduler
            (\scheduler ->
                { scheduler
                    | renderQueue = Queue.toList scheduler.renderQueue |> List.sortBy depth |> Queue.fromList
                }
            )
            world

    else
        world


popAndRender : Job (World c v msg env) ()
popAndRender world =
    case Queue.pop world.scheduler.renderQueue of
        Nothing ->
            ( Ok (), world )

        Just ( id, rest ) ->
            let
                after =
                    updateScheduler (\scheduler -> { scheduler | renderQueue = rest }) world
            in
            case Arena.get id world.components of
                Just instance ->
                    case ( instance.isDirty, instance.parentDom, Arena.get instance.node world.nodes ) of
                        ( True, Just parentDom, Just old ) ->
                            renderComponent instance parentDom old after

                        _ ->
                            ( Ok (), after )

                Nothing ->
                    ( Ok (), after )


{-| Diffs a component that renders on its own with a copy of its node.
-}
renderComponent : Instance c v msg env -> Int -> Node c v msg -> Job (World c v msg env) ()
renderComponent instance parentDom old world =
    let
        ( id, nodes ) =
            Arena.add { old | original = old.original + 1 } world.nodes

        oldDom =
            if old.dom == Nothing then
                World.domSibling old world.nodes

            else
                old.dom

        replace parent =
            { parent | children = Maybe.map (Array.set old.index (Just id)) parent.children }

        adopt after =
            old.parent
                |> Maybe.map (\parent -> updateNode parent replace after)
                |> Maybe.withDefault after
                |> updateNode id (\node -> { node | original = old.original })

        finish after =
            { after | nodes = Arena.remove instance.node after.nodes }
                |> (if (Arena.get id after.nodes |> Maybe.andThen .dom) == old.dom then
                        identity

                    else
                        updateParentDom old.parent
                   )
    in
    { world | nodes = nodes, commit = Commit [] [] }
        |> (Diff.diff (placeOf parentDom (Just instance) world) id (Just instance.node) oldDom
                |> Job.next (Job.modify adopt)
                |> Job.next Diff.commitRoot
                |> Job.next (Job.modify finish)
           )


{-| The first DOM node of a component is also that of the components around it.
-}
updateParentDom : Maybe Int -> World c v msg env -> World c v msg env
updateParentDom parent world =
    case parent |> Maybe.andThen (\id -> Arena.get id world.nodes |> Maybe.map (Tuple.pair id)) of
        Just ( id, node ) ->
            if node.component == Nothing then
                world

            else
                world
                    |> updateNode id (\it -> { it | dom = World.firstChildDom it world.nodes })
                    |> updateParentDom node.parent

        Nothing ->
            world
