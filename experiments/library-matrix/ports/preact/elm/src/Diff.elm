module Diff exposing (Place, commitRoot, diff)

{-| The diff of diff/index.js and diffChildren of diff/children.js, which call each other.
-}

import Arena
import Array
import Children exposing (Placement, applyRef)
import Component exposing (catchError, definitionOf, enqueueRender, runScript)
import Dict
import Dom
import Hooks
import Job exposing (Job)
import Props
import Set
import VNode exposing (Attribute, Child(..), Component(..), Kind(..), Primitive(..), Ref(..), Value(..))
import World exposing (Callback(..), Context, Class(..), Instance, Namespace(..), Op(..), World, emit, updateComponent, updateNode)


{-| Where the DOM of a vnode goes.
-}
type alias Place =
    { parentDom : Int, context : Context, namespace : Namespace }


{-| Returns the DOM node after those of the node, where its next sibling belongs.
-}
diff : Place -> Int -> Maybe Int -> Maybe Int -> Job (World c v msg env) (Maybe Int)
diff place id oldId oldDom world =
    case Arena.get id world.nodes of
        Nothing ->
            ( Ok oldDom, world )

        Just node ->
            let
                old =
                    oldId |> Maybe.andThen (\it -> Arena.get it world.nodes)
            in
            world
                |> (diffKind place id node old oldDom
                        |> Job.andThen (\next -> Job.modify (Hooks.afterDiff id) |> Job.map (\_ -> next))
                   )


diffKind : Place -> Int -> World.Node c v msg -> Maybe (World.Node c v msg) -> Maybe Int -> Job (World c v msg env) (Maybe Int)
diffKind place id node old oldDom world =
    let
        setDom dom =
            Job.modify (updateNode id (\it -> { it | dom = Just dom })) |> Job.map (\_ -> Just dom)
    in
    case node.vnode.kind of
        TextKind text ->
            world |> (diffText place text old |> Job.andThen setDom)

        ElementKind tag attributes children ->
            world |> (diffElement place id tag attributes children old |> Job.andThen setDom)

        ComponentKind component children ->
            let
                committed =
                    world.commit.components

                recovered error after =
                    recover id old { after | commit = { components = committed, refs = after.commit.refs } }
                        |> (catchError error node.parent |> Job.map (\_ -> oldDom))
            in
            world |> Job.attempt recovered (diffComponent place id node component children old oldDom)


diffText : Place -> String -> Maybe (World.Node c v msg) -> Job (World c v msg env) Int
diffText place text old world =
    case old |> Maybe.andThen .dom of
        Nothing ->
            Dom.createText place.parentDom text world |> Tuple.mapFirst Ok

        Just dom ->
            let
                -- Preact takes an empty old text for a missing one and writes the new text again.
                isUnchanged =
                    text /= "" && isText text (Maybe.map (.vnode >> .kind) old)
            in
            if isUnchanged then
                ( Ok dom, world )

            else
                ( Ok dom, emit (SetData dom text) world )


isText : String -> Maybe (Kind c v msg) -> Bool
isText text kind =
    case kind of
        Just (TextKind old) ->
            old == text

        _ ->
            False


diffElement :
    Place
    -> Int
    -> String
    -> List (Attribute msg)
    -> Child c v msg
    -> Maybe (World.Node c v msg)
    -> Job (World c v msg env) Int
diffElement place id tag attributes children old world =
    let
        namespace =
            if tag == "svg" then
                Svg

            else
                place.namespace

        ( dom, created ) =
            case old |> Maybe.andThen .dom of
                Just existing ->
                    ( existing, world )

                Nothing ->
                    Dom.createElement place.parentDom namespace tag world

        oldAttributes =
            case Maybe.map (.vnode >> .kind) old of
                Just (ElementKind _ previous _) ->
                    previous

                _ ->
                    []

        firstOldDom =
            old
                |> Maybe.andThen
                    (\it ->
                        if it.children == Nothing then
                            Nothing

                        else
                            World.firstDom 0 it created.nodes
                    )
    in
    created
        |> removeAttributes dom namespace attributes oldAttributes
        |> setAttributes dom namespace oldAttributes attributes
        |> (diffChildren { place | parentDom = dom, namespace = namespace } id children old firstOldDom
                |> Job.next (Job.modify (syncInput dom attributes))
                |> Job.map (\_ -> dom)
           )


removeAttributes :
    Int
    -> Namespace
    -> List (Attribute msg)
    -> List (Attribute msg)
    -> World c v msg env
    -> World c v msg env
removeAttributes dom namespace attributes oldAttributes world =
    let
        remove old =
            if Props.find old.name attributes == Nothing then
                Props.setProperty dom namespace old.name Nothing old.value

            else
                identity
    in
    List.foldl remove world oldAttributes


setAttributes :
    Int
    -> Namespace
    -> List (Attribute msg)
    -> List (Attribute msg)
    -> World c v msg env
    -> World c v msg env
setAttributes dom namespace oldAttributes attributes world =
    let
        set { name, value } =
            if name == "value" || name == "checked" then
                identity

            else
                case Props.find name oldAttributes of
                    Just old ->
                        if isSameValue old.value value then
                            identity

                        else
                            Props.setProperty dom namespace name value old.value

                    Nothing ->
                        Props.setProperty dom namespace name value Nothing
    in
    List.foldl set world attributes


{-| Preact compares styles by identity, and every render makes a new one.
-}
isSameValue : Maybe (Value msg) -> Maybe (Value msg) -> Bool
isSameValue old new =
    case new of
        Just (StyleValue _) ->
            False

        _ ->
            old == new


{-| The user may have changed `value` and `checked` since the last render, so the host compares them
with the DOM.
-}
syncInput : Int -> List (Attribute msg) -> World c v msg env -> World c v msg env
syncInput dom attributes world =
    let
        primitive name =
            case Props.find name attributes |> Maybe.andThen .value of
                Just (PlainValue value) ->
                    Just value

                _ ->
                    Nothing

        withValue =
            case primitive "value" of
                Just (String value) ->
                    emit (SyncValue dom value) world

                _ ->
                    world
    in
    case primitive "checked" of
        Just (Bool checked) ->
            emit (SyncChecked dom checked) withValue

        _ ->
            withValue


diffComponent :
    Place
    -> Int
    -> World.Node c v msg
    -> Component c v
    -> Child c v msg
    -> Maybe (World.Node c v msg)
    -> Maybe Int
    -> Job (World c v msg env) (Maybe Int)
diffComponent place id node type_ children old oldDom world =
    let
        existing =
            old
                |> Maybe.andThen
                    (\it ->
                        it.component
                            |> Maybe.andThen (\number -> Arena.get number world.components |> Maybe.map (Tuple.pair number))
                            |> Maybe.map (Tuple.pair it)
                    )
    in
    case existing of
        Nothing ->
            let
                ( component, components ) =
                    Arena.add (mount place id node type_ children world) world.components
            in
            { world | components = components }
                |> updateNode id (\it -> { it | component = Just component })
                |> renderComponent place id old component node type_ children oldDom

        Just ( oldNode, ( component, instance ) ) ->
            let
                claimed =
                    { instance
                        | node = id
                        , isProcessingException = instance.isProcessingException || instance.hasPendingError
                    }

                isSame =
                    node.original == oldNode.original

                ( allowsUpdate, asked ) =
                    if isSame && not instance.isDirty then
                        ( False, world )

                    else if instance.isForced then
                        ( True, world )

                    else
                        shouldUpdate claimed node type_ world

                next =
                    asked
                        |> updateNode id (\it -> { it | component = Just component })
                        |> updateComponent component
                            (\_ ->
                                { claimed
                                    | renderCallbacks =
                                        if allowsUpdate then
                                            instance.renderCallbacks ++ didUpdate instance world

                                        else
                                            instance.renderCallbacks
                                }
                            )
            in
            if allowsUpdate then
                renderComponent place id old component node type_ children oldDom next

            else
                skipUpdate id oldNode component isSame node type_ children next


mount : Place -> Int -> World.Node c v msg -> Component c v -> Child c v msg -> World c v msg env -> Instance c v msg env
mount place id node type_ children world =
    let
        ( initialState, didMount ) =
            case definitionOf type_ world of
                Just (Class definition) ->
                    ( definition.initialState, definition.didMount )

                Nothing ->
                    ( Nothing, Nothing )
    in
    { component = type_
    , children = children
    , props = node.props
    , state = initialState
    , nextState = initialState
    , context = place.context
    , globalContext = place.context
    , node = id
    , parentDom = Nothing
    , isProcessingException = False
    , hasPendingError = False
    , isForced = False
    , isDirty = True
    , renderCallbacks = didMount |> Maybe.map (Call >> List.singleton) |> Maybe.withDefault []
    , stateCallbacks = []
    , hooks = Array.empty
    , pendingEffects = []
    , providers = []
    , subscribers = Set.empty
    }


didUpdate : Instance c v msg env -> World c v msg env -> List (Callback c v)
didUpdate instance world =
    case ( instance.component, definitionOf instance.component world ) of
        ( Custom props, Just (Class definition) ) ->
            if definition.didUpdate == Nothing then
                []

            else
                [ DidUpdate props instance.state ]

        _ ->
            []


{-| shouldComponentUpdate of the class, of its hooks, or of a provider, which forces its subscribers
when the value changes.
-}
shouldUpdate : Instance c v msg env -> World.Node c v msg -> Component c v -> World c v msg env -> ( Bool, World c v msg env )
shouldUpdate instance node type_ world =
    case ( instance.component, type_ ) of
        ( Provider _ oldValue, Provider _ value ) ->
            let
                force subscriber =
                    updateComponent subscriber (\it -> { it | isForced = True }) >> enqueueRender subscriber
            in
            if oldValue == value then
                ( True, world )

            else
                ( True, Set.foldl force world instance.subscribers )

        ( Custom _, Custom next ) ->
            case Hooks.allowsUpdate { hasNewProps = instance.props /= node.props } instance.hooks of
                Just isAllowed ->
                    ( isAllowed, world )

                Nothing ->
                    case definitionOf instance.component world of
                        Just (Class definition) ->
                            ( definition.shouldUpdate |> Maybe.map (\test -> test next) |> Maybe.withDefault True, world )

                        Nothing ->
                            ( True, world )

        _ ->
            ( True, world )


skipUpdate :
    Int
    -> World.Node c v msg
    -> Int
    -> Bool
    -> World.Node c v msg
    -> Component c v
    -> Child c v msg
    -> Job (World c v msg env) (Maybe Int)
skipUpdate id old component isSame node type_ children world =
    let
        accept instance =
            if isSame then
                instance

            else
                { instance
                    | component = type_
                    , children = children
                    , props = node.props
                    , state = instance.nextState
                    , isDirty = False
                }

        after =
            world
                |> updateNode id (\it -> { it | dom = old.dom })
                |> adoptChildren id old.children
                |> updateComponent component (accept >> flushStateCallbacks)
                |> addToCommit component
    in
    ( Ok (World.domSibling old after.nodes), after )


renderComponent :
    Place
    -> Int
    -> Maybe (World.Node c v msg)
    -> Int
    -> World.Node c v msg
    -> Component c v
    -> Child c v msg
    -> Maybe Int
    -> Job (World c v msg env) (Maybe Int)
renderComponent place id old component node type_ children oldDom world =
    let
        prepare instance =
            { instance
                | context = place.context
                , component = type_
                , children = children
                , props = node.props
                , parentDom = Just place.parentDom
                , isForced = False
                , isDirty = False
            }

        finish instance =
            { instance | isProcessingException = False, hasPendingError = instance.hasPendingError && not instance.isProcessingException }
    in
    world
        |> updateComponent component prepare
        |> (Hooks.beforeRender component
                |> Job.next (renderType component)
                |> Job.andThen
                    (\rendered ->
                        Job.modify (updateComponent component flushStateCallbacks)
                            |> Job.next (diffChildren (childPlace component type_ place) id (unwrap rendered) old oldDom)
                    )
                |> Job.andThen
                    (\next ->
                        Job.modify (addToCommit component >> updateComponent component finish)
                            |> Job.map (\_ -> next)
                    )
           )


renderType : Int -> Job (World c v msg env) (Child c v msg)
renderType id world =
    case Arena.get id world.components of
        Just instance ->
            let
                current =
                    updateComponent id (\it -> { it | state = it.nextState }) world
            in
            case definitionOf instance.component world of
                Just (Class { render }) ->
                    render { id = id, state = instance.nextState, children = instance.children } current

                Nothing ->
                    ( Ok instance.children, current )

        Nothing ->
            ( Ok Hole, world )


{-| A provider hands itself to its subtree.
-}
childPlace : Int -> Component c v -> Place -> Place
childPlace id type_ place =
    case type_ of
        Provider context _ ->
            { place | context = Dict.insert context id place.context }

        _ ->
            place


{-| The children of an unkeyed fragment at the root of a component.
-}
unwrap : Child c v msg -> Child c v msg
unwrap rendered =
    case rendered of
        Node { kind, key } ->
            case ( kind, key ) of
                ( ComponentKind Fragment children, Nothing ) ->
                    children

                _ ->
                    rendered

        _ ->
            rendered


flushStateCallbacks : Instance c v msg env -> Instance c v msg env
flushStateCallbacks instance =
    if List.isEmpty instance.stateCallbacks then
        instance

    else
        { instance
            | renderCallbacks = instance.renderCallbacks ++ List.map Call instance.stateCallbacks
            , stateCallbacks = []
        }


addToCommit : Int -> World c v msg env -> World c v msg env
addToCommit id world =
    let
        hasCallbacks =
            Arena.get id world.components |> Maybe.map (.renderCallbacks >> List.isEmpty >> not) |> Maybe.withDefault False

        commit =
            world.commit
    in
    if hasCallbacks then
        { world | commit = { commit | components = id :: commit.components } }

    else
        world


adoptChildren : Int -> Maybe (Array.Array (Maybe Int)) -> World c v msg env -> World c v msg env
adoptChildren id children world =
    let
        adopt child after =
            case child of
                Just number ->
                    updateNode number (\it -> { it | parent = Just id }) after

                Nothing ->
                    after
    in
    updateNode id (\it -> { it | children = children }) world
        |> (\after -> Array.foldl adopt after (Maybe.withDefault Array.empty children))


{-| After an error the node keeps the old DOM and children, and renders in full the next time.
-}
recover : Int -> Maybe (World.Node c v msg) -> World c v msg env -> World c v msg env
recover id old world =
    let
        children =
            case Arena.get id world.nodes |> Maybe.andThen .children of
                Nothing ->
                    old |> Maybe.andThen .children |> Maybe.withDefault Array.empty |> Just

                own ->
                    own
    in
    world
        |> updateNode id (\it -> { it | original = 0, dom = Maybe.andThen .dom old })
        |> adoptChildren id children
        |> markAsForced id


markAsForced : Int -> World c v msg env -> World c v msg env
markAsForced id world =
    case Arena.get id world.nodes of
        Just { component, children } ->
            let
                force number =
                    updateComponent number (\it -> { it | isForced = True })

                marked =
                    component |> Maybe.map (\number -> force number world) |> Maybe.withDefault world
            in
            Array.foldl (\child after -> child |> Maybe.map (\number -> markAsForced number after) |> Maybe.withDefault after)
                marked
                (Maybe.withDefault Array.empty children)

        Nothing ->
            world


diffChildren :
    Place
    -> Int
    -> Child c v msg
    -> Maybe (World.Node c v msg)
    -> Maybe Int
    -> Job (World c v msg env) (Maybe Int)
diffChildren place parent rendered oldParent oldDom =
    let
        oldChildren =
            oldParent |> Maybe.andThen .children |> Maybe.withDefault Array.empty
    in
    Children.constructNewChildren parent rendered oldChildren oldDom
        |> Job.andThen (\( placements, start ) -> diffPlacements place placements { oldDom = start, firstDom = Nothing })
        |> Job.andThen
            (\end ->
                Job.modify (updateNode parent (\it -> { it | dom = end.firstDom })) |> Job.map (\_ -> end.oldDom)
            )


diffPlacements :
    Place
    -> List Placement
    -> { oldDom : Maybe Int, firstDom : Maybe Int }
    -> Job (World c v msg env) { oldDom : Maybe Int, firstDom : Maybe Int }
diffPlacements place placements state world =
    case placements of
        [] ->
            ( Ok state, world )

        placement :: rest ->
            case diffPlacement place placement state world of
                ( Ok next, after ) ->
                    diffPlacements place rest next after

                failed ->
                    failed


diffPlacement :
    Place
    -> Placement
    -> { oldDom : Maybe Int, firstDom : Maybe Int }
    -> Job (World c v msg env) { oldDom : Maybe Int, firstDom : Maybe Int }
diffPlacement place placement { oldDom, firstDom } =
    let
        finish result world =
            case Arena.get placement.node world.nodes of
                Nothing ->
                    ( Ok { oldDom = result, firstDom = firstDom }, world )

                Just node ->
                    let
                        old =
                            placement.old |> Maybe.andThen (\id -> Arena.get id world.nodes)
                    in
                    world
                        |> (updateRef placement.node node old
                                |> Job.map
                                    (\_ ->
                                        if firstDom == Nothing then
                                            node.dom

                                        else
                                            firstDom
                                    )
                                |> Job.andThen
                                    (\first after ->
                                        let
                                            ( next, placed ) =
                                                putInPlace place placement node old oldDom result after
                                        in
                                        ( Ok { oldDom = next, firstDom = first }, forget placement.old placed )
                                    )
                           )
    in
    diff place placement.node placement.old oldDom |> Job.andThen finish


updateRef : Int -> World.Node c v msg -> Maybe (World.Node c v msg) -> Job (World c v msg env) ()
updateRef id node old =
    let
        oldRef =
            old |> Maybe.andThen (.vnode >> .ref)

        isSameVNode =
            case old of
                Just { props } ->
                    props == node.props

                Nothing ->
                    False

        detachOld ref =
            applyRef ref Nothing id (Maybe.andThen .dom old)

        attachNew ref world =
            let
                commit =
                    world.commit
            in
            { world | commit = { commit | refs = { ref = ref, dom = node.dom, node = id } :: commit.refs } }
    in
    if isSameVNode || isSameRef oldRef node.vnode.ref then
        Job.succeed ()

    else
        (oldRef |> Maybe.map detachOld |> Maybe.withDefault (Job.succeed ()))
            |> Job.next (Job.modify (node.vnode.ref |> Maybe.map attachNew |> Maybe.withDefault identity))


isSameRef : Maybe Ref -> Maybe Ref -> Bool
isSameRef old new =
    case ( old, new ) of
        ( Nothing, Nothing ) ->
            True

        ( _, Just (CallbackRef _) ) ->
            False

        _ ->
            old == new


putInPlace :
    Place
    -> Placement
    -> World.Node c v msg
    -> Maybe (World.Node c v msg)
    -> Maybe Int
    -> Maybe Int
    -> World c v msg env
    -> ( Maybe Int, World c v msg env )
putInPlace place placement node old oldDom result world =
    let
        isDom =
            VNode.isDom node.vnode

        isInPlace =
            not isDom && node.original /= 0 && oldDom /= Nothing && oldDom == Maybe.andThen .dom old
    in
    if placement.needsInsertion && not isInPlace then
        let
            isMounting =
                Maybe.map .original old |> Maybe.withDefault 0 |> (==) 0
        in
        Children.insert placement.node oldDom place.parentDom { isMounting = isMounting } world

    else if isDom then
        ( node.dom |> Maybe.andThen (\dom -> Dom.nextSibling dom world), world )

    else
        ( result, world )


{-| Preact clears `_parent` and `_dom` of the old vnode.
-}
forget : Maybe Int -> World c v msg env -> World c v msg env
forget old world =
    case old of
        Just id ->
            { world | nodes = Arena.remove id world.nodes }

        Nothing ->
            world


{-| Attaches the refs, then runs the layout effects and the callbacks of the components.
-}
commitRoot : Job (World c v msg env) ()
commitRoot world =
    let
        components =
            List.reverse world.commit.components
    in
    world
        |> (Job.forEach (\update -> applyRef update.ref update.dom update.node Nothing) (List.reverse world.commit.refs)
                |> Job.next (Job.modify (\after -> List.foldl Hooks.runLayoutEffects after components))
                |> Job.next (Job.forEach runCallbacks components)
           )


runCallbacks : Int -> Job (World c v msg env) ()
runCallbacks id world =
    case Arena.get id world.components of
        Just instance ->
            let
                recovered error after =
                    catchError error (Arena.get instance.node after.nodes |> Maybe.andThen .parent) after
            in
            world
                |> updateComponent id (\it -> { it | renderCallbacks = [] })
                |> Job.attempt recovered (Job.forEach (runCallback instance) instance.renderCallbacks)

        Nothing ->
            ( Ok (), world )


runCallback : Instance c v msg env -> Callback c v -> Job (World c v msg env) ()
runCallback instance callback world =
    case callback of
        Call script ->
            runScript script world

        DidUpdate oldProps oldState ->
            case definitionOf instance.component world of
                Just (Class definition) ->
                    runScript
                        (definition.didUpdate
                            |> Maybe.map (\toScript -> toScript oldProps oldState instance.state)
                            |> Maybe.withDefault []
                        )
                        world

                Nothing ->
                    ( Ok (), world )

        LayoutEffect _ ->
            ( Ok (), world )
