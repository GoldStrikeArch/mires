module Children exposing (Placement, applyRef, constructNewChildren, insert, unmount)

{-| The matching, moving and removing of diff/children.js, and applyRef and unmount of diff/index.js.
-}

import Arena exposing (Arena)
import Array exposing (Array)
import Component exposing (catchError, componentOf, definitionOf, runScript)
import Dict
import Dom
import Hooks
import Job exposing (Job)
import Set
import VNode exposing (Child(..), Component(..), Kind(..), Ref(..), VNode)
import World exposing (Class(..), World, domSibling, updateComponent, updateDom, updateNode)


type Tag
    = TextTag
    | ElementTag String
    | FragmentTag
    | ProviderTag Int
    | CustomTag String


{-| An old child, as the search for its successor sees it.
-}
type alias Candidate =
    { id : Int, key : Maybe String, tag : Tag, isFailed : Bool, isMatched : Bool }


{-| A new child, whose diff is still to come.
-}
type alias Placement =
    { node : Int, index : Int, old : Maybe Int, oldIndex : Int, isLisCandidate : Bool, needsInsertion : Bool }


type alias Matching c v msg =
    { nodes : Arena (World.Node c v msg)
    , lastOriginal : Int
    , children : List (Maybe Int)
    , placements : List Placement
    , candidates : Array (Maybe Candidate)
    , remaining : Int
    , skew : Int
    , hasMoved : Bool
    }


{-| Matches the children with the old ones and marks those to insert or move, then unmounts the old
ones that are left. Returns the placements and the DOM node to go on from.
-}
constructNewChildren :
    Int
    -> Child c v msg
    -> Array (Maybe Int)
    -> Maybe Int
    -> Job (World c v msg env) ( List Placement, Maybe Int )
constructNewChildren parent rendered oldChildren oldDom world =
    let
        items =
            case rendered of
                Many many ->
                    many

                _ ->
                    [ rendered ]

        depth =
            Arena.get parent world.nodes |> Maybe.map .depth |> Maybe.withDefault 0

        growth =
            sign (Array.length oldChildren - List.length items)

        matching =
            matchAll (matchItem world parent (depth + 1) growth)
                items
                0
                { nodes = world.nodes
                , lastOriginal = world.lastOriginal
                , children = []
                , placements = []
                , candidates = Array.map (Maybe.andThen (toCandidate world)) oldChildren
                , remaining = Array.length oldChildren
                , skew = 0
                , hasMoved = False
                }

        placements =
            if matching.hasMoved then
                markMoves matching.placements

            else
                List.reverse matching.placements

        children =
            Array.fromList (List.reverse matching.children)

        leftovers =
            if matching.remaining > 0 then
                List.filterMap unmatched (Array.toList matching.candidates)

            else
                []
    in
    { world
        | nodes = Arena.update parent (\node -> { node | children = Just children }) matching.nodes
        , lastOriginal = matching.lastOriginal
    }
        |> (unmountAll leftovers oldDom |> Job.map (Tuple.pair placements))


matchAll : (Int -> Child c v msg -> state -> state) -> List (Child c v msg) -> Int -> state -> state
matchAll match items index state =
    case items of
        [] ->
            state

        item :: rest ->
            matchAll match rest (index + 1) (match index item state)


matchItem :
    World c v msg env
    -> Int
    -> Int
    -> Int
    -> Int
    -> Child c v msg
    -> Matching c v msg
    -> Matching c v msg
matchItem world parent depth growth index item state =
    case toVNode item of
        Nothing ->
            { state | children = Nothing :: state.children }

        Just unnumbered ->
            let
                ( vnode, lastOriginal ) =
                    VNode.stampVNode unnumbered state.lastOriginal

                ( id, nodes ) =
                    Arena.add
                        { vnode = vnode
                        , original = vnode.original
                        , props = vnode.original
                        , children = Nothing
                        , parent = Just parent
                        , depth = depth
                        , index = index
                        , dom = Nothing
                        , component = Nothing
                        }
                        state.nodes

                skewedIndex =
                    index + state.skew

                oldIndex =
                    findMatchingIndex vnode.key (tagOf world vnode) state.candidates skewedIndex state.remaining

                old =
                    at oldIndex state.candidates

                isReused =
                    case old of
                        Just candidate ->
                            not candidate.isFailed

                        Nothing ->
                            False

                distance =
                    oldIndex - skewedIndex

                hasJumped =
                    isReused && abs distance > 1
            in
            { nodes = nodes
            , lastOriginal = lastOriginal
            , children = Just id :: state.children
            , placements =
                { node = id
                , index = index
                , old = Maybe.map .id old
                , oldIndex = oldIndex
                , isLisCandidate = isReused
                , needsInsertion = not isReused && VNode.isDom vnode
                }
                    :: state.placements
            , candidates =
                case old of
                    Just candidate ->
                        Array.set oldIndex (Just { candidate | isMatched = True }) state.candidates

                    Nothing ->
                        state.candidates
            , remaining =
                if oldIndex == -1 then
                    state.remaining

                else
                    state.remaining - 1
            , skew =
                if hasJumped then
                    state.skew - sign distance

                else if isReused then
                    state.skew + distance

                else if oldIndex == -1 then
                    state.skew + growth

                else
                    state.skew
            , hasMoved = state.hasMoved || hasJumped
            }


toVNode : Child c v msg -> Maybe (VNode c v msg)
toVNode child =
    case child of
        Hole ->
            Nothing

        Text text ->
            Just { kind = TextKind text, key = Nothing, ref = Nothing, original = 0 }

        Many _ ->
            Just { kind = ComponentKind Fragment child, key = Nothing, ref = Nothing, original = 0 }

        Node vnode ->
            Just vnode


tagOf : World c v msg env -> VNode c v msg -> Tag
tagOf world vnode =
    case vnode.kind of
        TextKind _ ->
            TextTag

        ElementKind tag _ _ ->
            ElementTag tag

        ComponentKind Fragment _ ->
            FragmentTag

        ComponentKind (Provider context _) _ ->
            ProviderTag context

        ComponentKind (Custom props) _ ->
            case world.define props of
                Class { name } ->
                    CustomTag name


toCandidate : World c v msg env -> Int -> Maybe Candidate
toCandidate world id =
    Arena.get id world.nodes
        |> Maybe.map
            (\node ->
                { id = id
                , key = node.vnode.key
                , tag = tagOf world node.vnode
                , isFailed = node.original == 0
                , isMatched = False
                }
            )


unmatched : Maybe Candidate -> Maybe Int
unmatched candidate =
    case candidate of
        Just { id, isMatched } ->
            if isMatched then
                Nothing

            else
                Just id

        Nothing ->
            Nothing


at : Int -> Array (Maybe a) -> Maybe a
at index items =
    Array.get index items |> Maybe.withDefault Nothing


sign : Int -> Int
sign number =
    if number > 0 then
        1

    else if number < 0 then
        -1

    else
        0


findMatchingIndex : Maybe String -> Tag -> Array (Maybe Candidate) -> Int -> Int -> Int
findMatchingIndex key tag candidates skewedIndex remaining =
    let
        isInRange =
            skewedIndex >= 0 && skewedIndex < Array.length candidates

        unmatchedHere =
            case at skewedIndex candidates of
                Just candidate ->
                    if candidate.isMatched then
                        0

                    else
                        1

                Nothing ->
                    0
    in
    if isInRange && at skewedIndex candidates == Nothing && key == Nothing then
        skewedIndex

    else if matches key tag (at skewedIndex candidates) then
        skewedIndex

    else if remaining > unmatchedHere then
        let
            before =
                search -1 key tag candidates (min skewedIndex (Array.length candidates) - 1)
        in
        if before >= 0 then
            before

        else
            search 1 key tag candidates (max (skewedIndex + 1) 0)

    else
        -1


search : Int -> Maybe String -> Tag -> Array (Maybe Candidate) -> Int -> Int
search step key tag candidates index =
    case Array.get index candidates of
        Nothing ->
            -1

        Just candidate ->
            if matches key tag candidate then
                index

            else
                search step key tag candidates (index + step)


matches : Maybe String -> Tag -> Maybe Candidate -> Bool
matches key tag old =
    case old of
        Just candidate ->
            not candidate.isMatched && sameKey key candidate.key && tag == candidate.tag

        Nothing ->
            False


sameKey : Maybe String -> Maybe String -> Bool
sameKey a b =
    case a of
        Just key ->
            case b of
                Just other ->
                    key == other

                Nothing ->
                    False

        Nothing ->
            b == Nothing


{-| Keeps a longest increasing run of old positions in place; the other matched children move. Takes
the placements in reverse.
-}
markMoves : List Placement -> List Placement
markMoves reversed =
    let
        ( tails, lengths ) =
            List.foldr extendRun ( Array.empty, [] ) reversed

        mark length placements rest marked =
            case ( placements, rest ) of
                ( placement :: morePlacements, own :: moreLengths ) ->
                    if own == 0 then
                        mark length morePlacements moreLengths (placement :: marked)

                    else if own == length then
                        mark (length - 1) morePlacements moreLengths (placement :: marked)

                    else
                        mark length morePlacements moreLengths ({ placement | needsInsertion = True } :: marked)

                _ ->
                    marked
    in
    mark (Array.length tails) reversed lengths []


{-| Adds a placement to the shortest run that it can end; keeps the length of that run, or 0.
-}
extendRun : Placement -> ( Array Int, List Int ) -> ( Array Int, List Int )
extendRun placement ( tails, lengths ) =
    if placement.isLisCandidate then
        let
            position =
                bisect placement.oldIndex tails 0 (Array.length tails)
        in
        ( if position == Array.length tails then
            Array.push placement.oldIndex tails

          else
            Array.set position placement.oldIndex tails
        , position + 1 :: lengths
        )

    else
        ( tails, 0 :: lengths )


bisect : Int -> Array Int -> Int -> Int -> Int
bisect index tails low high =
    if low < high then
        let
            middle =
                (low + high) // 2
        in
        if Maybe.withDefault index (Array.get middle tails) < index then
            bisect index tails (middle + 1) high

        else
            bisect index tails low middle

    else
        low


{-| Puts the DOM of a node before `oldDom` and returns the DOM node that follows it. Preact also skips
comments here; this DOM has none.
-}
insert : Int -> Maybe Int -> Int -> { isMounting : Bool } -> World c v msg env -> ( Maybe Int, World c v msg env )
insert id oldDom parentDom isMounting world =
    case Arena.get id world.nodes of
        Nothing ->
            ( oldDom, world )

        Just node ->
            if VNode.isDom node.vnode then
                insertDom node oldDom parentDom isMounting world

            else
                Array.foldl (insertChild id parentDom) ( oldDom, world ) (Maybe.withDefault Array.empty node.children)


insertChild : Int -> Int -> Maybe Int -> ( Maybe Int, World c v msg env ) -> ( Maybe Int, World c v msg env )
insertChild parent parentDom child ( oldDom, world ) =
    case child of
        Just id ->
            world
                |> updateNode id (\node -> { node | parent = Just parent })
                |> insert id oldDom parentDom { isMounting = False }

        Nothing ->
            ( oldDom, world )


insertDom :
    World.Node c v msg
    -> Maybe Int
    -> Int
    -> { isMounting : Bool }
    -> World c v msg env
    -> ( Maybe Int, World c v msg env )
insertDom node oldDom parentDom { isMounting } world =
    let
        isAttached dom =
            Dom.parentNode dom world /= Nothing

        attached dom =
            if isAttached dom then
                Just dom

            else
                Nothing

        next =
            case oldDom of
                Just dom ->
                    if isAttached dom then
                        oldDom

                    else
                        domSibling node world.nodes |> Maybe.andThen attached

                Nothing ->
                    Nothing
    in
    case node.dom of
        Nothing ->
            ( next, world )

        Just dom ->
            let
                after =
                    if node.dom == next then
                        world

                    else if not isMounting && world.canMove && isAttached dom then
                        Dom.moveBefore parentDom dom next world

                    else
                        Dom.insertBefore parentDom dom next world
            in
            ( Dom.nextSibling dom after, after )


{-| Attaches a ref to `dom`, or detaches it from the element of its old `owner`. Errors go to the
components above `node`.
-}
applyRef : Ref -> Maybe Int -> Int -> Maybe Int -> Job (World c v msg env) ()
applyRef ref dom node owner world =
    let
        setAttachment id attachment =
            updateDom id (\it -> { it | attachment = attachment })

        run callback =
            case dom of
                Just id ->
                    runScript callback.attach
                        |> Job.next (Job.modify (setAttachment id (Just { cleanup = callback.cleanup })))

                Nothing ->
                    case owner |> Maybe.andThen (\id -> Arena.get id world.doms |> Maybe.map (Tuple.pair id)) of
                        Just ( id, { attachment } ) ->
                            Job.modify (setAttachment id Nothing)
                                |> Job.next (runScript (detachScript callback attachment))

                        Nothing ->
                            Job.succeed ()
    in
    case ref of
        ObjectRef target ->
            ( Ok (), { world | refs = Dict.update target (\_ -> dom) world.refs } )

        CallbackRef callback ->
            world |> Job.attempt (above node) (run callback)

        ConstantRef _ callback ->
            world |> Job.attempt (above node) (run callback)


detachScript : VNode.RefCallback -> Maybe { cleanup : Maybe VNode.Script } -> VNode.Script
detachScript callback attachment =
    case attachment of
        Just { cleanup } ->
            Maybe.withDefault callback.detach cleanup

        Nothing ->
            []


{-| Gives an error to the components above a node.
-}
above : Int -> String -> Job (World c v msg env) ()
above node error world =
    catchError error (Arena.get node world.nodes |> Maybe.andThen .parent) world


unmountAll : List Int -> Maybe Int -> Job (World c v msg env) (Maybe Int)
unmountAll ids oldDom world =
    case ids of
        [] ->
            ( Ok oldDom, world )

        id :: rest ->
            let
                next =
                    case Arena.get id world.nodes of
                        Just node ->
                            if node.dom == oldDom then
                                domSibling node world.nodes

                            else
                                oldDom

                        Nothing ->
                            oldDom
            in
            case unmount id False id world of
                ( Ok (), after ) ->
                    unmountAll rest next after

                ( Err error, after ) ->
                    ( Err error, after )


{-| Errors go to the components above `parent`; the DOM stays where an ancestor has removed its own.
-}
unmount : Int -> Bool -> Int -> Job (World c v msg env) ()
unmount parent skipRemove id world =
    case Arena.get id world.nodes of
        Nothing ->
            ( Ok (), world )

        Just node ->
            world
                |> (Hooks.beforeUnmount id
                        |> Job.next (detachRef parent node)
                        |> Job.next (unmountComponent parent id)
                        |> Job.next
                            (Job.forEach (unmount parent (VNode.isDom node.vnode || skipRemove))
                                (childrenOf node)
                            )
                        |> Job.next (Job.modify (removeNode id node skipRemove))
                   )


childrenOf : World.Node c v msg -> List Int
childrenOf node =
    node.children |> Maybe.map (Array.toList >> List.filterMap identity) |> Maybe.withDefault []


detachRef : Int -> World.Node c v msg -> Job (World c v msg env) ()
detachRef parent node world =
    case node.vnode.ref of
        Nothing ->
            ( Ok (), world )

        Just ref ->
            let
                isElsewhere =
                    case ref of
                        ObjectRef target ->
                            Dict.member target world.refs && Dict.get target world.refs /= node.dom

                        _ ->
                            False
            in
            Job.when (not isElsewhere) (applyRef ref Nothing parent node.dom) world


unmountComponent : Int -> Int -> Job (World c v msg env) ()
unmountComponent parent node world =
    case componentOf node world of
        Nothing ->
            ( Ok (), world )

        Just ( id, instance ) ->
            let
                unsubscribe provider =
                    updateComponent provider (\it -> { it | subscribers = Set.remove id it.subscribers })

                willUnmount =
                    case definitionOf instance.component world of
                        Just (Class definition) ->
                            Maybe.withDefault [] definition.willUnmount

                        Nothing ->
                            []
            in
            List.foldl unsubscribe world instance.providers
                |> (Job.attempt (above parent) (runScript willUnmount)
                        |> Job.next (Job.modify (\after -> { after | components = Arena.remove id after.components }))
                   )


removeNode : Int -> World.Node c v msg -> Bool -> World c v msg env -> World c v msg env
removeNode id node skipRemove world =
    let
        removeDom dom =
            if not skipRemove && Dom.parentNode dom world /= Nothing then
                Dom.remove dom

            else
                identity

        forgetDom dom after =
            if VNode.isDom node.vnode then
                { after | doms = Arena.remove dom after.doms }

            else
                after

        withoutNode =
            { world | nodes = Arena.remove id world.nodes }
    in
    case node.dom of
        Just dom ->
            withoutNode |> removeDom dom |> forgetDom dom

        Nothing ->
            withoutNode
