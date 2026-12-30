module Drag exposing (Base, Compaction(..), Rules, Step, covers, moveWithoutMutation, own, resolve, startBase)

{-| core/interaction: moving an item and pushing the ones it hits.
-}

import Array
import Collision exposing (Axis(..), slotOf)
import CollisionIndex exposing (CollisionIndex)
import Compaction
import Model exposing (..)
import Numbers exposing (insertAt, removeAt)
import Set exposing (Set)


{-| How a user's moves treat other items.
-}
type alias Rules =
    { kind : CompactType, preventCollision : Bool, allowOverlap : Bool }


type alias Resolver =
    { kind : CompactType, slots : Layout, index : Maybe CollisionIndex }


type Outcome
    = Done
    | Overlapped


type alias Move =
    { x : Maybe Float, y : Maybe Float, isUserAction : Bool, preventCollision : Bool, allowOverlap : Bool }


write : Int -> Item -> Resolver -> Resolver
write slot item resolver =
    { resolver | slots = Array.set slot (copy item) resolver.slots }


built : Resolver -> ( CollisionIndex, Resolver )
built resolver =
    case resolver.index of
        Just index ->
            ( index, resolver )

        Nothing ->
            let
                index =
                    CollisionIndex.build resolver.kind resolver.slots
            in
            ( index, { resolver | index = Just index } )


updateIndex : Int -> Resolver -> Resolver
updateIndex slot resolver =
    { resolver | index = Maybe.map (CollisionIndex.update slot resolver.slots) resolver.index }


move : Move -> Int -> Resolver -> ( Outcome, Resolver )
move options slot resolver =
    case Array.get slot resolver.slots of
        Just item ->
            if isFixed item || (options.y == Just item.y && options.x == Just item.x) then
                ( Done, resolver )

            else
                moveItem options slot item resolver

        Nothing ->
            ( Done, resolver )


moveItem : Move -> Int -> Item -> Resolver -> ( Outcome, Resolver )
moveItem { x, y, isUserAction, preventCollision, allowOverlap } slot old resolver =
    let
        item =
            { old | x = Maybe.withDefault old.x x, y = Maybe.withDefault old.y y, moved = True }

        ( index, moved ) =
            write slot item resolver |> updateIndex slot |> built

        inOrder =
            CollisionIndex.collisions item moved.slots index

        movesBack =
            case resolver.kind of
                Vertical ->
                    Maybe.map (\to -> old.y >= to) y == Just True

                Horizontal ->
                    Maybe.map (\to -> old.x >= to) x == Just True

                Free ->
                    False

        hits =
            if movesBack then
                List.reverse inOrder

            else
                inOrder
    in
    if not (List.isEmpty hits) && allowOverlap then
        ( Overlapped, moved )

    else if not (List.isEmpty hits) && preventCollision then
        ( Done, write slot { item | x = old.x, y = old.y, moved = False } moved |> updateIndex slot )

    else
        ( Done, List.foldl (pushHit isUserAction slot) moved hits )


pushHit : Bool -> Int -> Int -> Resolver -> Resolver
pushHit isUserAction slot hit resolver =
    case Array.get hit resolver.slots of
        Just collision ->
            if collision.moved then
                resolver

            else if collision.isStatic then
                pushAway isUserAction hit slot resolver

            else
                pushAway isUserAction slot hit resolver

        Nothing ->
            resolver


{-| Moves the item of `slot` away from the one that it collides with.
-}
pushAway : Bool -> Int -> Int -> Resolver -> Resolver
pushAway isUserAction withSlot slot resolver =
    case ( Array.get withSlot resolver.slots, Array.get slot resolver.slots ) of
        ( Just collidesWith, Just item ) ->
            let
                push target x y =
                    move
                        { x = onlyIf (resolver.kind == Horizontal) x
                        , y = onlyIf (resolver.kind == Vertical) y
                        , isUserAction = False
                        , preventCollision = collidesWith.isStatic
                        , allowOverlap = False
                        }
                        target
                        >> Tuple.second

                pushOne =
                    if resolver.kind == Free then
                        identity

                    else
                        push slot (item.x + 1) (item.y + 1)
            in
            if isUserAction then
                pushToOtherSide { push = push, pushOne = pushOne } ( withSlot, collidesWith ) ( slot, item ) resolver

            else
                pushOne resolver

        _ ->
            resolver


onlyIf : Bool -> a -> Maybe a
onlyIf condition value =
    if condition then
        Just value

    else
        Nothing


{-| Puts the item before the one that it collides with, if there is room.
-}
pushToOtherSide :
    { push : Int -> Float -> Float -> Resolver -> Resolver, pushOne : Resolver -> Resolver }
    -> ( Int, Item )
    -> ( Int, Item )
    -> Resolver
    -> Resolver
pushToOtherSide { push, pushOne } ( withSlot, collidesWith ) ( slot, item ) resolver =
    let
        probe =
            newItem "-1"
                (if resolver.kind == Horizontal then
                    max (collidesWith.x - item.w) 0

                 else
                    item.x
                )
                (if resolver.kind == Vertical then
                    max (collidesWith.y - item.h) 0

                 else
                    item.y
                )
                item.w
                item.h

        ( index, next ) =
            built resolver
    in
    case CollisionIndex.first probe next.slots index of
        Nothing ->
            push slot probe.x probe.y next

        Just first ->
            if resolver.kind == Free && first.y + first.h > collidesWith.y then
                next
                    |> write withSlot { collidesWith | y = item.y }
                    |> write slot { item | y = item.y + collidesWith.h }

            else if resolver.kind == Horizontal && collidesWith.x + collidesWith.w > first.x then
                push withSlot item.x item.y next

            else
                pushOne next


{-| Moves an item as the user does. Items that end up where they were keep their identity.
-}
moveWithoutMutation : Rules -> Float -> Float -> Item -> Layout -> Layout
moveWithoutMutation rules x y moving layout =
    let
        slot =
            slotOf moving.i layout |> Maybe.withDefault -1

        options =
            { x = Just x
            , y = Just y
            , isUserAction = True
            , preventCollision = rules.preventCollision
            , allowOverlap = rules.allowOverlap
            }

        ( outcome, resolver ) =
            move options slot { kind = rules.kind, slots = layout, index = Nothing }

        output =
            if outcome == Overlapped then
                Array.map copy resolver.slots

            else
                resolver.slots
    in
    Array.indexedMap
        (\n item ->
            case ( item.origin, Array.get n layout ) of
                ( Nothing, Just original ) ->
                    if isShallowEqual item original then
                        original

                    else
                        item

                _ ->
                    item
        )
        output


isShallowEqual : Item -> Item -> Bool
isShallowEqual a b =
    (a.i == b.i)
        && isSameNumber a.x b.x
        && isSameNumber a.y b.y
        && isSameNumber a.w b.w
        && isSameNumber a.h b.h
        && (a.limits == b.limits)
        && (a.moved == b.moved)
        && (a.isStatic == b.isStatic)
        && (a.isDraggable == b.isDraggable)
        && (a.isResizable == b.isResizable)
        && (a.handles == b.handles)
        && (a.constraints == b.constraints)
        && (a.isBounded == b.isBounded)


{-| Unlike `==`, tells 0 from -0, and finds NaN equal to itself.
-}
isSameNumber : Float -> Float -> Bool
isSameNumber a b =
    (a == b && 1 / a == 1 / b) || (isNaN a && isNaN b)


{-| A horizontal drag resolves every step against the layout it started from, without the item.
`owned` has the numbers of the layouts that came out of it.
-}
type alias Base =
    { start : Int
    , item : Item
    , slot : Int
    , cols : Float
    , compactor : Compactor
    , rest : Layout
    , owned : Set Int
    }


startBase : Compactor -> Float -> Int -> Layout -> Item -> Maybe Base
startBase compactor cols number layout item =
    if compactor.kind /= Horizontal || compactor.allowOverlap || compactor.preventCollision || isFixed item then
        Nothing

    else
        slotOf item.i layout
            |> Maybe.map
                (\slot ->
                    { start = number
                    , item = copy item
                    , slot = slot
                    , cols = cols
                    , compactor = compactor
                    , rest = (Compaction.compact compactor cols (Array.map copy (removeAt slot layout))).layout
                    , owned = Set.singleton number
                    }
                )


covers : Int -> Item -> Compactor -> Float -> Base -> Bool
covers number item compactor cols base =
    (base.item.i == item.i) && (base.cols == cols) && Set.member number base.owned && (base.compactor == compactor)


own : Int -> Base -> Base
own number base =
    { base | owned = Set.insert number base.owned }


type Compaction
    = Fresh Layout
    | Stored Int


{-| `newLayout` is what the application sees: the items as moved, before the compaction, except for
those that the compaction pushed.
-}
type alias Step =
    { newLayout : Layout, compacted : Compaction }


resolve : Float -> Float -> Compactor -> Float -> Layout -> Base -> Step
resolve x y compactor cols startLayout base =
    let
        item =
            base.item
    in
    if x == item.x && y == item.y then
        { newLayout = startLayout, compacted = Stored base.start }

    else
        let
            placed =
                { item | x = max cols x + 100, y = y }

            newLayout =
                insertAt base.slot placed base.rest
                    |> moveWithoutMutation { kind = compactor.kind, preventCollision = False, allowOverlap = False } x y placed
        in
        { newLayout = newLayout
        , compacted = Fresh (Compaction.compact compactor cols (Array.map copy newLayout)).layout
        }
