module Collision exposing
    ( Axis(..)
    , allCollisions
    , bottom
    , collides
    , compareAlong
    , correctBounds
    , cross
    , crossSize
    , end
    , find
    , normalize
    , pos
    , rowsLater
    , setPos
    , size
    , slotOf
    , withLayoutItem
    )

{-| core/collision, core/geometry and core/layout.
-}

import Array exposing (Array)
import Model exposing (..)
import Numbers exposing (infinity, insertAt, isFinite, isInteger, order, partitionPoint, removeAt)


collides : Item -> Item -> Bool
collides a b =
    (a.i /= b.i)
        && not (a.x + a.w <= b.x)
        && not (a.x >= b.x + b.w)
        && not (a.y + a.h <= b.y)
        && not (a.y >= b.y + b.h)


allCollisions : Layout -> Item -> Layout
allCollisions layout item =
    Array.filter (\other -> collides other item) layout


{-| The direction in which a layout is compacted. "Cross" is the one across it.
-}
type Axis
    = Down
    | Across


pos : Axis -> Item -> Float
pos axis item =
    case axis of
        Down ->
            item.y

        Across ->
            item.x


setPos : Axis -> Float -> Item -> Item
setPos axis value item =
    case axis of
        Down ->
            { item | y = value }

        Across ->
            { item | x = value }


size : Axis -> Item -> Float
size axis item =
    case axis of
        Down ->
            item.h

        Across ->
            item.w


end : Axis -> Item -> Float
end axis item =
    case axis of
        Down ->
            item.y + item.h

        Across ->
            item.x + item.w


cross : Axis -> Item -> Float
cross axis item =
    case axis of
        Down ->
            item.x

        Across ->
            item.y


crossSize : Axis -> Item -> Float
crossSize axis item =
    case axis of
        Down ->
            item.w

        Across ->
            item.h


compareAlong : Axis -> Item -> Item -> Order
compareAlong axis a b =
    if pos axis a /= pos axis b then
        order (pos axis a) (pos axis b)

    else
        order (cross axis a) (cross axis b)


bottom : Array Item -> Float
bottom =
    Array.foldl (\item lowest -> max lowest (item.y + item.h)) 0


slotOf : String -> Layout -> Maybe Int
slotOf i layout =
    slotFrom 0 i layout


slotFrom : Int -> String -> Layout -> Maybe Int
slotFrom slot i layout =
    case Array.get slot layout of
        Just item ->
            if item.i == i then
                Just slot

            else
                slotFrom (slot + 1) i layout

        Nothing ->
            Nothing


find : String -> Layout -> Maybe Item
find i layout =
    slotOf i layout |> Maybe.andThen (\slot -> Array.get slot layout)


{-| The layout with a changed copy of an item, and that copy.
-}
withLayoutItem : String -> (Item -> Item) -> Layout -> Maybe ( Layout, Item )
withLayoutItem i change layout =
    let
        replace item =
            ( Array.map
                (\other ->
                    if other.i == item.i then
                        item

                    else
                        other
                )
                layout
            , item
            )
    in
    find i layout |> Maybe.map (copy >> change >> replace)


{-| Replaces geometry that is not a number, and `y: Infinity` by the rows below the layout.
-}
normalize : Layout -> Layout
normalize layout =
    let
        { output, lowest, isEndless } =
            replaceInvalid layout

        append ( slot, item ) ( rows, current ) =
            if item.y == infinity then
                ( rows + item.h, Array.set slot { item | origin = Nothing, y = rows } current )

            else
                ( rows, current )
    in
    if isEndless then
        Array.toIndexedList output |> List.foldl append ( lowest, output ) |> Tuple.second

    else
        output


{-| `lowest` is the end of the last row, and `isEndless` whether an item is at `y: Infinity`.
-}
type alias Replaced =
    { output : Layout, lowest : Float, isEndless : Bool }


replaceInvalid : Layout -> Replaced
replaceInvalid layout =
    Array.toIndexedList layout |> List.foldl replaceItem { output = layout, lowest = 0, isEndless = False }


replaceItem : ( Int, Item ) -> Replaced -> Replaced
replaceItem ( slot, item ) { output, lowest, isEndless } =
    let
        x =
            finiteOr 0 item.x

        y =
            if item.y == infinity then
                item.y

            else
                finiteOr 0 item.y

        w =
            finiteOr 1 item.w

        h =
            finiteOr 1 item.h
    in
    { output =
        if x == item.x && y == item.y && w == item.w && h == item.h then
            output

        else
            Array.set slot { item | origin = Nothing, x = x, y = y, w = w, h = h } output
    , lowest =
        if y == infinity then
            lowest

        else
            max lowest (y + h)
    , isEndless = isEndless || y == infinity
    }


finiteOr : Float -> Float -> Float
finiteOr fallback value =
    if isFinite value then
        value

    else
        fallback


{-| `y + steps`, rounded as if the rows had been added one at a time.
-}
rowsLater : Float -> Float -> Float
rowsLater steps y =
    if isInteger y || not (isFinite steps) then
        y + steps

    else if y < 0 then
        let
            first =
                min steps (toFloat (ceiling -y))
        in
        advance (steps - first) (y + first)

    else
        advance steps y


advance : Float -> Float -> Float
advance steps y =
    if steps <= 0 then
        y

    else if isInteger y then
        y + steps

    else
        let
            within =
                max 0 (min steps (toFloat (ceiling (powerAbove y 1 - y)) - 1))
        in
        if steps - within > 0 then
            advance (steps - within - 1) (y + within + 1)

        else
            y + within


{-| The next power of two. `logBase 2` is a quotient, and not exact.
-}
powerAbove : Float -> Float -> Float
powerAbove y power =
    if y < power then
        power

    else
        powerAbove y (power * 2)


{-| Moves items into the columns, and static ones down until they are free of each other.
-}
correctBounds : Float -> Layout -> Layout
correctBounds cols layout =
    let
        normalized =
            (replaceInvalid layout).output

        start =
            { others = Array.filter .isStatic normalized, statics = 0, output = Array.empty }
    in
    Array.foldl (correctItem cols) start normalized |> .output


{-| `others` starts with the static items, of which `statics` have been corrected.
-}
type alias Correction =
    { others : Array Item, statics : Int, output : Layout }


correctItem : Float -> Item -> Correction -> Correction
correctItem cols item { others, statics, output } =
    let
        fitted =
            if item.x + item.w > cols then
                { item | x = cols - item.w }

            else
                item

        inside =
            if fitted.x < 0 then
                { fitted | x = 0, w = cols }

            else
                fitted

        placed =
            if inside.y == infinity then
                { inside | y = bottom (Array.filter (.y >> isFinite) others) }

            else
                inside
    in
    if item.isStatic then
        let
            corrected =
                correctStatic placed (Array.set statics placed others)
        in
        { others = Array.set statics corrected others, statics = statics + 1, output = Array.push corrected output }

    else
        { others = Array.push placed others, statics = statics, output = Array.push placed output }


correctStatic : Item -> Array Item -> Item
correctStatic item others =
    Array.toIndexedList others
        |> List.filter
            (\( _, other ) -> other.i /= item.i && not (other.x + other.w <= item.x || other.x >= item.x + item.w))
        |> List.sortWith (\( _, a ) ( _, b ) -> order a.y b.y)
        |> moveDown item Array.empty


{-| `active` holds the blockers that the item has reached, in the order of the layout.
-}
moveDown : Item -> Array ( Int, Item ) -> List ( Int, Item ) -> Item
moveDown item active blockers =
    case blockers of
        next :: later ->
            if item.y + item.h <= (Tuple.second next).y then
                moveBehind item active blockers

            else
                moveDown item (insertByOrder next active) later

        [] ->
            moveBehind item active blockers


moveBehind : Item -> Array ( Int, Item ) -> List ( Int, Item ) -> Item
moveBehind item active blockers =
    case Array.get 0 active of
        Just ( _, first ) ->
            if item.y >= first.y + first.h then
                moveBehind item (removeAt 0 active) blockers

            else
                moveDown { item | y = rowsLater (max 1 (toFloat (ceiling (first.y + first.h - item.y)))) item.y } active blockers

        Nothing ->
            item


insertByOrder : ( Int, Item ) -> Array ( Int, Item ) -> Array ( Int, Item )
insertByOrder blocker active =
    let
        isBefore mid =
            case Array.get mid active of
                Just other ->
                    Tuple.first other < Tuple.first blocker

                Nothing ->
                    False
    in
    insertAt (partitionPoint (Array.length active) isBefore) blocker active
