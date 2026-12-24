module ImmutableList exposing (ImmutableList, empty, foldl, get, pop, push, set, shift, size, slice, unshift)

{-| List.js of Immutable.js 5.2.1 for `Int` values: a 32-way trie of fixed depth plus a tail node
with the last one to 32 values. `origin` and `capacity` are the raw indices of the first value and
of the end, so shifting and unshifting move the origin.

There are no owner ids, because Elm cannot change a node in place: every operation copies its path.

-}

import Array exposing (Array)
import Bitwise
import Slots


type alias ImmutableList =
    { origin : Int, capacity : Int, level : Int, root : VNode, tail : VNode }


{-| `VNode`: a branch holds nodes and a leaf holds values. The arrays may be shorter than 32.
-}
type VNode
    = Absent
    | Branch (Array VNode)
    | Leaf (Array Int)


{-| What an operation makes of a node.
-}
type Edited
    = Same
    | Edited VNode


{-| The value of a leaf slot outside the list's bounds, which nothing reads.
-}
hole : Int
hole =
    0


empty : ImmutableList
empty =
    { origin = 0, capacity = 0, level = 5, root = Absent, tail = Absent }


size : ImmutableList -> Int
size list =
    list.capacity - list.origin


tailOffset : Int -> Int
tailOffset length =
    if length < 32 then
        0

    else
        Bitwise.shiftLeftBy 5 (Bitwise.shiftRightZfBy 5 (length - 1))


get : Int -> Int -> ImmutableList -> Int
get index notSet list =
    let
        wrapped =
            wrapIndex index list

        rawIndex =
            wrapped + list.origin
    in
    if wrapped < 0 || wrapped - size list >= 0 then
        notSet

    else
        case nodeFor rawIndex list of
            Leaf values ->
                Slots.at (Bitwise.and 31 rawIndex) notSet values

            _ ->
                notSet


{-| A negative index counts from the end.
-}
wrapIndex : Int -> ImmutableList -> Int
wrapIndex index list =
    if index < 0 then
        size list + index

    else
        index


{-| `listNodeFor`: the leaf that holds the raw index.
-}
nodeFor : Int -> ImmutableList -> VNode
nodeFor rawIndex list =
    if rawIndex - tailOffset list.capacity >= 0 then
        list.tail

    else if rawIndex - Bitwise.shiftLeftBy (list.level + 5) 1 >= 0 then
        Absent

    else
        descend rawIndex list.level list.root


descend : Int -> Int -> VNode -> VNode
descend rawIndex level node =
    if level > 0 then
        case node of
            Branch children ->
                descend rawIndex (level - 5) (Slots.at (Slots.slotOf level rawIndex) Absent children)

            _ ->
                Absent

    else
        node


set : Int -> Int -> ImmutableList -> ImmutableList
set index value list =
    let
        wrapped =
            wrapIndex index list
    in
    if wrapped < 0 then
        set 0 value (setBounds wrapped Nothing list)

    else if wrapped - size list >= 0 then
        set wrapped value (setBounds 0 (Just (wrapped + 1)) list)

    else
        let
            rawIndex =
                wrapped + list.origin
        in
        if rawIndex - tailOffset list.capacity >= 0 then
            case updateVNode rawIndex value 0 list.tail of
                Same ->
                    list

                Edited tail ->
                    { origin = list.origin, capacity = list.capacity, level = list.level, root = list.root, tail = tail }

        else
            case updateVNode rawIndex value list.level list.root of
                Same ->
                    list

                Edited root ->
                    { origin = list.origin, capacity = list.capacity, level = list.level, root = root, tail = list.tail }


push : Int -> ImmutableList -> ImmutableList
push value list =
    let
        oldSize =
            size list
    in
    set oldSize value (setBounds 0 (Just (oldSize + 1)) list)


pop : ImmutableList -> ImmutableList
pop list =
    setBounds 0 (Just -1) list


unshift : Int -> ImmutableList -> ImmutableList
unshift value list =
    set 0 value (setBounds -1 Nothing list)


shift : ImmutableList -> ImmutableList
shift list =
    setBounds 1 Nothing list


slice : Int -> Int -> ImmutableList -> ImmutableList
slice begin end list =
    let
        length =
            size list
    in
    if (begin == 0 || begin + length <= 0) && end - length >= 0 then
        list

    else
        setBounds (resolveIndex begin length) (Just (resolveIndex end length)) list


resolveIndex : Int -> Int -> Int
resolveIndex index length =
    if index < 0 then
        larger 0 (length + index)

    else
        smaller length index


larger : Int -> Int -> Int
larger a b =
    if a - b < 0 then
        b

    else
        a


smaller : Int -> Int -> Int
smaller a b =
    if a - b < 0 then
        a

    else
        b



-- NODES


isEmpty : VNode -> Bool
isEmpty node =
    case node of
        Absent ->
            True

        Branch children ->
            Array.isEmpty children

        Leaf values ->
            Array.isEmpty values


childrenOf : VNode -> Array VNode
childrenOf node =
    case node of
        Branch children ->
            children

        _ ->
            Array.empty


updateVNode : Int -> Int -> Int -> VNode -> Edited
updateVNode index value level node =
    let
        idx =
            Slots.slotOf level index
    in
    if level > 0 then
        let
            children =
                childrenOf node
        in
        case updateVNode index value (level - 5) (Slots.at idx Absent children) of
            Same ->
                Same

            Edited child ->
                Edited (Branch (Slots.setAt idx Absent child children))

    else
        case node of
            Leaf values ->
                case Array.get idx values of
                    Just current ->
                        if current - value == 0 then
                            Same

                        else
                            Edited (Leaf (Array.set idx value values))

                    Nothing ->
                        Edited (Leaf (Slots.setAt idx hole value values))

            _ ->
                Edited (Leaf (Slots.setAt idx hole value Array.empty))


{-| Puts the old tail at its place in the trie.
-}
mergeTail : Int -> VNode -> Int -> VNode -> VNode
mergeTail offset tail level node =
    let
        idx =
            Slots.slotOf level offset

        children =
            childrenOf node

        child =
            if level - 5 > 0 then
                mergeTail offset tail (level - 5) (Slots.at idx Absent children)

            else
                tail
    in
    Branch (Slots.setAt idx Absent child children)


removeBefore : Int -> Int -> VNode -> Edited
removeBefore index level node =
    let
        originIndex =
            Slots.slotOf level index
    in
    if Bitwise.and (Bitwise.shiftLeftBy (level + 5) 1 - 1) index == 0 then
        Same

    else
        case node of
            Absent ->
                Same

            Branch children ->
                if Array.isEmpty children then
                    Same

                else if originIndex - Array.length children >= 0 then
                    Edited (Branch Array.empty)

                else
                    case removeBefore index (level - 5) (Slots.at originIndex Absent children) of
                        Same ->
                            if originIndex == 0 then
                                Same

                            else
                                Edited (Branch (blankBefore originIndex Absent children))

                        Edited child ->
                            Edited (Branch (blankBefore originIndex Absent (Array.set originIndex child children)))

            Leaf values ->
                if Array.isEmpty values then
                    Same

                else if originIndex - Array.length values >= 0 then
                    Edited (Leaf Array.empty)

                else
                    Edited (Leaf (blankBefore originIndex hole values))


blankBefore : Int -> a -> Array a -> Array a
blankBefore count filler slots =
    if count == 0 then
        slots

    else
        Array.append (Array.repeat count filler) (Array.slice count (Array.length slots) slots)


removeAfter : Int -> Int -> VNode -> Edited
removeAfter index level node =
    let
        sizeIndex =
            Slots.slotOf level (index - 1)
    in
    if index - Bitwise.shiftLeftBy (level + 5) 1 == 0 then
        Same

    else
        case node of
            Absent ->
                Same

            Branch children ->
                if sizeIndex - Array.length children >= 0 then
                    Same

                else
                    case removeAfter index (level - 5) (Slots.at sizeIndex Absent children) of
                        Same ->
                            if sizeIndex - Array.length children == -1 then
                                Same

                            else
                                Edited (Branch (Array.slice 0 (sizeIndex + 1) children))

                        Edited child ->
                            Edited (Branch (Array.push child (Array.slice 0 sizeIndex children)))

            Leaf values ->
                if sizeIndex - Array.length values >= 0 then
                    Same

                else
                    Edited (Leaf (Array.slice 0 (sizeIndex + 1) values))


orSelf : VNode -> Edited -> VNode
orSelf node edited =
    case edited of
        Same ->
            node

        Edited newNode ->
            newNode



-- BOUNDS


{-| `setListBounds`: moves the start by `begin` and sets the end, relative to the old end when it is
negative and unchanged when there is none. The original throws for more than 2^30 values.
-}
setBounds : Int -> Maybe Int -> ImmutableList -> ImmutableList
setBounds begin maybeEnd list =
    let
        newOrigin =
            list.origin + begin

        newCapacity =
            case maybeEnd of
                Nothing ->
                    list.capacity

                Just end ->
                    if end < 0 then
                        list.capacity + end

                    else
                        list.origin + end
    in
    if begin == 0 && newCapacity - list.capacity == 0 then
        list

    else if newOrigin - newCapacity >= 0 then
        -- If it's going to end after it starts, it's empty.
        empty

    else if newOrigin < 0 then
        raiseOrigin newOrigin newCapacity 0 list.level list.root list

    else
        moveBounds newOrigin newCapacity 0 list.level list.root list


{-| A new origin below zero needs a higher root, which shifts every raw index.
-}
raiseOrigin : Int -> Int -> Int -> Int -> VNode -> ImmutableList -> ImmutableList
raiseOrigin newOrigin newCapacity offsetShift level root list =
    if newOrigin + offsetShift < 0 then
        raiseOrigin newOrigin
            newCapacity
            (offsetShift + Bitwise.shiftLeftBy (level + 5) 1)
            (level + 5)
            (Branch
                (if isEmpty root then
                    Array.empty

                 else
                    Array.fromList [ Absent, root ]
                )
            )
            list

    else
        moveBounds (newOrigin + offsetShift) (newCapacity + offsetShift) offsetShift level root list


{-| The rest of `setListBounds`, for bounds that are shifted by offsetShift already.
-}
moveBounds : Int -> Int -> Int -> Int -> VNode -> ImmutableList -> ImmutableList
moveBounds newOrigin newCapacity offsetShift level root list =
    let
        oldOrigin =
            list.origin + offsetShift

        oldCapacity =
            list.capacity + offsetShift

        oldTailOffset =
            tailOffset oldCapacity

        newTailOffset =
            tailOffset newCapacity

        newLevel =
            levelFor newTailOffset level

        raisedRoot =
            raiseRoot (newLevel - level) root

        oldTail =
            list.tail

        locatedTail =
            if newTailOffset - oldTailOffset < 0 then
                nodeFor (newCapacity - 1) list

            else if newTailOffset - oldTailOffset > 0 then
                Leaf Array.empty

            else
                oldTail

        newRoot =
            if newTailOffset - oldTailOffset > 0 && newOrigin - oldCapacity < 0 && not (isEmpty oldTail) then
                mergeTail oldTailOffset oldTail newLevel raisedRoot

            else
                raisedRoot

        -- If the size has been reduced, the tail may need a trim.
        newTail =
            if newCapacity - oldCapacity < 0 then
                orSelf locatedTail (removeAfter newCapacity 0 locatedTail)

            else
                locatedTail
    in
    if newOrigin - newTailOffset >= 0 then
        -- The new origin is within the tail: no root is needed.
        { origin = newOrigin - newTailOffset
        , capacity = newCapacity - newTailOffset
        , level = 5
        , root = Absent
        , tail = orSelf newTail (removeBefore (newOrigin - newTailOffset) 0 newTail)
        }

    else if newOrigin - oldOrigin > 0 || newTailOffset - oldTailOffset < 0 then
        trimRoot newOrigin newCapacity (newOrigin - oldOrigin > 0) (newTailOffset - oldTailOffset < 0) newTailOffset 0 newLevel newRoot newTail

    else
        { origin = newOrigin, capacity = newCapacity, level = newLevel, root = newRoot, tail = newTail }


{-| A new size might need a higher root. From 2^31 on, a level holds every size.
-}
levelFor : Int -> Int -> Int
levelFor newTailOffset level =
    if level + 5 < 31 && newTailOffset - Bitwise.shiftLeftBy (level + 5) 1 >= 0 then
        levelFor newTailOffset (level + 5)

    else
        level


raiseRoot : Int -> VNode -> VNode
raiseRoot levels root =
    if levels == 0 then
        root

    else
        raiseRoot (levels - 5)
            (Branch
                (if isEmpty root then
                    Array.empty

                 else
                    Array.fromList [ root ]
                )
            )


{-| The root has lost values: finds the top node of what is left and trims its new sides.
-}
trimRoot : Int -> Int -> Bool -> Bool -> Int -> Int -> Int -> VNode -> VNode -> ImmutableList
trimRoot newOrigin newCapacity trimsBefore trimsAfter newTailOffset offsetShift level root tail =
    let
        beginIndex =
            Slots.slotOf level newOrigin
    in
    case root of
        Branch children ->
            if beginIndex - Bitwise.shiftRightZfBy level newTailOffset == 0 then
                trimRoot newOrigin
                    newCapacity
                    trimsBefore
                    trimsAfter
                    newTailOffset
                    (offsetShift + Bitwise.shiftLeftBy level beginIndex)
                    (level - 5)
                    (Slots.at beginIndex Absent children)
                    tail

            else
                let
                    trimmedBefore =
                        if trimsBefore then
                            orSelf root (removeBefore (newOrigin - offsetShift) level root)

                        else
                            root

                    trimmed =
                        if trimsAfter then
                            orSelf trimmedBefore (removeAfter (newTailOffset - offsetShift) level trimmedBefore)

                        else
                            trimmedBefore
                in
                { origin = newOrigin - offsetShift
                , capacity = newCapacity - offsetShift
                , level = level
                , root = trimmed
                , tail = tail
                }

        _ ->
            { origin = newOrigin - offsetShift
            , capacity = newCapacity - offsetShift
            , level = level
            , root = root
            , tail = tail
            }



-- ITERATION


{-| `iterateList` as a fold.
-}
foldl : (Int -> result -> result) -> result -> ImmutableList -> result
foldl step result list =
    foldNode step list list.level 0 list.root result


foldNode : (Int -> result -> result) -> ImmutableList -> Int -> Int -> VNode -> result -> result
foldNode step list level offset node result =
    let
        from =
            if offset - list.origin > 0 then
                0

            else
                Bitwise.shiftRightBy level (list.origin - offset)
    in
    if level == 0 then
        case
            if offset - tailOffset list.capacity == 0 then
                list.tail

            else
                node
        of
            Leaf values ->
                foldValues step values from (smaller (list.capacity - offset) 32) result

            _ ->
                result

    else
        foldChildren step
            list
            level
            offset
            (childrenOf node)
            from
            (smaller (Bitwise.shiftRightBy level (list.capacity - offset) + 1) 32)
            result


foldChildren : (Int -> result -> result) -> ImmutableList -> Int -> Int -> Array VNode -> Int -> Int -> result -> result
foldChildren step list level offset children from to result =
    if from - to == 0 then
        result

    else
        foldChildren step list level offset children (from + 1) to <|
            foldNode step
                list
                (level - 5)
                (offset + Bitwise.shiftLeftBy level from)
                (Slots.at from Absent children)
                result


foldValues : (Int -> result -> result) -> Array Int -> Int -> Int -> result -> result
foldValues step values from to result =
    if from - to == 0 then
        result

    else
        foldValues step values (from + 1) to (step (Slots.at from hole values) result)
