module Buffer.CircularList exposing
    ( Change(..)
    , CircularList
    , get
    , insert
    , isFull
    , make
    , maxLength
    , pop
    , push
    , recycle
    , remove
    , set
    , setLength
    , setMaxLength
    , setUnchecked
    , shiftDown
    , shiftUp
    , toList
    , trimStart
    , update
    )

{-| A list with a maximum length that drops items at the start when it overflows.

Functions that move items to other indexes also return the changes that whoever keeps such indexes
has to follow; the original has event listeners for that.

-}

import Array exposing (Array)


type alias CircularList a =
    { slots : Array (Maybe a)
    , start : Int
    , length : Int
    }


type Change
    = Trim Int
    | Insert Int Int
    | Delete Int Int


make : Int -> CircularList a
make size =
    { slots = Array.repeat size Nothing, start = 0, length = 0 }


maxLength : CircularList a -> Int
maxLength list =
    Array.length list.slots


isFull : CircularList a -> Bool
isFull list =
    list.length == maxLength list


slot : Int -> CircularList a -> Int
slot index list =
    remainderBy (maxLength list) (list.start + index)


{-| Past the end, a slot may still hold an item that was popped or moved away.
-}
get : Int -> CircularList a -> Maybe a
get index list =
    case Array.get (slot index list) list.slots of
        Just item ->
            item

        Nothing ->
            Nothing


set : Int -> a -> CircularList a -> CircularList a
set index item list =
    { list | slots = Array.set (slot index list) (Just item) list.slots }


update : Int -> (a -> a) -> CircularList a -> CircularList a
update index change list =
    case get index list of
        Just item ->
            set index (change item) list

        Nothing ->
            list


{-| Sets a slot by an index that may lie before the first item. As in the original, which has no
bounds check, such an item lands on the end of the ring once the ring has turned; before that,
`Array.set` drops it.
-}
setUnchecked : Int -> a -> CircularList a -> CircularList a
setUnchecked =
    set


{-| New items are missing and must be set.
-}
setLength : Int -> CircularList a -> CircularList a
setLength length list =
    { list | length = length }


setMaxLength : Int -> CircularList a -> CircularList a
setMaxLength size list =
    let
        item index =
            if index < list.length then
                get index list

            else
                Nothing
    in
    if size == maxLength list then
        list

    else
        { list | slots = Array.initialize size item, start = 0 }


advance : CircularList a -> CircularList a
advance list =
    { list | start = remainderBy (maxLength list) (list.start + 1) }


push : a -> CircularList a -> ( CircularList a, List Change )
push item list =
    let
        added =
            set list.length item list
    in
    if isFull list then
        ( advance added, [ Trim 1 ] )

    else
        ( { added | length = list.length + 1 }, [] )


{-| Drops the first item of a full list and puts another one at the end.
-}
recycle : a -> CircularList a -> ( CircularList a, List Change )
recycle item list =
    ( set (list.length - 1) item (advance list), [ Trim 1 ] )


pop : CircularList a -> CircularList a
pop list =
    { list | length = list.length - 1 }


remove : Int -> CircularList a -> ( CircularList a, List Change )
remove index list =
    ( shiftDown (index + 1) (list.length - 1 - index) list |> pop, [ Delete index 1 ] )


insert : Int -> a -> CircularList a -> ( CircularList a, List Change )
insert index item list =
    let
        inserted =
            shiftUp index (list.length - index) list |> set index item
    in
    if isFull list then
        ( { inserted | start = list.start + 1 }, [ Insert index 1, Trim 1 ] )

    else
        ( { inserted | length = list.length + 1 }, [ Insert index 1 ] )


trimStart : Int -> CircularList a -> ( CircularList a, List Change )
trimStart count list =
    let
        trimmed =
            min count list.length
    in
    ( { list | start = list.start + trimmed, length = list.length - trimmed }, [ Trim trimmed ] )


move : Int -> Int -> CircularList a -> CircularList a
move from to list =
    { list | slots = Array.set (slot to list) (get from list) list.slots }


{-| Moves `count` items by one index, over the item before them.
-}
shiftDown : Int -> Int -> CircularList a -> CircularList a
shiftDown first count list =
    if count <= 0 then
        list

    else
        shiftDown (first + 1) (count - 1) (move first (first - 1) list)


{-| Moves `count` items by one index, over the item after them.
-}
shiftUp : Int -> Int -> CircularList a -> CircularList a
shiftUp first count list =
    if count <= 0 then
        list

    else
        shiftUp first (count - 1) (move (first + count - 1) (first + count) list)


toList : CircularList a -> List a
toList list =
    List.filterMap (\index -> get index list) (List.range 0 (list.length - 1))
