module Slots exposing (at, insertAt, removeAt, setAt, slotOf)

{-| The slots of one trie node: `arrCopy`, `spliceIn`, `spliceOut` and `setAt` of Immutable.js on
Elm's `Array`, which for up to 32 elements is one flat JS array behind a small header.
-}

import Array exposing (Array)
import Bitwise


{-| The slot of a hash or a raw list index in a node at the level.
-}
slotOf : Int -> Int -> Int
slotOf level index =
    Bitwise.and 31 (Bitwise.shiftRightZfBy level index)


{-| The element, or the filler for a slot that the node does not have.
-}
at : Int -> a -> Array a -> a
at idx filler slots =
    case Array.get idx slots of
        Just element ->
            element

        Nothing ->
            filler


{-| Writes a slot, growing the node with fillers up to it.
-}
setAt : Int -> a -> a -> Array a -> Array a
setAt idx filler element slots =
    let
        missing =
            idx - Array.length slots
    in
    if missing < 0 then
        Array.set idx element slots

    else if missing == 0 then
        Array.push element slots

    else
        Array.push element (Array.append slots (Array.repeat missing filler))


insertAt : Int -> a -> Array a -> Array a
insertAt idx element slots =
    Array.append
        (Array.push element (Array.slice 0 idx slots))
        (Array.slice idx (Array.length slots) slots)


removeAt : Int -> Array a -> Array a
removeAt idx slots =
    Array.append
        (Array.slice 0 idx slots)
        (Array.slice (idx + 1) (Array.length slots) slots)
