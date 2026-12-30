module Numbers exposing (clamped, infinity, insertAt, isFinite, isInteger, order, partitionPoint, removeAt)

{-| Floats and arrays as the layout core uses them.
-}

import Array exposing (Array)


infinity : Float
infinity =
    1 / 0


isFinite : Float -> Bool
isFinite value =
    not (isNaN value || isInfinite value)


isInteger : Float -> Bool
isInteger value =
    isFinite value && toFloat (floor value) == value


{-| Not `Basics.clamp`: the lower bound wins when the bounds cross.
-}
clamped : Float -> Float -> Float -> Float
clamped value lower upper =
    max (min value upper) lower


{-| Numbers that cannot be compared count as equal.
-}
order : Float -> Float -> Order
order a b =
    if a < b then
        LT

    else if a > b then
        GT

    else
        EQ


{-| The first index below `end` for which `isBefore` is false.
-}
partitionPoint : Int -> (Int -> Bool) -> Int
partitionPoint end isBefore =
    partitionBetween 0 end isBefore


partitionBetween : Int -> Int -> (Int -> Bool) -> Int
partitionBetween low high isBefore =
    if low >= high then
        low

    else
        let
            mid =
                (low + high) // 2
        in
        if isBefore mid then
            partitionBetween (mid + 1) high isBefore

        else
            partitionBetween low mid isBefore


insertAt : Int -> a -> Array a -> Array a
insertAt index value values =
    if index >= Array.length values then
        Array.push value values

    else
        Array.append (Array.push value (Array.slice 0 index values)) (Array.slice index (Array.length values) values)


removeAt : Int -> Array a -> Array a
removeAt index values =
    if index >= Array.length values - 1 then
        Array.slice 0 index values

    else
        Array.append (Array.slice 0 index values) (Array.slice (index + 1) (Array.length values) values)
