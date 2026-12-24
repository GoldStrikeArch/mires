module Quickselect exposing (multiSelect)

{-| quickselect 3.0.0 on a persistent array: a swap copies the path to each of its two elements.

A comparison of two Floats that are not literals calls `_Utils_cmp`, so the hot loops here and in
RBush compare a difference with 0, which compiles to a plain JS comparison.

-}

import Array exposing (Array)


at : Int -> a -> Array a -> a
at i fallback arr =
    case Array.get i arr of
        Just x ->
            x

        Nothing ->
            fallback


swap : a -> Int -> Int -> Array a -> Array a
swap fallback i j arr =
    Array.set j (at i fallback arr) (Array.set i (at j fallback arr) arr)


{-| Rearranges items so that all items in [left, k] are the smallest.
-}
quickselect : (a -> Float) -> Int -> Int -> Int -> Array a -> Array a
quickselect key k left right given =
    if right - left <= 0 then
        given

    else
        case Array.get k given of
            Nothing ->
                given

            Just any ->
                let
                    sampled =
                        if right - left > 600 then
                            sample key k left right given

                        else
                            given

                    -- `any` only answers an index out of range, which does not occur.
                    t =
                        at k any sampled

                    pivoted =
                        swap t left k sampled

                    bounded =
                        if key (at right t pivoted) - key t > 0 then
                            swap t left right pivoted

                        else
                            pivoted

                    split =
                        partition key t left right bounded

                    pivotFirst =
                        key (at left t split.items) - key t == 0

                    j =
                        if pivotFirst then
                            split.j

                        else
                            split.j + 1

                    placed =
                        if pivotFirst then
                            swap t left j split.items

                        else
                            swap t j right split.items
                in
                quickselect key
                    k
                    (if j - k <= 0 then
                        j + 1

                     else
                        left
                    )
                    (if k - j <= 0 then
                        j - 1

                     else
                        right
                    )
                    placed


{-| The recursive step that first selects within a sample around k. elm/core has no `exp`, so
`Math.exp x` is `e ^ x`, which is `Math.pow` of the rounded constant; the two differ in the last few
bits, far below what the floors keep.
-}
sample : (a -> Float) -> Int -> Int -> Int -> Array a -> Array a
sample key k left right arr =
    let
        n =
            toFloat (right - left + 1)

        m =
            toFloat (k - left + 1)

        z =
            logBase e n

        s =
            0.5 * e ^ (2 * z / 3)

        sd =
            0.5
                * sqrt (z * s * (n - s) / n)
                * (if m - n / 2 < 0 then
                    -1

                   else
                    1
                  )

        newLeft =
            floor (toFloat k - m * s / n + sd)

        newRight =
            floor (toFloat k + (n - m) * s / n + sd)
    in
    quickselect key k (max left newLeft) (min right newRight) arr


partition : (a -> Float) -> a -> Int -> Int -> Array a -> { items : Array a, j : Int }
partition key t i j items =
    if i - j < 0 then
        let
            swapped =
                swap t i j items
        in
        partition key t (scanUp key t (i + 1) swapped) (scanDown key t (j - 1) swapped) swapped

    else
        { items = items, j = j }


scanUp : (a -> Float) -> a -> Int -> Array a -> Int
scanUp key t i items =
    if key (at i t items) - key t < 0 then
        scanUp key t (i + 1) items

    else
        i


scanDown : (a -> Float) -> a -> Int -> Array a -> Int
scanDown key t j items =
    if key (at j t items) - key t > 0 then
        scanDown key t (j - 1) items

    else
        j


{-| Sorts an array so that items come in groups of n unsorted items, with groups sorted between each
other; combines selection with a binary divide and conquer approach.
-}
multiSelect : (a -> Float) -> Int -> Int -> Int -> Array a -> Array a
multiSelect key left right n arr =
    selectRanges key n [ ( left, right ) ] arr


selectRanges : (a -> Float) -> Int -> List ( Int, Int ) -> Array a -> Array a
selectRanges key n stack arr =
    case stack of
        [] ->
            arr

        ( left, right ) :: rest ->
            if right - left - n <= 0 then
                selectRanges key n rest arr

            else
                let
                    mid =
                        left + ceiling (toFloat (right - left) / toFloat n / 2) * n
                in
                selectRanges key n (( mid, right ) :: ( left, mid ) :: rest) (quickselect key mid left right arr)
