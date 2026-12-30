module Number exposing (hypot, infinity, remainder, sign)

{-| Functions of the platform's Math that elm/core does not have.
-}


infinity : Float
infinity =
    1 / 0


{-| The algorithm of Math.hypot in V8, with its rounding: the numbers are scaled by the larger one, and the sum is
compensated.
-}
hypot : Float -> Float -> Float
hypot x y =
    let
        largest =
            max (abs x) (abs y)
    in
    if largest == 0 then
        0

    else
        let
            a =
                abs x / largest

            b =
                abs y / largest
        in
        -- The first term leaves nothing to compensate.
        sqrt (a * a + b * b) * largest


{-| `%` for floats. It is exact, because the difference of two numbers within a factor of two is.
-}
remainder : Float -> Float -> Float
remainder divisor x =
    if x < 0 then
        -(remainder divisor -x)

    else if x < divisor then
        x

    else
        remainder divisor (x - largestMultiple divisor x)


{-| The largest product of the divisor and a power of two that is not above x.
-}
largestMultiple : Float -> Float -> Float
largestMultiple multiple x =
    if multiple * 2 > x then
        multiple

    else
        largestMultiple (multiple * 2) x


sign : Float -> Float
sign x =
    if x > 0 then
        1

    else if x < 0 then
        -1

    else
        x
