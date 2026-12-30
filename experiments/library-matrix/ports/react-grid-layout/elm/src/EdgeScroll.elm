module EdgeScroll exposing (Axis, step)

{-| react/components/edgeScroll: how far a container scrolls in one frame while the pointer of a drag
is near its edge. The host finds the containers, runs the frames and scrolls.
-}


{-| `start` and `end` are the edges of the container. It can scroll by `range`, to the negative side
if it is reversed.
-}
type alias Axis =
    { pointer : Float, start : Float, end : Float, scroll : Float, range : Float, isReversed : Bool }


threshold : Float
threshold =
    50


distance : Float
distance =
    12


step : Axis -> Float
step { pointer, start, end, scroll, range, isReversed } =
    let
        ( lowest, highest ) =
            if isReversed then
                ( -range, 0 )

            else
                ( 0, range )
    in
    if pointer < start + threshold && scroll > lowest then
        -distance

    else if pointer > end - threshold && scroll < highest then
        distance

    else
        0
