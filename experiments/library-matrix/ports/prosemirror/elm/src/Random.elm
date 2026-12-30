module Random exposing (Generator, Seeds, andThen, array, below, float, fromResult, initialSeeds, letterBelow, map, map2, succeed)

{-| mulberry32, a seeded generator of numbers from 0 to 1, with the interface of elm/random.
-}

import Array exposing (Array)
import Bitwise
import Error exposing (Error)


{-| One stream shapes the session, and the other fills in the letters of its text.
-}
type alias Seeds =
    { shape : Int, letters : Int }


initialSeeds : Int -> Int -> Seeds
initialSeeds seed salt =
    { shape = Bitwise.or 0 seed, letters = Bitwise.or 0 (seed + salt) }


{-| Random work that can fail. The seeds move on even then.
-}
type alias Generator a =
    Seeds -> ( Result Error a, Seeds )


next : Int -> ( Float, Int )
next seed =
    let
        state =
            Bitwise.or 0 (seed + 0x6D2B79F5)

        a =
            multiply (Bitwise.xor state (Bitwise.shiftRightZfBy 15 state)) (Bitwise.or 1 state)

        b =
            Bitwise.xor a (a + multiply (Bitwise.xor a (Bitwise.shiftRightZfBy 7 a)) (Bitwise.or 61 a))

        result =
            Bitwise.shiftRightZfBy 0 (Bitwise.xor b (Bitwise.shiftRightZfBy 14 b))
    in
    ( toFloat result / 4294967296, state )


{-| Multiplies as 32-bit integers. The whole product could be too large for a number.
-}
multiply : Int -> Int -> Int
multiply a b =
    let
        high =
            Bitwise.shiftRightZfBy 16 a

        low =
            Bitwise.and 0xFFFF a
    in
    Bitwise.or 0 (low * b + Bitwise.shiftLeftBy 16 (high * b))


float : Generator Float
float seeds =
    let
        ( value, shape ) =
            next seeds.shape
    in
    ( Ok value, { seeds | shape = shape } )


below : Int -> Generator Int
below count =
    map (\value -> floor (value * toFloat count)) float


{-| Like `below`, from the stream for letters. It cannot fail.
-}
letterBelow : Int -> Seeds -> ( Int, Seeds )
letterBelow count seeds =
    let
        ( value, letters ) =
            next seeds.letters
    in
    ( floor (value * toFloat count), { seeds | letters = letters } )


succeed : a -> Generator a
succeed value seeds =
    ( Ok value, seeds )


fromResult : Result Error a -> Generator a
fromResult result seeds =
    ( result, seeds )


map : (a -> b) -> Generator a -> Generator b
map change generator seeds =
    Tuple.mapFirst (Result.map change) (generator seeds)


andThen : (a -> Generator b) -> Generator a -> Generator b
andThen continue generator seeds =
    case generator seeds of
        ( Ok value, rest ) ->
            continue value rest

        ( Err error, rest ) ->
            ( Err error, rest )


map2 : (a -> b -> c) -> Generator a -> Generator b -> Generator c
map2 combine first second =
    andThen (\a -> map (combine a) second) first


array : Int -> Generator a -> Generator (Array a)
array count generator =
    collect count generator Array.empty


collect : Int -> Generator a -> Array a -> Generator (Array a)
collect count generator items seeds =
    if count <= 0 then
        ( Ok items, seeds )

    else
        case generator seeds of
            ( Ok item, rest ) ->
                collect (count - 1) generator (Array.push item items) rest

            ( Err error, rest ) ->
                ( Err error, rest )
