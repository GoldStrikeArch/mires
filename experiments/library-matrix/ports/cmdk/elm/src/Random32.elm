module Random32 exposing (Generator, Seed, andMap, andThen, constant, float, hashString, int, list, map, mix, seed, when)

{-| The generator and the hash of program.mjs, with the seed passed along as in elm/random.
-}

import Bitwise
import Char


type Seed
    = Seed Int


type alias Generator a =
    Seed -> ( a, Seed )


seed : Int -> Seed
seed =
    Seed


{-| The product of two 32-bit integers in 32 bits. A plain product would lose its low bits.
-}
multiply : Int -> Int -> Int
multiply a b =
    let
        high =
            Bitwise.shiftRightZfBy 16 a

        low =
            Bitwise.and 0xFFFF a
    in
    Bitwise.or 0 (low * Bitwise.or 0 b + Bitwise.shiftLeftBy 16 (Bitwise.and 0xFFFF (high * Bitwise.and 0xFFFF b)))


float : Generator Float
float (Seed state) =
    let
        s =
            Bitwise.or 0 (state + 0x6D2B79F5)

        t =
            multiply (Bitwise.xor s (Bitwise.shiftRightZfBy 15 s)) (Bitwise.or 1 s)

        u =
            Bitwise.xor (t + multiply (Bitwise.xor t (Bitwise.shiftRightZfBy 7 t)) (Bitwise.or 61 t)) t
    in
    ( toFloat (Bitwise.shiftRightZfBy 0 (Bitwise.xor u (Bitwise.shiftRightZfBy 14 u))) / 4294967296, Seed s )


int : Int -> Generator Int
int count =
    map (\value -> floor (value * toFloat count)) float


constant : a -> Generator a
constant value state =
    ( value, state )


map : (a -> b) -> Generator a -> Generator b
map change generator state =
    Tuple.mapFirst change (generator state)


{-| Takes the numbers of the first generator before those of the second.
-}
andMap : Generator a -> Generator (a -> b) -> Generator b
andMap generator change state =
    let
        ( apply, next ) =
            change state
    in
    map apply generator next


andThen : (a -> Generator b) -> Generator a -> Generator b
andThen next generator state =
    let
        ( value, after ) =
            generator state
    in
    next value after


{-| Takes no number if the condition does not hold.
-}
when : Bool -> a -> Generator a -> Generator a
when condition other generator =
    if condition then
        generator

    else
        constant other


list : Int -> Generator a -> Generator (List a)
list count generator =
    listHelp count generator []


listHelp : Int -> Generator a -> List a -> Generator (List a)
listHelp count generator values state =
    if count <= 0 then
        ( List.reverse values, state )

    else
        let
            ( value, next ) =
                generator state
        in
        listHelp (count - 1) generator (value :: values) next


mix : Int -> Int -> Int
mix hash value =
    Bitwise.or 0 (multiply hash 31 + value)


{-| Hashes UTF-16 units. A character outside the basic plane has two.
-}
hashString : String -> Int -> Int
hashString text hash =
    String.foldl (\character mixed -> List.foldl (\unit h -> mix h unit) mixed (units (Char.toCode character))) hash text


units : Int -> List Int
units code =
    if code < 0x00010000 then
        [ code ]

    else
        [ 0xD800 + (code - 0x00010000) // 1024, 0xDC00 + modBy 1024 (code - 0x00010000) ]
