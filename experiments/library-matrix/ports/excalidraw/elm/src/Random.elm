module Random exposing (Random, Seed, andThen, below, isOneIn, map, map2, mulberry, nonce, pick, repeat, roughjs, succeed, traverse, with)

{-| Work with random numbers, with the interface of elm/random. The seed goes on from one draw to the next.
-}

import Array exposing (Array)
import Bitwise


type alias Seed =
    Int


type alias Random a =
    Seed -> ( a, Seed )


{-| mulberry32: a number from 0 to 1.
-}
mulberry : Random Float
mulberry seed =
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


{-| The random generator of roughjs, which the package also takes its nonces from. A seed is never 0, where roughjs
would fall back to Math.random.
-}
roughjs : Random Float
roughjs seed =
    let
        next =
            Bitwise.or 0 (seed * 48271)
    in
    ( toFloat (Bitwise.and 0x7FFFFFFF next) / 2147483648, next )


{-| `randomInteger` of @excalidraw/common: a new seed or version nonce.
-}
nonce : Random Int
nonce =
    map (\value -> floor (value * 2147483648)) roughjs


below : Int -> Random Int
below count =
    map (\value -> floor (value * toFloat count)) mulberry


isOneIn : Int -> Random Bool
isOneIn count =
    map ((==) 0) (below count)


{-| One of the choices. The first one is apart, so that there is at least one.
-}
pick : a -> List a -> Random a
pick first others =
    below (1 + List.length others)
        |> map
            (\choice ->
                if choice == 0 then
                    first

                else
                    List.drop (choice - 1) others |> List.head |> Maybe.withDefault first
            )


succeed : a -> Random a
succeed value seed =
    ( value, seed )


map : (a -> b) -> Random a -> Random b
map change random seed =
    Tuple.mapFirst change (random seed)


map2 : (a -> b -> c) -> Random a -> Random b -> Random c
map2 combine first second seed =
    let
        ( a, afterFirst ) =
            first seed

        ( b, afterSecond ) =
            second afterFirst
    in
    ( combine a b, afterSecond )


{-| Draws the next argument of a function.
-}
with : Random a -> Random (a -> b) -> Random b
with argument function =
    map2 (<|) function argument


andThen : (a -> Random b) -> Random a -> Random b
andThen continue random seed =
    let
        ( value, rest ) =
            random seed
    in
    continue value rest


repeat : Int -> Random a -> Random (List a)
repeat count random =
    let
        collect rest values seed =
            if rest <= 0 then
                ( List.reverse values, seed )

            else
                let
                    ( value, next ) =
                        random seed
                in
                collect (rest - 1) (value :: values) next
    in
    collect count []


traverse : (a -> Random b) -> Array a -> Random (Array b)
traverse change items seed =
    Array.foldl
        (\item ( changed, rest ) -> Tuple.mapFirst (\value -> Array.push value changed) (change item rest))
        ( Array.empty, seed )
        items
