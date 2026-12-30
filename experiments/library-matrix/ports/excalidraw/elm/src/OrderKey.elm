module OrderKey exposing (between)

{-| fractional-indexing 3.2: strings that sort between two others. A key is an integer part, whose first character
gives its length, and a fraction.
-}


digits : String
digits =
    "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"


digitAt : Int -> String
digitAt i =
    String.slice i (i + 1) digits


valueOf : String -> Int
valueOf digit =
    String.indexes digit digits |> List.head |> Maybe.withDefault 0


smallestInteger : String
smallestInteger =
    "A" ++ String.repeat 26 "0"


{-| `generateNKeysBetween`: a number of keys in order. Without a bound, they are open on that side.
-}
between : Maybe String -> Maybe String -> Int -> Result String (List String)
between a b count =
    if count == 0 then
        Ok []

    else
        keyBetween a b
            |> Result.andThen
                (\key ->
                    if count == 1 then
                        Ok [ key ]

                    else
                        case ( a, b ) of
                            ( _, Nothing ) ->
                                iterate (\last -> keyBetween (Just last) Nothing) (count - 1) [ key ]
                                    |> Result.map List.reverse

                            ( Nothing, _ ) ->
                                iterate (\next -> keyBetween Nothing (Just next)) (count - 1) [ key ]

                            _ ->
                                Result.map2 (\before after -> before ++ key :: after)
                                    (between a (Just key) (count // 2))
                                    (between (Just key) b (count - count // 2 - 1))
                )


{-| Puts more keys before the first one of the list.
-}
iterate : (String -> Result String String) -> Int -> List String -> Result String (List String)
iterate next count keys =
    case ( count, keys ) of
        ( 0, _ ) ->
            Ok keys

        ( _, latest :: _ ) ->
            case next latest of
                Ok key ->
                    iterate next (count - 1) (key :: keys)

                Err error ->
                    Err error

        ( _, [] ) ->
            Ok []


{-| `generateKeyBetween`
-}
keyBetween : Maybe String -> Maybe String -> Result String String
keyBetween a b =
    case ( a, b ) of
        ( Nothing, Nothing ) ->
            Ok "a0"

        ( Nothing, Just upper ) ->
            parse upper
                |> Result.andThen
                    (\( integer, fraction ) ->
                        if integer == smallestInteger then
                            Result.map ((++) integer) (midpoint "" (Just fraction))

                        else if integer < upper then
                            Ok integer

                        else
                            Result.fromMaybe "cannot decrement any more" (decrement integer)
                    )

        ( Just lower, Nothing ) ->
            parse lower
                |> Result.andThen
                    (\( integer, fraction ) ->
                        case increment integer of
                            Just next ->
                                Ok next

                            Nothing ->
                                Result.map ((++) integer) (midpoint fraction Nothing)
                    )

        ( Just lower, Just upper ) ->
            if lower >= upper then
                Err (lower ++ " >= " ++ upper)

            else
                Result.map2 (keyBetweenParts upper) (parse lower) (parse upper)
                    |> Result.andThen identity


keyBetweenParts : String -> ( String, String ) -> ( String, String ) -> Result String String
keyBetweenParts upper ( integerA, fractionA ) ( integerB, fractionB ) =
    if integerA == integerB then
        Result.map ((++) integerA) (midpoint fractionA (Just fractionB))

    else
        case increment integerA of
            Just next ->
                if next < upper then
                    Ok next

                else
                    Result.map ((++) integerA) (midpoint fractionA Nothing)

            Nothing ->
                Err "cannot increment any more"


{-| A fraction between two fractions; without the second one, between the first and 1.
-}
midpoint : String -> Maybe String -> Result String String
midpoint a b =
    let
        upper =
            Maybe.withDefault "" b

        common =
            commonLength a upper 0
    in
    if b /= Nothing && a >= upper then
        Err (a ++ " >= " ++ upper)

    else if String.endsWith "0" a || String.endsWith "0" upper then
        Err "trailing zero"

    else if common > 0 then
        midpoint (String.dropLeft common a) (Just (String.dropLeft common upper))
            |> Result.map ((++) (String.left common upper))

    else
        let
            digitA =
                valueOf (String.left 1 a)

            digitB =
                if b == Nothing then
                    String.length digits

                else
                    valueOf (String.left 1 upper)
        in
        if digitB - digitA > 1 then
            -- Half is rounded up.
            Ok (digitAt ((digitA + digitB + 1) // 2))

        else if String.length upper > 1 then
            Ok (String.left 1 upper)

        else
            midpoint (String.dropLeft 1 a) Nothing
                |> Result.map ((++) (digitAt digitA))


{-| The length of the prefix that b shares with a. `a` counts as followed by zeros.
-}
commonLength : String -> String -> Int -> Int
commonLength a b length =
    let
        digitOf text =
            String.slice length (length + 1) text

        digitA =
            if length < String.length a then
                digitOf a

            else
                "0"
    in
    if length < String.length b && digitOf b == digitA then
        commonLength a b (length + 1)

    else
        length


{-| The integer part and the fraction of a valid key.
-}
parse : String -> Result String ( String, String )
parse key =
    let
        head =
            String.left 1 key

        length =
            if head >= "a" && head <= "z" then
                valueOf head - valueOf "a" + 2

            else if head >= "A" && head <= "Z" then
                valueOf "Z" - valueOf head + 2

            else
                0

        fraction =
            String.dropLeft length key
    in
    if length == 0 || length > String.length key || key == smallestInteger || String.endsWith "0" fraction then
        Err ("invalid order key: " ++ key)

    else
        Ok ( String.left length key, fraction )


{-| Adds a number to the one in the text. `Nothing` when all digits are the last one and wrap around.
-}
step : { by : Int, last : String, wrapped : String } -> Int -> String -> Maybe String
step change count text =
    if String.isEmpty text then
        Nothing

    else if String.endsWith change.last text then
        step change (count + 1) (String.dropRight 1 text)

    else
        Just
            (String.dropRight 1 text
                ++ digitAt (valueOf (String.right 1 text) + change.by)
                ++ String.repeat count change.wrapped
            )


increment : String -> Maybe String
increment integer =
    let
        head =
            String.left 1 integer

        rest =
            String.dropLeft 1 integer

        -- A longer number after "a", a shorter one before.
        length =
            if head >= "a" then
                String.length rest + 1

            else
                String.length rest - 1
    in
    case step { by = 1, last = "z", wrapped = "0" } 0 rest of
        Just next ->
            Just (head ++ next)

        Nothing ->
            if head == "Z" then
                Just "a0"

            else if head == "z" then
                Nothing

            else
                Just (digitAt (valueOf head + 1) ++ String.repeat length "0")


decrement : String -> Maybe String
decrement integer =
    let
        head =
            String.left 1 integer

        rest =
            String.dropLeft 1 integer

        length =
            if head < "a" then
                String.length rest + 1

            else
                String.length rest - 1
    in
    case step { by = -1, last = "0", wrapped = "z" } 0 rest of
        Just next ->
            Just (head ++ next)

        Nothing ->
            if head == "a" then
                Just "Zz"

            else if head == "A" then
                Nothing

            else
                Just (digitAt (valueOf head - 1) ++ String.repeat length "z")
