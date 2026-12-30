module Parser.Params exposing
    ( Param
    , Params
    , addDigit
    , addParam
    , addSubParam
    , appendDigit
    , count
    , default
    , second
    , toList
    , value
    )

{-| The numeric parameters of a sequence.

The original keeps them and their sub-parameters in two typed arrays; here each parameter holds its
own sub-parameters. While a sequence is read, both lists have the newest first.

-}


{-| An empty sub-parameter is -1.
-}
type alias Param =
    { value : Int
    , subParams : List Int
    }


type alias Params =
    { params : List Param
    , length : Int
    , subParamsLength : Int
    , digits : DigitTarget
    }


{-| What the next digit belongs to. Digits behind the limits are ignored, and then so are all
further sub-parameters.
-}
type DigitTarget
    = LastParam
    | LastSubParam
    | IgnoredParam
    | IgnoredSubParam


{-| Parameters and sub-parameters kept per sequence.
-}
maxLength : Int
maxLength =
    32


maxValue : Int
maxValue =
    0x7FFFFFFF


{-| Zero default mode: the first parameter is 0 until digits arrive.
-}
default : Params
default =
    { params = [ { value = 0, subParams = [] } ]
    , length = 1
    , subParamsLength = 0
    , digits = LastParam
    }


addParam : Params -> Params
addParam params =
    if params.length >= maxLength then
        { params | digits = IgnoredParam }

    else
        { params
            | params = { value = 0, subParams = [] } :: params.params
            , length = params.length + 1
            , digits = LastParam
        }


addSubParam : Params -> Params
addSubParam params =
    if params.digits == IgnoredParam || params.digits == IgnoredSubParam || params.subParamsLength >= maxLength then
        { params | digits = IgnoredSubParam }

    else
        { params
            | params = changeLast (\last -> { last | subParams = -1 :: last.subParams }) params.params
            , subParamsLength = params.subParamsLength + 1
            , digits = LastSubParam
        }


changeLast : (Param -> Param) -> List Param -> List Param
changeLast change params =
    case params of
        last :: rest ->
            change last :: rest

        [] ->
            []


addDigit : Int -> Params -> Params
addDigit digit params =
    let
        addToSubParam last =
            case last.subParams of
                subParam :: rest ->
                    { last | subParams = appendDigit digit (max subParam 0) :: rest }

                [] ->
                    last
    in
    case params.digits of
        LastParam ->
            { params | params = changeLast (\last -> { last | value = appendDigit digit last.value }) params.params }

        LastSubParam ->
            { params | params = changeLast addToSubParam params.params }

        IgnoredParam ->
            params

        IgnoredSubParam ->
            params


{-| Appends a decimal digit, up to `maxValue`.
-}
appendDigit : Int -> Int -> Int
appendDigit digit number =
    min maxValue (number * 10 + digit)


{-| All parameters in order.
-}
toList : Params -> List Param
toList params =
    let
        inOrder param =
            if List.isEmpty param.subParams then
                param

            else
                { param | subParams = List.reverse param.subParams }
    in
    List.foldl (\param list -> inOrder param :: list) [] params.params


{-| The first parameter.
-}
value : List Param -> Int
value params =
    case params of
        first :: _ ->
            first.value

        [] ->
            0


{-| The first parameter, with 0 read as 1.
-}
count : List Param -> Int
count params =
    max (value params) 1


{-| The second parameter, 0 if there is none.
-}
second : List Param -> Int
second params =
    value (List.drop 1 params)
