module Value exposing (Value, View(..), get, isArray, isBoolean, isNull, isObject, isUndefined, items, lookup, number, pairs, text, toBool, toNumber, toText, typeName, view)

{-| The untyped JavaScript values that Zod reads and builds, read with decoders.

Elm has no `undefined`, so the host sends one, and the functions that must know it take it as their first argument.

-}

import Json.Decode as Decode exposing (Decoder)


type alias Value =
    Decode.Value


type View
    = Undefined
    | Null
    | Boolean Bool
    | Number Float
    | Text String
    | Items (List Value)
    | Fields (List ( String, Value ))
      -- An object of the input inherits functions, such as `toString`. Decoders cannot read them.
    | Function


view : Value -> Value -> View
view undefined value =
    if isUndefined undefined value then
        Undefined

    else
        Decode.decodeValue viewDecoder value |> Result.withDefault Function


viewDecoder : Decoder View
viewDecoder =
    Decode.oneOf
        [ Decode.map Text Decode.string
        , Decode.map Number Decode.float
        , Decode.map Boolean Decode.bool
        , Decode.null Null
        , Decode.map Items (Decode.list Decode.value)
        , Decode.map Fields (Decode.keyValuePairs Decode.value)
        ]


{-| `undefined` must be the left operand: `==` compares an object there by its contents, and fails on a function.
-}
isUndefined : Value -> Value -> Bool
isUndefined undefined value =
    undefined == value


read : Decoder a -> Value -> Maybe a
read decoder value =
    Decode.decodeValue decoder value |> Result.toMaybe


isNull : Value -> Bool
isNull value =
    read (Decode.null True) value |> Maybe.withDefault False


isBoolean : Value -> Bool
isBoolean value =
    read Decode.bool value /= Nothing


text : Value -> Maybe String
text =
    read Decode.string


number : Value -> Maybe Float
number =
    read Decode.float


items : Value -> Maybe (List Value)
items =
    read (Decode.list Decode.value)


pairs : Value -> List ( String, Value )
pairs value =
    read (Decode.keyValuePairs Decode.value) value |> Maybe.withDefault []


{-| Whether it is an array. The decoder stops at the first element, so this does not read the array.
-}
isArray : Value -> Bool
isArray value =
    case Decode.decodeValue (Decode.list (Decode.fail "")) value of
        Err (Decode.Failure _ _) ->
            False

        _ ->
            True


{-| Zod's `isObject`: an object that is neither `null` nor an array. The decoder stops at the first field.
-}
isObject : Value -> Bool
isObject value =
    case Decode.decodeValue (Decode.keyValuePairs (Decode.fail "")) value of
        Err (Decode.Failure _ _) ->
            False

        _ ->
            True


{-| A field that the object has or inherits, as `key in object` tells.
-}
lookup : String -> Value -> Maybe Value
lookup key =
    read (Decode.field key Decode.value)


get : Value -> String -> Value -> Value
get undefined key object =
    lookup key object |> Maybe.withDefault undefined


{-| Zod's `parsedType`, with the names that the English locale has for the numbers that are not finite.
-}
typeName : Value -> Value -> String
typeName undefined value =
    if isArray value then
        "array"

    else if isObject value then
        "object"

    else
        case view undefined value of
            Undefined ->
                "undefined"

            Null ->
                "null"

            Boolean _ ->
                "boolean"

            Number float ->
                if isNaN float || isInfinite float then
                    String.fromFloat float

                else
                    "number"

            Text _ ->
                "string"

            _ ->
                "function"


{-| `String(value)`, or `Nothing` where that throws: an own `toString` of an input object is never a function.
-}
toText : Value -> Value -> Maybe String
toText undefined value =
    case view undefined value of
        Undefined ->
            Just "undefined"

        Null ->
            Just "null"

        Boolean True ->
            Just "true"

        Boolean False ->
            Just "false"

        Number float ->
            Just (String.fromFloat float)

        Text string ->
            Just string

        Items list ->
            List.foldr (\item -> Maybe.map2 (::) (itemText undefined item)) (Just []) list
                |> Maybe.map (String.join ",")

        Fields fields ->
            if List.any (\( key, _ ) -> key == "toString") fields then
                Nothing

            else
                Just "[object Object]"

        Function ->
            Nothing


itemText : Value -> Value -> Maybe String
itemText undefined value =
    case view undefined value of
        Undefined ->
            Just ""

        Null ->
            Just ""

        _ ->
            toText undefined value


{-| `Number(value)`, or `Nothing` where that throws.
-}
toNumber : Value -> Value -> Maybe Float
toNumber undefined value =
    case view undefined value of
        Undefined ->
            Just nan

        Null ->
            Just 0

        Boolean bool ->
            Just
                (if bool then
                    1

                 else
                    0
                )

        Number float ->
            Just float

        _ ->
            toText undefined value |> Maybe.map (String.trim >> textToNumber)


nan : Float
nan =
    0 / 0


{-| `String.toFloat` rejects the empty text and the literals with a radix, which JavaScript reads.
-}
textToNumber : String -> Float
textToNumber string =
    let
        withRadix radix =
            String.toLower (String.dropLeft 2 string) |> digits radix |> Maybe.withDefault nan
    in
    case String.toLower (String.left 2 string) of
        "" ->
            0

        "0x" ->
            withRadix 16

        "0o" ->
            withRadix 8

        "0b" ->
            withRadix 2

        _ ->
            String.toFloat string |> Maybe.withDefault nan


digits : Int -> String -> Maybe Float
digits radix string =
    let
        add char total =
            case String.indexes (String.fromChar char) (String.left radix "0123456789abcdef") of
                [ digit ] ->
                    Maybe.map (\sum -> sum * toFloat radix + toFloat digit) total

                _ ->
                    Nothing
    in
    if String.isEmpty string then
        Nothing

    else
        String.foldl add (Just 0) string


toBool : Value -> Value -> Bool
toBool undefined value =
    case view undefined value of
        Undefined ->
            False

        Null ->
            False

        Boolean bool ->
            bool

        Number float ->
            not (float == 0 || isNaN float)

        Text string ->
            not (String.isEmpty string)

        _ ->
            True
