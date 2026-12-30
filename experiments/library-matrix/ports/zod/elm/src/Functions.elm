module Functions exposing (refinements, superRefinements, transforms)

{-| The user-written functions of libraries/zod/functions.mjs. They take the host's `undefined` first.
-}

import Dict exposing (Dict)
import Issue exposing (PathKey(..))
import Json.Encode as Encode
import Literal exposing (Literal)
import Value exposing (Value)


transforms : Dict String (Value -> Value -> Result String Value)
transforms =
    Dict.fromList
        [ ( "size", \undefined value -> Ok (Maybe.withDefault undefined (size value)) )
        , ( "cents", \_ value -> Ok (Value.number value |> Maybe.map (\number -> Encode.int (round (number * 100))) |> Maybe.withDefault value) )
        , ( "upper", \_ value -> Ok (onText (String.toUpper >> Encode.string) value) )
        , ( "split", \_ value -> Ok (onText (String.split "," >> Encode.list Encode.string) value) )
        , ( "wrap", \_ value -> Ok (Encode.object [ ( "value", value ) ]) )
        , ( "fullName", \undefined value -> Ok (Encode.string (field undefined "first" value ++ " " ++ field undefined "last" value)) )
        , ( "toNumber", toNumber )
        ]


onText : (String -> Value) -> Value -> Value
onText change value =
    Value.text value |> Maybe.map change |> Maybe.withDefault value


size : Value -> Maybe Value
size value =
    case Value.text value of
        Just text ->
            Just (Encode.int (String.length text))

        Nothing ->
            Value.items value |> Maybe.map (List.length >> Encode.int)


field : Value -> String -> Value -> String
field undefined key value =
    Value.get undefined key value |> Value.toText undefined |> Maybe.withDefault ""


toNumber : Value -> Value -> Result String Value
toNumber undefined value =
    case Value.toNumber undefined value of
        Just number ->
            if isNaN number then
                Err "Not a number"

            else
                Ok (Encode.float number)

        Nothing ->
            Err "Not a number"


refinements : Dict String (Value -> Value -> Bool)
refinements =
    Dict.fromList
        [ ( "even", \_ value -> Value.number value |> Maybe.map (\number -> toFloat (floor (number / 2)) * 2 == number) |> Maybe.withDefault False )
        , ( "noSpaces", \_ value -> Value.text value |> Maybe.map (String.contains " " >> not) |> Maybe.withDefault False )
        , ( "passwordsMatch"
          , \undefined value ->
                isSame (Literal.read undefined (Value.get undefined "password" value))
                    (Literal.read undefined (Value.get undefined "confirm" value))
          )
        , ( "endAfterStart"
          , \undefined value ->
                Maybe.map2 (>=) (numberAt undefined "end" value) (numberAt undefined "start" value) |> Maybe.withDefault False
          )
        , ( "notEmpty", \_ value -> not (List.isEmpty (Value.pairs value) && List.isEmpty (Value.items value |> Maybe.withDefault [])) )
        ]


{-| `===` for two primitives. An object of the input is only the same as itself.
-}
isSame : Maybe Literal -> Maybe Literal -> Bool
isSame first second =
    first /= Nothing && first == second


numberAt : Value -> String -> Value -> Maybe Float
numberAt undefined key value =
    Value.get undefined key value |> Value.toNumber undefined


superRefinements : Dict String (Value -> Value -> List ( PathKey, String ))
superRefinements =
    Dict.fromList [ ( "uniqueItems", uniqueItems ), ( "totalMatches", totalMatches ) ]


uniqueItems : Value -> Value -> List ( PathKey, String )
uniqueItems undefined value =
    let
        items =
            Value.items value |> Maybe.withDefault [] |> List.map (Literal.read undefined)

        isRepeated ( index, item ) =
            List.any (isSame item) (List.take index items)
    in
    List.indexedMap Tuple.pair items
        |> List.filter isRepeated
        |> List.map (\( index, _ ) -> ( Index index, "Duplicate item at " ++ String.fromInt index ))


totalMatches : Value -> Value -> List ( PathKey, String )
totalMatches undefined order =
    let
        numberOf key value =
            numberAt undefined key value |> Maybe.withDefault 0

        sum =
            Value.get undefined "items" order
                |> Value.items
                |> Maybe.withDefault []
                |> List.foldl (\item total -> total + numberOf "qty" item * numberOf "price" item) 0
    in
    if abs (sum - numberOf "total" order) > 0.005 then
        [ ( Name "total", "Total does not match the items" ) ]

    else
        []
