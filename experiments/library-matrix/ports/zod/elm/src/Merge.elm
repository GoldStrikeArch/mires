module Merge exposing (reconcileKeys, values)

{-| How Zod's intersection joins the results of its two sides.
-}

import Dict exposing (Dict)
import Issue exposing (Details(..), Issue, PathKey(..))
import Json.Encode as Encode
import Literal
import Payload exposing (Payload)
import Value exposing (Value)


{-| Zod's `mergeValues`: the joined value, or the path at which the two sides differ.
-}
values : Value -> Value -> Value -> Result (List String) Value
values undefined a b =
    if Value.isObject a && Value.isObject b then
        fields undefined a b

    else
        case ( Value.items a, Value.items b ) of
            ( Just first, Just second ) ->
                if List.length first == List.length second then
                    items undefined first second

                else
                    Err []

            _ ->
                if isSame undefined a b then
                    Ok a

                else
                    Err []


isSame : Value -> Value -> Value -> Bool
isSame undefined a b =
    case ( Literal.read undefined a, Literal.read undefined b ) of
        ( Just first, Just second ) ->
            first == second

        _ ->
            False


fields : Value -> Value -> Value -> Result (List String) Value
fields undefined a b =
    let
        ownPairs =
            Value.pairs >> List.filter (\( key, _ ) -> key /= "__proto__")

        ( aPairs, bPairs ) =
            ( ownPairs a, ownPairs b )

        bFields =
            Dict.fromList bPairs

        shared =
            List.filterMap (\( key, value ) -> Dict.get key bFields |> Maybe.map (\other -> ( key, value, other ))) aPairs

        mergeShared ( key, first, second ) =
            Result.andThen
                (\merged ->
                    values undefined first second
                        |> Result.map (\value -> ( key, value ) :: merged)
                        |> Result.mapError ((::) key)
                )
    in
    List.foldl mergeShared (Ok []) shared
        |> Result.map (\merged -> Encode.object (aPairs ++ bPairs ++ merged))


items : Value -> List Value -> List Value -> Result (List String) Value
items undefined first second =
    let
        mergeItem ( index, a, b ) =
            Result.andThen
                (\merged ->
                    values undefined a b
                        |> Result.map (\value -> value :: merged)
                        |> Result.mapError ((::) (String.fromInt index))
                )
    in
    List.map3 (\index a b -> ( index, a, b )) (List.range 0 (List.length first - 1)) first second
        |> List.foldl mergeItem (Ok [])
        |> Result.map (List.reverse >> Encode.list identity)


type alias Sides =
    { left : Bool, right : Bool }


{-| The issues about keys. `order` has the latest key first.
-}
type alias Keys =
    { order : List String
    , rejections : Dict String Sides
    , invalid : Dict String Issue
    , unrecognized : Maybe ( Issue, List String )
    , others : Payload
    }


{-| Adds the issues of both sides to the payload. A key counts as rejected only when both sides rejected it.
-}
reconcileKeys : Payload -> Payload -> Payload -> Payload
reconcileKeys left right payload =
    let
        collectAll side issues known =
            List.foldr (collect side) known issues

        keys =
            { order = [], rejections = Dict.empty, invalid = Dict.empty, unrecognized = Nothing, others = payload }
                |> collectAll (\sides -> { sides | left = True }) left.issues
                |> collectAll (\sides -> { sides | right = True }) right.issues

        both =
            List.reverse keys.order
                |> List.filter (\key -> Dict.get key keys.rejections == Just { left = True, right = True })

        ( aggregated, single ) =
            case keys.unrecognized of
                Just ( _, unrecognized ) ->
                    List.partition (\key -> List.member key unrecognized) both

                Nothing ->
                    ( [], both )

        withAggregated =
            case ( aggregated, keys.unrecognized ) of
                ( _ :: _, Just ( issue, _ ) ) ->
                    Payload.fail { issue | details = UnrecognizedKeys aggregated } keys.others

                _ ->
                    keys.others
    in
    List.filterMap (\key -> Dict.get key keys.invalid) single |> List.foldl Payload.fail withAggregated


collect : (Sides -> Sides) -> Issue -> Keys -> Keys
collect mark issue keys =
    case ( issue.details, issue.path ) of
        ( UnrecognizedKeys names, [] ) ->
            List.foldl (reject mark)
                { keys | unrecognized = Just (Maybe.withDefault ( issue, names ) keys.unrecognized) }
                names

        ( InvalidKey _, [ key ] ) ->
            let
                name =
                    case key of
                        Name text ->
                            text

                        Index index ->
                            String.fromInt index

                known =
                    Dict.get name keys.invalid |> Maybe.withDefault issue
            in
            reject mark name { keys | invalid = Dict.insert name known keys.invalid }

        _ ->
            { keys | others = Payload.fail issue keys.others }


reject : (Sides -> Sides) -> String -> Keys -> Keys
reject mark key keys =
    case Dict.get key keys.rejections of
        Just sides ->
            { keys | rejections = Dict.insert key (mark sides) keys.rejections }

        Nothing ->
            { keys
                | order = key :: keys.order
                , rejections = Dict.insert key (mark { left = False, right = False }) keys.rejections
            }
