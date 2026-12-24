module FilterFns exposing (FilterValue(..), ResolvedFilter, autoRemove, resolve, test)

{-| The built-in filter functions with their resolvers.
-}

import Cell exposing (Cell(..))
import Row exposing (Column, FilterFn(..), Store)


type FilterValue
    = Search String
    | Range Float Float


{-| A filter whose value was normalised once, before any row is tested.
-}
type alias ResolvedFilter =
    { column : Column, filterFn : FilterFn, value : FilterValue }


{-| Whether a filter with this value does nothing and is not kept in the state.
-}
autoRemove : FilterValue -> Bool
autoRemove value =
    case value of
        Search text ->
            String.isEmpty text

        Range _ _ ->
            False


resolve : FilterFn -> FilterValue -> Column -> ResolvedFilter
resolve filterFn value column =
    { column = column, filterFn = filterFn, value = resolveValue filterFn value }


resolveValue : FilterFn -> FilterValue -> FilterValue
resolveValue filterFn value =
    case value of
        Search text ->
            if isRangeFilter filterFn then
                value

            else
                Search (String.toLower text)

        Range min max ->
            if isRangeFilter filterFn then
                let
                    low =
                        orElse (-1 / 0) min

                    high =
                        orElse (1 / 0) max
                in
                if low > high then
                    Range high low

                else
                    Range low high

            else
                value


orElse : Float -> Float -> Float
orElse default number =
    if isNaN number then
        default

    else
        number


test : ResolvedFilter -> Int -> Store -> ( Bool, Store )
test filter row store =
    let
        ( cell, next ) =
            Row.getValue filter.column row store
    in
    ( case filter.value of
        Range min max ->
            case cell of
                Number number ->
                    number >= min && number <= max && isRangeFilter filter.filterFn

                _ ->
                    False

        Search search ->
            case cell of
                Undefined ->
                    False

                _ ->
                    testText filter.filterFn search (String.toLower (Cell.toText cell))
    , next
    )


testText : FilterFn -> String -> String -> Bool
testText filterFn search text =
    case filterFn of
        IncludesString ->
            String.contains search text

        StartsWith ->
            String.startsWith search text

        EqualsString ->
            text == search

        InNumberRange ->
            False


isRangeFilter : FilterFn -> Bool
isRangeFilter filterFn =
    case filterFn of
        InNumberRange ->
            True

        _ ->
            False
