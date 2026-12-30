module Order exposing (compareByIndex, syncInvalid, syncMoved)

{-| element/fractionalIndex.ts: keeps the index of every element in line with the array order.
-}

import Array exposing (Array)
import Dict exposing (Dict)
import Element exposing (Element)
import OrderKey
import Random exposing (Random)
import Set exposing (Set)


{-| Elements without a valid index, and the positions of the elements that bound them.
-}
type alias Gap =
    { lower : Int, positions : List Int, upper : Int }


{-| An index that bounds a gap, and where it is.
-}
type alias Bound =
    { index : Maybe String, position : Int }


{-| New indices by position.
-}
type alias Indices =
    Dict Int String


compareByIndex : Element -> Element -> Order
compareByIndex a b =
    case ( a.index, b.index ) of
        ( Just x, Just y ) ->
            if x == y then
                compare a.id b.id

            else
                compare x y

        _ ->
            compare a.id b.id


{-| Gives a new index to every element whose index does not fit its position.
-}
syncInvalid : Array Element -> Random (Array Element)
syncInvalid elements =
    case generate elements (invalidGaps elements) of
        Ok indices ->
            assign indices elements

        Err _ ->
            -- The bounds of a gap are in order, so that there are keys between them.
            Random.succeed elements


{-| Gives new indices to the moved elements only; to every wrong one if that is not enough.
-}
syncMoved : Set String -> Array Element -> Random (Array Element)
syncMoved moved elements =
    case generate elements (movedGaps moved elements) of
        Ok indices ->
            if areValid (Array.indexedMap (withIndex indices) elements) then
                assign indices elements

            else
                syncInvalid elements

        Err _ ->
            syncInvalid elements


withIndex : Indices -> Int -> Element -> Element
withIndex indices position element =
    case Dict.get position indices of
        Just index ->
            { element | index = Just index }

        Nothing ->
            element


assign : Indices -> Array Element -> Random (Array Element)
assign indices elements seed =
    let
        none =
            Element.none

        change position index ( changed, current ) =
            case Array.get position changed of
                Just element ->
                    Element.mutate { none | index = Just index } element current
                        |> Tuple.mapFirst (\next -> Array.set position next changed)

                Nothing ->
                    ( changed, current )
    in
    Dict.foldl change ( elements, seed ) indices


generate : Array Element -> List Gap -> Result String Indices
generate elements gaps =
    let
        fill { lower, positions, upper } =
            Result.andThen
                (\indices ->
                    OrderKey.between (indexAt lower elements) (indexAt upper elements) (List.length positions)
                        |> Result.map (List.map2 Tuple.pair positions >> List.foldl insert indices)
                )

        insert ( position, key ) =
            Dict.insert position key
    in
    List.foldl fill (Ok Dict.empty) gaps


indexAt : Int -> Array Element -> Maybe String
indexAt position elements =
    Array.get position elements |> Maybe.andThen .index


isValid : Maybe String -> Maybe String -> Maybe String -> Bool
isValid predecessor successor index =
    case index of
        Just current ->
            Maybe.withDefault True (Maybe.map (\lower -> lower < current) predecessor)
                && Maybe.withDefault True (Maybe.map (\upper -> current < upper) successor)

        Nothing ->
            False


{-| Is the candidate a tighter lower bound, or a later upper bound?
-}
isBeyond : Maybe String -> Maybe String -> Bool
isBeyond bound candidate =
    case ( candidate, bound ) of
        ( Just next, Just current ) ->
            next > current

        ( Just _, Nothing ) ->
            True

        ( Nothing, _ ) ->
            False


areValid : Array Element -> Bool
areValid elements =
    let
        check position =
            case Array.get position elements of
                Just { index } ->
                    -- Only an `if` makes the last call a loop; `&&` would fill the stack.
                    if isValid (indexAt (position - 1) elements) (indexAt (position + 1) elements) index then
                        check (position + 1)

                    else
                        False

                Nothing ->
                    True
    in
    check 0


movedGaps : Set String -> Array Element -> List Gap
movedGaps moved elements =
    let
        isMoved position =
            case Array.get position elements of
                Just { id } ->
                    Set.member id moved

                Nothing ->
                    False

        endFrom position =
            if isMoved position then
                endFrom (position + 1)

            else
                position

        search position gaps =
            if position >= Array.length elements then
                List.reverse gaps

            else if isMoved position then
                let
                    end =
                        endFrom position
                in
                search end ({ lower = position - 1, positions = List.range position (end - 1), upper = end } :: gaps)

            else
                search (position + 1) gaps
    in
    search 0 []


{-| The bounds are searched from the last ones that were found.
-}
lowerBound : Array Element -> Int -> Int -> Bound
lowerBound elements last position =
    let
        index =
            indexAt last elements

        candidate =
            indexAt (position - 1) elements
    in
    if isBeyond index candidate then
        { index = candidate, position = position - 1 }

    else
        { index = index, position = last }


upperBound : Array Element -> Int -> Int -> Bound
upperBound elements last position =
    let
        index =
            indexAt last elements
    in
    if index /= Nothing && position < last then
        { index = index, position = last }

    else
        searchUpper elements index (last + 1)


searchUpper : Array Element -> Maybe String -> Int -> Bound
searchUpper elements bound position =
    if position >= Array.length elements then
        { index = Nothing, position = position }

    else
        let
            candidate =
                indexAt position elements
        in
        if isBeyond bound candidate then
            { index = candidate, position = position }

        else
            searchUpper elements bound (position + 1)


invalidGaps : Array Element -> List Gap
invalidGaps elements =
    let
        count =
            Array.length elements

        fits position lower upper =
            isValid lower.index upper.index (indexAt position elements)

        search position lastLower lastUpper gaps =
            if position >= count then
                List.reverse gaps

            else
                let
                    lower =
                        lowerBound elements lastLower position

                    upper =
                        upperBound elements lastUpper position
                in
                if fits position lower upper then
                    search (position + 1) lower.position upper.position gaps

                else
                    let
                        ( end, endLower, endUpper ) =
                            extend (position + 1) lower.position upper.position

                        gap =
                            { lower = lower.position, positions = List.range position (end - 1), upper = endUpper }
                    in
                    search end endLower endUpper (gap :: gaps)

        extend position lastLower lastUpper =
            if position >= count then
                ( position, lastLower, lastUpper )

            else
                let
                    lower =
                        lowerBound elements lastLower position

                    upper =
                        upperBound elements lastUpper position
                in
                if fits position lower upper then
                    ( position, lastLower, lastUpper )

                else
                    extend (position + 1) lower.position upper.position
    in
    search 0 -1 0 []
