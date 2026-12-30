module Arrays exposing (all, any, concatMap, filterMap, find, findIndex, foldResult, last, member, reverse, traverse)

{-| What `Array` lacks.
-}

import Array exposing (Array)


findIndex : (a -> Bool) -> Array a -> Maybe Int
findIndex accept array =
    findIndexFrom 0 accept array


findIndexFrom : Int -> (a -> Bool) -> Array a -> Maybe Int
findIndexFrom index accept array =
    case Array.get index array of
        Just item ->
            if accept item then
                Just index

            else
                findIndexFrom (index + 1) accept array

        Nothing ->
            Nothing


find : (a -> Bool) -> Array a -> Maybe a
find accept array =
    Maybe.andThen (\index -> Array.get index array) (findIndex accept array)


any : (a -> Bool) -> Array a -> Bool
any accept array =
    findIndex accept array /= Nothing


all : (a -> Bool) -> Array a -> Bool
all accept array =
    not (any (not << accept) array)


member : a -> Array a -> Bool
member item array =
    any ((==) item) array


last : Array a -> Maybe a
last array =
    Array.get (Array.length array - 1) array


reverse : Array a -> Array a
reverse array =
    Array.foldr Array.push Array.empty array


filterMap : (a -> Maybe b) -> Array a -> Array b
filterMap convert array =
    Array.foldl
        (\item converted ->
            case convert item of
                Just value ->
                    Array.push value converted

                Nothing ->
                    converted
        )
        Array.empty
        array


concatMap : (a -> Array b) -> Array a -> Array b
concatMap convert array =
    Array.foldl (\item converted -> Array.append converted (convert item)) Array.empty array


{-| Folds from the first item on, up to the first error.
-}
foldResult : (a -> b -> Result e b) -> b -> Array a -> Result e b
foldResult add initial array =
    foldResultFrom 0 add initial array


foldResultFrom : Int -> (a -> b -> Result e b) -> b -> Array a -> Result e b
foldResultFrom index add result array =
    case Array.get index array of
        Just item ->
            case add item result of
                Ok next ->
                    foldResultFrom (index + 1) add next array

                Err error ->
                    Err error

        Nothing ->
            Ok result


{-| Converts all items, or returns the first error.
-}
traverse : (a -> Result e b) -> Array a -> Result e (Array b)
traverse convert array =
    foldResult (\item converted -> Result.map (\value -> Array.push value converted) (convert item)) Array.empty array
