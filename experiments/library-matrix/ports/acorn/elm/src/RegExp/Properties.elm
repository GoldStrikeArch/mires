module RegExp.Properties exposing (Value(..), isBinary, isOfStrings, valueOf)

{-| Names that a `\p{..}` escape accepts, by edition.
-}

import Set exposing (Set)
import UnicodeTables
import Words


type Value
    = UnknownProperty
    | UnknownValue
    | KnownValue


generalCategories : Set String
generalCategories =
    Words.fromText UnicodeTables.generalCategories


binaryProperties : List ( Int, Set String )
binaryProperties =
    List.map (Tuple.mapSecond Words.fromText) UnicodeTables.binaryProperties


propertiesOfStrings : Set String
propertiesOfStrings =
    Words.fromText UnicodeTables.propertiesOfStrings


scripts : List ( Int, Set String )
scripts =
    List.map (Tuple.mapSecond Words.fromText) UnicodeTables.scripts


{-| Whether an edition up to `ecmaVersion` added the name.
-}
isAddedBy : Int -> List ( Int, Set String ) -> String -> Bool
isAddedBy ecmaVersion editions name =
    List.any (\( added, names ) -> added <= ecmaVersion && Set.member name names) editions


isBinary : Int -> String -> Bool
isBinary ecmaVersion name =
    Set.member name generalCategories || isAddedBy ecmaVersion binaryProperties name


isOfStrings : Int -> String -> Bool
isOfStrings ecmaVersion name =
    ecmaVersion >= 14 && Set.member name propertiesOfStrings


valueOf : Int -> String -> String -> Value
valueOf ecmaVersion property value =
    let
        known isKnown =
            if isKnown then
                KnownValue

            else
                UnknownValue
    in
    if property == "General_Category" || property == "gc" then
        known (Set.member value generalCategories)

    else if List.member property [ "Script", "sc", "Script_Extensions", "scx" ] then
        known (isAddedBy ecmaVersion scripts value)

    else
        UnknownProperty
