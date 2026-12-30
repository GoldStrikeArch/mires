module Words exposing (Words, forEdition, fromText, isReserved)

{-| The word lists that acorn tests with regular expressions, as sets.
-}

import Set exposing (Set)


{-| `reserved` words cannot name a variable although they are no keywords of the edition. Strict mode
adds `strict` ones, and forbids to bind or assign to those of `strictBind`.
-}
type alias Words =
    { keywords : Set String
    , reserved : Set String
    , strict : Set String
    , strictBind : Set String
    }


fromText : String -> Set String
fromText text =
    Set.fromList (String.words text)


es5Keywords : Set String
es5Keywords =
    fromText "break case catch continue debugger default do else finally for function if return switch throw try var while with null true false instanceof typeof void delete new in this"


es5ModuleKeywords : Set String
es5ModuleKeywords =
    Set.union es5Keywords (fromText "export import")


es6Keywords : Set String
es6Keywords =
    Set.union es5Keywords (fromText "const class extends export import super")


forEdition : { ecmaVersion : Int, inModule : Bool } -> Words
forEdition { ecmaVersion, inModule } =
    let
        keywords =
            if ecmaVersion >= 6 then
                es6Keywords

            else if inModule then
                es5ModuleKeywords

            else
                es5Keywords

        words =
            if ecmaVersion < 5 then
                -- acorn allows reserved words in ES3 unless it is told otherwise.
                Set.empty

            else if ecmaVersion == 5 then
                fromText "class enum extends super const export import"

            else
                fromText "enum"

        reserved =
            if inModule && ecmaVersion >= 5 then
                Set.insert "await" words

            else
                words

        strict =
            Set.union reserved (fromText "implements interface let package private protected public static yield")
    in
    { keywords = keywords
    , reserved = reserved
    , strict = strict
    , strictBind = Set.union strict (fromText "eval arguments")
    }


isReserved : Words -> Bool -> String -> Bool
isReserved words isStrict word =
    Set.member word
        (if isStrict then
            words.strict

         else
            words.reserved
        )
