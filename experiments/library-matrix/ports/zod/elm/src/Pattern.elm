module Pattern exposing (custom, email, hostPatterns, uuid)

{-| The regular expressions, with Zod's own sources.
-}

import Regex
import Schema exposing (Check(..), Kind(..), Params, Pattern, Schema(..))
import Set


{-| `elm/regex` knows the flags `i` and `m`, and always sets `g`, which changes nothing here: `Regex.contains` starts at
the beginning of the text.
-}
make : String -> String -> Maybe Pattern
make source flags =
    let
        has flag =
            String.contains flag flags

        supported =
            String.all (\flag -> List.member flag [ 'g', 'i', 'm' ]) flags
                && Set.size (Set.fromList (String.toList flags)) == String.length flags

        -- Use native RegExp.source to render line terminators and their escapes.
        multilineSource =
            List.any (\ending -> String.contains ending source) [ "\n", "\u{000D}", "\u{2028}", "\u{2029}" ]
    in
    if not supported || multilineSource then
        Nothing

    else
        Regex.fromStringWith { caseInsensitive = has "i", multiline = has "m" } source
            |> Maybe.map (\regex -> { regex = regex, shown = "/" ++ escape source ++ "/" ++ sorted flags })


sorted : String -> String
sorted flags =
    List.filter (\flag -> String.contains flag flags) [ "g", "i", "m" ] |> String.concat


{-| `RegExp.prototype.source`: a slash outside a character class gets a backslash, unless it has one.
-}
escape : String -> String
escape source =
    let
        next char { output, isEscaped, isInClass } =
            { output =
                if char == '/' && not isEscaped && not isInClass then
                    '/' :: '\\' :: output

                else
                    char :: output
            , isEscaped = char == '\\' && not isEscaped
            , isInClass = (isInClass || (char == '[' && not isEscaped)) && not (char == ']' && not isEscaped)
            }
    in
    if String.isEmpty source then
        "(?:)"

    else
        String.foldl next { output = [], isEscaped = False, isInClass = False } source
            |> .output
            |> List.reverse
            |> String.fromList


known : String -> Pattern
known source =
    make source "" |> Maybe.withDefault { regex = Regex.never, shown = "" }


email : Pattern
email =
    known "^(?:[A-Za-z0-9_'+\\-]+\\.)*[A-Za-z0-9_'+\\-]*[A-Za-z0-9_+-]@(?:[A-Za-z0-9][A-Za-z0-9\\-]*\\.)+[A-Za-z]{2,}$"


uuid : Pattern
uuid =
    known
        ("^([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[1-8][0-9a-fA-F]{3}-[89abAB][0-9a-fA-F]{3}-[0-9a-fA-F]{12}"
            ++ "|00000000-0000-0000-0000-000000000000|ffffffff-ffff-ffff-ffff-ffffffffffff)$"
        )


custom : String -> String -> Params -> Check
custom source flags params =
    case make source flags of
        Just pattern ->
            RegexFormat pattern params

        Nothing ->
            HostRegex source flags params


{-| Compile these at schema construction, even if no input reaches the check.
Lazy references are names and each definition is visited separately.
-}
hostPatterns : Schema -> List ( String, String )
hostPatterns (Schema { kind, checks }) =
    let
        requested check =
            case check of
                HostRegex source flags _ ->
                    Just ( source, flags )

                _ ->
                    Nothing

        children =
            case kind of
                ArrayType element ->
                    [ element ]

                TupleType items rest ->
                    List.map .schema items ++ Maybe.withDefault [] (Maybe.map List.singleton rest)

                ObjectType { fields, catchall } ->
                    List.map (Tuple.second >> .schema) fields
                        ++ Maybe.withDefault [] (Maybe.map (.schema >> List.singleton) catchall)

                RecordType { key, value } ->
                    [ key, value ]

                UnionType options ->
                    options

                DiscriminatedUnionType { options } ->
                    options

                IntersectionType left right ->
                    [ left, right ]

                OptionalType inner ->
                    [ inner.schema ]

                NullableType inner ->
                    [ inner ]

                DefaultType inner _ ->
                    [ inner ]

                CatchType inner _ ->
                    [ inner ]

                PipeType from to ->
                    [ from, to ]

                _ ->
                    []
    in
    List.filterMap requested checks ++ List.concatMap hostPatterns children
