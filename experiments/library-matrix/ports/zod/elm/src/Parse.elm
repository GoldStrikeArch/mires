module Parse exposing (safeParse)

{-| Zod's interpreted parsers.
-}

import Check
import Dict
import Issue exposing (Bound, Details(..), Issue, PathKey(..), Resume(..))
import Json.Encode as Encode
import Literal exposing (Literal(..), LiteralSet)
import Merge
import Payload exposing (Event(..), Payload)
import Regex exposing (Regex)
import Schema exposing (Context, Kind(..), OptIn(..), Part, Schema(..))
import Set
import Value exposing (Value)


safeParse : Context -> Schema -> Value -> Payload
safeParse context schema value =
    run context schema (Payload.start value)


run : Context -> Schema -> Payload -> Payload
run context (Schema { kind, errors, checks }) payload =
    let
        result =
            case kind of
                ArrayType element ->
                    parseArray context errors checks element payload

                _ ->
                    parse context errors kind payload
    in
    if List.isEmpty checks then
        result

    else
        Check.run context errors checks result


{-| Parses a value inside the payload's, and gives the payload the events of that.
-}
parsePart : Context -> Schema -> Value -> Payload -> ( Payload, Payload )
parsePart context schema value payload =
    let
        result =
            run context schema (Payload.start value)
    in
    ( result, Payload.hear result payload )


parse : Context -> List String -> Kind -> Payload -> Payload
parse context errors kind payload =
    case kind of
        StringType { coerce } ->
            coerced coerce (Value.toText context.undefined >> Maybe.map Encode.string) payload
                |> expect errors "string" (Value.text >> isJust)

        NumberType { coerce } ->
            coerced coerce (Value.toNumber context.undefined >> Maybe.map Encode.float) payload |> parseNumber errors

        BooleanType { coerce } ->
            coerced coerce (Value.toBool context.undefined >> Encode.bool >> Just) payload
                |> expect errors "boolean" Value.isBoolean

        NullType ->
            expect errors "null" Value.isNull payload

        UndefinedType ->
            expect errors "undefined" (Value.isUndefined context.undefined) payload

        AnyType ->
            payload

        NeverType ->
            invalidType errors "never" payload

        LiteralType literals set ->
            case Literal.read context.undefined payload.value |> Maybe.map (\literal -> Literal.member literal set) of
                Just True ->
                    payload

                _ ->
                    failWith errors (InvalidValue literals) payload

        ArrayType element ->
            parseArray context errors [] element payload

        TupleType items rest ->
            parseTuple context errors items rest payload

        ObjectType object ->
            if Value.isObject payload.value then
                parseObject context errors object payload

            else
                invalidType errors "object" payload

        RecordType record ->
            if Value.isObject payload.value then
                parseRecord context errors record payload

            else
                invalidType errors "record" payload

        UnionType options ->
            parseUnion context errors options payload

        DiscriminatedUnionType union ->
            if Value.isObject payload.value then
                parseDiscriminated context errors union payload

            else
                invalidType errors "object" payload

        IntersectionType left right ->
            parseIntersection context left right payload

        OptionalType inner ->
            parseOptional context inner payload

        NullableType inner ->
            if Value.isNull payload.value then
                payload

            else
                run context inner payload

        DefaultType inner value ->
            parseDefault context inner (Maybe.withDefault context.undefined value) payload

        CatchType inner value ->
            let
                ( result, heard ) =
                    parsePart context inner payload.value payload
            in
            if List.isEmpty result.issues then
                { heard | value = result.value }

            else
                { heard | value = Maybe.withDefault context.undefined value }

        TransformType change ->
            case change context.undefined payload.value of
                Ok value ->
                    { payload | value = value }

                Err message ->
                    Payload.fail
                        { details = Custom, input = payload.value, errors = [ message ], path = [], resume = Unsaid }
                        { payload | value = context.undefined }

        PipeType from to ->
            parsePipe context from to payload

        LazyType name ->
            case Dict.get name context.definitions of
                Just schema ->
                    run context schema payload

                Nothing ->
                    { payload | events = Thrown ("no definition " ++ name) :: payload.events }



-- ISSUES


failWith : List String -> Details -> Payload -> Payload
failWith errors details payload =
    Payload.fail { details = details, input = payload.value, errors = errors, path = [], resume = Unsaid } payload


invalidType : List String -> String -> Payload -> Payload
invalidType errors expected =
    failWith errors (InvalidType { expected = expected, received = Nothing, format = Nothing })


expect : List String -> String -> (Value -> Bool) -> Payload -> Payload
expect errors name accepts payload =
    if accepts payload.value then
        payload

    else
        invalidType errors name payload



-- PRIMITIVES


isJust : Maybe a -> Bool
isJust maybe =
    maybe /= Nothing


{-| A value that JavaScript cannot convert stays as it is.
-}
coerced : Bool -> (Value -> Maybe Value) -> Payload -> Payload
coerced coerce convert payload =
    if coerce then
        { payload | value = convert payload.value |> Maybe.withDefault payload.value }

    else
        payload


parseNumber : List String -> Payload -> Payload
parseNumber errors payload =
    case Value.number payload.value of
        Nothing ->
            invalidType errors "number" payload

        Just number ->
            if isNaN number || isInfinite number then
                failWith errors
                    (InvalidType { expected = "number", received = Just (String.fromFloat number), format = Nothing })
                    payload

            else
                payload



-- ARRAYS


parseArray : Context -> List String -> List Schema.Check -> Schema -> Payload -> Payload
parseArray context errors checks element payload =
    case Value.items payload.value of
        Nothing ->
            invalidType errors "array" payload

        Just items ->
            case Check.failSize errors checks (List.length items) payload of
                Just failed ->
                    failed

                Nothing ->
                    parseItems context element 0 items ( [], payload ) |> withItems


{-| The output so far, the last item first.
-}
type alias Items =
    ( List Value, Payload )


withItems : Items -> Payload
withItems ( output, payload ) =
    { payload | value = Encode.list identity (List.reverse output) }


storeItem : Int -> Payload -> Items -> Items
storeItem index result ( output, payload ) =
    ( result.value :: output, adopt (Index index) result payload )


adopt : PathKey -> Payload -> Payload -> Payload
adopt key result payload =
    if List.isEmpty result.issues then
        payload

    else
        Payload.adopt key result.issues payload


parseItems : Context -> Schema -> Int -> List Value -> Items -> Items
parseItems context element index items ( output, payload ) =
    case items of
        [] ->
            ( output, payload )

        item :: others ->
            let
                ( result, heard ) =
                    parsePart context element item payload
            in
            parseItems context element (index + 1) others (storeItem index result ( output, heard ))



-- TUPLES


arrayBound : Int -> Bound
arrayBound limit =
    { origin = "array", limit = toFloat limit, inclusive = True, exact = False, note = Nothing }


{-| The first index from which every item may be absent.
-}
optionalStart : (Part -> Bool) -> List Part -> Int
optionalStart omittable items =
    let
        next item ( index, start ) =
            if omittable item then
                ( index + 1, start )

            else
                ( index + 1, index + 1 )
    in
    List.foldl next ( 0, 0 ) items |> Tuple.second


parseTuple : Context -> List String -> List Part -> Maybe Schema -> Payload -> Payload
parseTuple context errors items rest payload =
    case Value.items payload.value of
        Nothing ->
            invalidType errors "tuple" payload

        Just input ->
            let
                length =
                    List.length input

                optinStart =
                    optionalStart (\item -> item.optin /= Required) items
            in
            if rest == Nothing && length < optinStart then
                failWith errors (TooSmall (arrayBound optinStart)) { payload | value = Encode.list identity [] }
                    |> withInput payload.value

            else
                parseTupleItems context items rest input length <|
                    if rest == Nothing && length > List.length items then
                        failWith errors (TooBig (arrayBound (List.length items))) payload

                    else
                        payload


{-| The latest issue is about the input, not about the output that replaced it.
-}
withInput : Value -> Payload -> Payload
withInput input payload =
    case payload.issues of
        issue :: others ->
            { payload | issues = { issue | input = input } :: others }

        [] ->
            payload


parseTupleItems : Context -> List Part -> Maybe Schema -> List Value -> Int -> Payload -> Payload
parseTupleItems context items rest input length payload =
    let
        padded =
            input ++ List.repeat (List.length items - length) context.undefined

        parseItem ( item, value ) ( results, heard ) =
            parsePart context item.schema value heard |> Tuple.mapFirst (\result -> ( item, result ) :: results)

        ( reversed, heardItems ) =
            List.foldl parseItem ( [], payload ) (List.map2 Tuple.pair items padded)

        -- Zod adds the issues of the rest before those of the items.
        ( restOutput, withRest ) =
            case rest of
                Just schema ->
                    parseItems context schema (List.length items) (List.drop (List.length items) input) ( [], heardItems )

                Nothing ->
                    ( [], heardItems )

        ( output, stored ) =
            storeResults length (optionalStart .isOptionalOut items) 0 (List.reverse reversed) ( [], withRest )
    in
    withItems ( restOutput ++ trimTail context length items output, stored )


{-| Zod's `handleTupleResults`: an absent optional tail is cut off instead of filled.
-}
storeResults : Int -> Int -> Int -> List ( Part, Payload ) -> Items -> Items
storeResults length optoutStart index results items =
    case results of
        [] ->
            items

        ( item, result ) :: others ->
            if
                (index >= length && index >= optoutStart)
                    && (item.optin == Optional || not (List.isEmpty result.issues))
            then
                items

            else
                storeResults length optoutStart (index + 1) others (storeItem index result items)


trimTail : Context -> Int -> List Part -> List Value -> List Value
trimTail context length items output =
    case output of
        last :: others ->
            let
                index =
                    List.length others

                isOmittable =
                    List.drop index items |> List.head |> Maybe.map .isOptionalOut |> Maybe.withDefault False
            in
            if index >= length && isOmittable && Value.isUndefined context.undefined last then
                trimTail context length items others

            else
                output

        [] ->
            []



-- OBJECTS


{-| The output so far, the last field first.
-}
type alias Fields =
    ( List ( String, Value ), Payload )


withFields : Fields -> Payload
withFields ( output, payload ) =
    { payload | value = Encode.object (List.reverse output) }


parseObject : Context -> List String -> { fields : List ( String, Part ), keys : Set.Set String, catchall : Maybe Part } -> Payload -> Payload
parseObject context errors { fields, keys, catchall } payload =
    let
        input =
            payload.value

        parseField ( key, part ) state =
            if key == "__proto__" then
                state

            else
                parseProperty context input key part state

        known =
            List.foldl parseField ( [], payload ) fields
    in
    case catchall of
        Nothing ->
            withFields known

        Just part ->
            let
                unknown =
                    Value.pairs input |> List.map Tuple.first |> List.filter (\key -> not (Set.member key keys))
            in
            if isNever part.schema then
                withFields known |> rejectKeys errors input unknown

            else
                List.foldl (\key -> parseField ( key, part )) known unknown |> withFields


isNever : Schema -> Bool
isNever (Schema { kind }) =
    case kind of
        NeverType ->
            True

        _ ->
            False


rejectKeys : List String -> Value -> List String -> Payload -> Payload
rejectKeys errors input keys payload =
    if List.isEmpty keys then
        payload

    else
        Payload.fail
            { details = UnrecognizedKeys keys, input = input, errors = errors, path = [], resume = Resumes }
            payload


{-| Zod's `handlePropertyResult`, with the parsing before it.
-}
parseProperty : Context -> Value -> String -> Part -> Fields -> Fields
parseProperty context input key { schema, optin, isOptionalOut } ( output, payload ) =
    let
        property =
            Value.lookup key input

        ( result, heard ) =
            parsePart context schema (Maybe.withDefault context.undefined property) payload

        isPresent =
            isJust property

        failed =
            not (List.isEmpty result.issues)
    in
    if not isPresent && isOptionalOut && (optin == Optional || (failed && optin /= Required)) then
        ( output, heard )

    else if not isPresent && optin == Required then
        ( output
        , if failed then
            adopt (Name key) result heard

          else
            Payload.fail (missing context key) heard
        )

    else if isPresent || (optin == Defaulted && not isOptionalOut) || not (Value.isUndefined context.undefined result.value) then
        ( ( key, result.value ) :: output, adopt (Name key) result heard )

    else
        ( output, adopt (Name key) result heard )


missing : Context -> String -> Issue
missing context key =
    { details = InvalidType { expected = "nonoptional", received = Nothing, format = Nothing }
    , input = context.undefined
    , errors = []
    , path = [ Name key ]
    , resume = Unsaid
    }



-- RECORDS


numericKey : Regex
numericKey =
    Regex.fromString "^-?\\d+(?:\\.\\d+)?$" |> Maybe.withDefault Regex.never


type alias Record =
    { key : Schema, value : Schema, keys : Maybe LiteralSet }


parseRecord : Context -> List String -> Record -> Payload -> Payload
parseRecord context errors record payload =
    let
        input =
            payload.value

        names =
            Value.pairs input |> List.map Tuple.first
    in
    case record.keys of
        Just keys ->
            let
                listed =
                    List.filterMap listedKey keys.members

                known =
                    List.map .name listed |> Set.fromList
            in
            List.foldl (parseListed context errors record input) ( [], payload ) listed
                |> withFields
                |> rejectKeys errors input (List.filter (\name -> not (Set.member name known)) names)

        Nothing ->
            List.foldl (parseEntry context errors record input) ( [], payload ) names |> withFields


type alias RecordKey =
    { name : String, path : PathKey, value : Value }


listedKey : Literal -> Maybe RecordKey
listedKey literal =
    case literal of
        TextLiteral name ->
            Just { name = name, path = Name name, value = Encode.string name }

        NumberLiteral number ->
            Just { name = Literal.toText literal, path = Index (truncate number), value = Encode.float number }

        _ ->
            Nothing


{-| The key schema lists its keys, so each must be there and no other may.
-}
parseListed : Context -> List String -> Record -> Value -> RecordKey -> Fields -> Fields
parseListed context errors record input key (( output, payload ) as state) =
    if key.name == "__proto__" then
        state

    else
        let
            ( result, heard ) =
                parsePart context record.key key.value payload
        in
        storeEntry context errors record input key result ( output, heard )


parseEntry : Context -> List String -> Record -> Value -> String -> Fields -> Fields
parseEntry context errors record input name (( output, payload ) as state) =
    if name == "__proto__" then
        state

    else
        let
            key =
                { name = name, path = Name name, value = Encode.string name }

            ( result, heard ) =
                parsePart context record.key key.value payload
        in
        if Regex.contains numericKey name && not (List.isEmpty result.issues) then
            let
                number =
                    String.toFloat name |> Maybe.withDefault 0

                ( retry, heardAgain ) =
                    parsePart context record.key (Encode.float number) heard
            in
            if List.isEmpty retry.issues then
                storeEntry context errors record input key retry ( output, heardAgain )

            else
                storeEntry context errors record input key result ( output, heardAgain )

        else
            storeEntry context errors record input key result ( output, heard )


{-| Parses the value of the key and stores it under the key that the key schema gave.
-}
storeEntry : Context -> List String -> Record -> Value -> RecordKey -> Payload -> Fields -> Fields
storeEntry context errors record input key keyResult ( output, payload ) =
    if not (List.isEmpty keyResult.issues) then
        ( output
        , Payload.fail
            { details = InvalidKey (Payload.finish context.undefined keyResult)
            , input = key.value
            , errors = errors
            , path = [ key.path ]
            , resume = Unsaid
            }
            payload
        )

    else
        case Value.toText context.undefined keyResult.value of
            Just "__proto__" ->
                ( output, payload )

            Just name ->
                let
                    ( result, heard ) =
                        parsePart context record.value (Value.get context.undefined key.name input) payload
                in
                ( ( name, result.value ) :: output, adopt key.path result heard )

            Nothing ->
                ( output, { payload | events = Thrown "Cannot convert object to primitive value" :: payload.events } )



-- UNIONS


parseUnion : Context -> List String -> List Schema -> Payload -> Payload
parseUnion context errors options payload =
    case options of
        [ only ] ->
            run context only payload

        _ ->
            tryOptions context errors options [] payload


{-| `results` has the result of the latest option first.
-}
tryOptions : Context -> List String -> List Schema -> List Payload -> Payload -> Payload
tryOptions context errors options results payload =
    case options of
        [] ->
            case List.filter (Payload.isAborted >> not) results of
                -- An option that only failed checks which do not abort still gives the result.
                [ usable ] ->
                    { usable | events = payload.events }

                _ ->
                    failWith errors (InvalidUnion (List.reverse results |> List.map (Payload.finish context.undefined))) payload

        option :: others ->
            let
                ( result, heard ) =
                    parsePart context option payload.value payload
            in
            if List.isEmpty result.issues then
                { result | events = heard.events }

            else
                tryOptions context errors others (result :: results) heard


parseDiscriminated :
    Context
    -> List String
    ->
        { union
            | discriminator : String
            , byValue : Result String { claimed : List Literal, options : Dict.Dict Literal.Key (Maybe Schema) }
        }
    -> Payload
    -> Payload
parseDiscriminated context errors { discriminator, byValue } payload =
    case byValue of
        Err error ->
            { payload | events = Thrown error :: payload.events }

        Ok { claimed, options } ->
            let
                option =
                    Value.get context.undefined discriminator payload.value
                        |> Literal.read context.undefined
                        |> Maybe.andThen (\literal -> Dict.get (Literal.key literal) options)
                        |> Maybe.andThen identity
            in
            case option of
                Just schema ->
                    run context schema payload

                Nothing ->
                    Payload.fail
                        { details = NoMatchingDiscriminator discriminator claimed
                        , input = payload.value
                        , errors = errors
                        , path = [ Name discriminator ]
                        , resume = Unsaid
                        }
                        payload



-- INTERSECTIONS


parseIntersection : Context -> Schema -> Schema -> Payload -> Payload
parseIntersection context left right payload =
    let
        ( leftResult, heardLeft ) =
            parsePart context left payload.value payload

        ( rightResult, heard ) =
            parsePart context right payload.value heardLeft

        reconciled =
            Merge.reconcileKeys leftResult rightResult heard
    in
    case Merge.values context.undefined leftResult.value rightResult.value of
        Ok value ->
            { reconciled | value = value }

        Err path ->
            if Payload.isAborted reconciled then
                reconciled

            else
                { reconciled
                    | events = Thrown ("Unmergable intersection. Error path: " ++ String.join "." path) :: reconciled.events
                }



-- WRAPPERS


parseOptional : Context -> Part -> Payload -> Payload
parseOptional context inner payload =
    if not (Value.isUndefined context.undefined payload.value) then
        run context inner.schema payload

    else if inner.optin == Defaulted then
        let
            ( result, heard ) =
                parsePart context inner.schema payload.value payload
        in
        if List.isEmpty result.issues then
            { heard | value = result.value }

        else
            heard

    else
        payload


parseDefault : Context -> Schema -> Value -> Payload -> Payload
parseDefault context inner value payload =
    let
        result =
            if Value.isUndefined context.undefined payload.value then
                payload

            else
                run context inner payload
    in
    if Value.isUndefined context.undefined result.value then
        { result | value = value }

    else
        result


parsePipe : Context -> Schema -> Schema -> Payload -> Payload
parsePipe context from to payload =
    let
        left =
            run context from payload

        isAboutKeys issue =
            case issue.details of
                UnrecognizedKeys _ ->
                    True

                _ ->
                    False
    in
    if List.all isAboutKeys left.issues then
        run context to { left | aborted = False }

    else
        { left | aborted = True }
