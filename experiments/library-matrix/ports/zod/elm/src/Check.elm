module Check exposing (failSize, run)

{-| Zod's checks: refinements that run on a value after its schema accepted the type. A check is only attached to schemas
whose values it accepts, so a value of another type passes.
-}

import Dict
import Host exposing (Query(..))
import Issue exposing (Details(..), Format(..), Issue, Resume(..))
import Json.Encode as Encode
import Payload exposing (Event(..), Payload)
import Regex exposing (Regex)
import Schema exposing (Bounds, Check(..), Context, Params, Size(..))
import Value exposing (Value)


{-| Zod's `runChecks`. `errors` are the messages of the schema.
-}
run : Context -> List String -> List Check -> Payload -> Payload
run context errors checks payload =
    List.foldl (runNext context errors) ( Payload.isAborted payload, payload ) checks |> Tuple.second


runNext : Context -> List String -> Check -> ( Bool, Payload ) -> ( Bool, Payload )
runNext context errors check ( aborted, payload ) =
    if skips context check aborted payload then
        ( aborted, payload )

    else
        let
            checked =
                apply context check { payload | issues = [] }

            raised =
                List.map (attachSchema errors) checked.issues
        in
        ( aborted || List.any (\issue -> issue.resume /= Resumes) raised, { checked | issues = raised ++ payload.issues } )


attachSchema : List String -> Issue -> Issue
attachSchema errors issue =
    { issue | errors = issue.errors ++ errors }


{-| The length checks run even after an issue, on any value that has a length.
-}
skips : Context -> Check -> Bool -> Payload -> Bool
skips context check aborted payload =
    case check of
        Length _ _ _ ->
            Payload.isExplicitlyAborted payload || measure context payload.value == Nothing

        _ ->
            aborted


{-| Zod's `capSize`: an oversized array fails its size check before any element is parsed.
-}
failSize : List String -> List Check -> Int -> Payload -> Maybe Payload
failSize errors checks length payload =
    case checks of
        (Length size limit params) :: others ->
            if size /= MinLength && toFloat length > limit then
                let
                    issue =
                        raise params payload.value (TooBig (sizeBound "array" size limit))
                in
                Just (Payload.fail (attachSchema errors { issue | resume = Stops }) payload)

            else
                failSize errors others length payload

        _ ->
            Nothing


raise : Params -> Value -> Details -> Issue
raise params input details =
    { details = details
    , input = input
    , errors = params.errors
    , path = []
    , resume =
        if params.abort then
            Stops

        else
            Resumes
    }


apply : Context -> Check -> Payload -> Payload
apply context check payload =
    let
        expect params details passes =
            if passes then
                payload

            else
                Payload.fail (raise params payload.value details) payload

        onText test =
            Value.text payload.value |> Maybe.map test |> Maybe.withDefault payload

        onNumber test =
            Value.number payload.value |> Maybe.map test |> Maybe.withDefault payload
    in
    case check of
        LessThan bounds params ->
            onNumber
                (\number ->
                    expect params (TooBig (numberBound bounds)) (number < bounds.limit || (bounds.inclusive && number == bounds.limit))
                )

        GreaterThan bounds params ->
            onNumber
                (\number ->
                    expect params (TooSmall (numberBound bounds)) (number > bounds.limit || (bounds.inclusive && number == bounds.limit))
                )

        MultipleOf divisor params ->
            onNumber (\number -> expect params (NotMultipleOf divisor) (isMultipleOf number divisor))

        SafeInteger params ->
            onNumber (safeInteger params payload)

        Length size limit params ->
            measure context payload.value |> Maybe.map (checkLength context size limit params payload) |> Maybe.withDefault payload

        NamedFormat { format, label } pattern params ->
            onText
                (Regex.contains pattern.regex
                    >> expect params (InvalidFormat (Named { format = format, label = label, pattern = Just pattern.shown }))
                )

        UrlFormat params ->
            onText (checkUrl context params payload)

        RegexFormat pattern params ->
            onText (Regex.contains pattern.regex >> expect params (InvalidFormat (Issue.Regex pattern.shown)))

        HostRegex source flags params ->
            onText
                (\text ->
                    let
                        query =
                            Matches source flags text
                    in
                    case Host.lookup query context.answers of
                        Just ( passes, shown ) ->
                            expect params (InvalidFormat (Issue.Regex shown)) passes

                        Nothing ->
                            { payload | events = Asked query :: payload.events }
                )

        Schema.Includes part params ->
            onText (String.contains part >> expect params (InvalidFormat (Issue.Includes part)))

        Schema.StartsWith start params ->
            onText (String.startsWith start >> expect params (InvalidFormat (Issue.StartsWith start)))

        Schema.EndsWith end params ->
            onText (String.endsWith end >> expect params (InvalidFormat (Issue.EndsWith end)))

        Overwrite change ->
            onText (\text -> { payload | value = Encode.string (change text) })

        Refine holds path params ->
            if holds context.undefined payload.value then
                payload

            else
                let
                    issue =
                        raise params payload.value Custom
                in
                Payload.fail { issue | path = path } payload

        SuperRefine refinement ->
            let
                add ( key, message ) =
                    Payload.fail
                        { details = Custom, input = payload.value, errors = [ message ], path = [ key ], resume = Resumes }
            in
            List.foldl add payload (refinement context.undefined payload.value)


numberBound : Bounds -> Issue.Bound
numberBound { limit, inclusive } =
    { origin = "number", limit = limit, inclusive = inclusive, exact = False, note = Nothing }


sizeBound : String -> Size -> Float -> Issue.Bound
sizeBound origin size limit =
    { origin = origin, limit = limit, inclusive = True, exact = size == ExactLength, note = Nothing }


isMultipleOf : Float -> Float -> Bool
isMultipleOf value step =
    if step == 0 || isNaN value || isNaN step || isInfinite value || isInfinite step then
        False

    else
        let
            ratio =
                value / step
        in
        if isNaN ratio || isInfinite ratio then
            False

        else
            let
                rounded =
                    toFloat (round ratio)

                tolerance =
                    4 * 2.220446049250313e-16 * max (abs ratio) 1
            in
            abs (ratio - rounded) < tolerance


safeInteger : Params -> Payload -> Float -> Payload
safeInteger params payload number =
    let
        limit =
            9007199254740991

        bound value =
            { origin = "int"
            , limit = value
            , inclusive = True
            , exact = False
            , note = Just "Integers must be within the safe integer range."
            }

        issue =
            raise params payload.value
    in
    if isInfinite number || toFloat (floor number) /= number then
        let
            notInteger =
                issue (InvalidType { expected = "int", received = Nothing, format = Just "safeint" })
        in
        Payload.fail { notInteger | resume = Stops } payload

    else if number > limit then
        Payload.fail (issue (TooBig (bound limit))) payload

    else if number < -limit then
        Payload.fail (issue (TooSmall (bound -limit))) payload

    else
        payload


type Measured
    = TextLength String
      -- `length` of another value, which need not be a number.
    | OtherLength Value


measure : Context -> Value -> Maybe Measured
measure context value =
    case Value.text value of
        Just text ->
            Just (TextLength text)

        Nothing ->
            case Value.lookup "length" value of
                Just length ->
                    if Value.isUndefined context.undefined length then
                        Nothing

                    else
                        Just (OtherLength length)

                Nothing ->
                    Nothing


checkLength : Context -> Size -> Float -> Params -> Payload -> Measured -> Payload
checkLength context size limit params payload measured =
    case measured of
        TextLength text ->
            compareLength size limit params "string" True payload (toFloat (textLength size limit text))

        OtherLength length ->
            let
                origin =
                    if Value.isArray payload.value then
                        "array"

                    else
                        "unknown"
            in
            case Value.toNumber context.undefined length of
                Just number ->
                    compareLength size limit params origin (Value.number length /= Nothing) payload number

                Nothing ->
                    { payload | events = Thrown "Cannot convert object to primitive value" :: payload.events }


{-| The length can be NaN, which is neither big nor small. The build minifies comparisons as if that could not happen, so
NaN has a branch of its own.
-}
compareLength : Size -> Float -> Params -> String -> Bool -> Payload -> Float -> Payload
compareLength size limit params origin isNumber payload length =
    let
        failWith details =
            Payload.fail (raise params payload.value (details (sizeBound origin size limit))) payload
    in
    if isNaN length then
        failWith
            (if size == MaxLength then
                TooBig

             else
                TooSmall
            )

    else if length > limit && size /= MinLength then
        failWith TooBig

    else if (length < limit && size /= MaxLength) || (size == ExactLength && not isNumber) then
        failWith TooSmall

    else
        payload


{-| The UTF-16 units, or the code points where they can make a difference.
-}
textLength : Size -> Float -> String -> Int
textLength size limit text =
    let
        units =
            toFloat (String.length text)

        mustCount =
            case size of
                MaxLength ->
                    units > limit

                MinLength ->
                    units >= limit && units < limit * 2

                ExactLength ->
                    units >= limit && units <= limit * 2
    in
    if mustCount then
        String.length text - List.length (Regex.find surrogatePairs text)

    else
        String.length text


surrogatePairs : Regex
surrogatePairs =
    Regex.fromString "[\\uD800-\\uDBFF][\\uDC00-\\uDFFF]" |> Maybe.withDefault Regex.never


lineBreaks : Regex
lineBreaks =
    Regex.fromString "[\\t\\n\\r]" |> Maybe.withDefault Regex.never


{-| A text the host has not been asked about counts as a URL until it has answered: see `Main`.
-}
checkUrl : Context -> Params -> Payload -> String -> Payload
checkUrl context params payload text =
    let
        trimmed =
            String.trim text

        accepted =
            { payload | value = Encode.string (Regex.replace lineBreaks (\_ -> "") trimmed) }
    in
    case Dict.get trimmed context.answers.urls of
        Just True ->
            accepted

        Just False ->
            Payload.fail
                (raise params payload.value (InvalidFormat (Named { format = "url", label = "URL", pattern = Nothing })))
                payload

        Nothing ->
            { accepted | events = Asked (Url trimmed) :: payload.events }
