module Issue exposing (Bound, Details(..), Format(..), Issue, PathKey(..), Resume(..), ZodIssue(..), finish, prefix)

{-| Issues, and Zod's English messages for them.
-}

import Literal exposing (Literal(..))
import Value exposing (Value)


type PathKey
    = Index Int
    | Name String


type alias Bound =
    { origin : String, limit : Float, inclusive : Bool, exact : Bool, note : Maybe String }


type Format
    = Named { format : String, label : String, pattern : Maybe String }
    | Regex String
    | Includes String
    | StartsWith String
    | EndsWith String


type Details
    = InvalidType { expected : String, received : Maybe String, format : Maybe String }
    | InvalidValue (List Literal)
    | TooBig Bound
    | TooSmall Bound
    | InvalidFormat Format
    | NotMultipleOf Float
    | UnrecognizedKeys (List String)
    | InvalidKey (List ZodIssue)
    | InvalidUnion (List (List ZodIssue))
    | NoMatchingDiscriminator String (List Literal)
    | Custom


{-| Zod's `continue`. An unsaid one aborts too, but only `Stops` stops the length checks.
-}
type Resume
    = Unsaid
    | Resumes
    | Stops


{-| An issue on its way out of the parsers. `errors` are the messages the user gave, the most specific one first.
-}
type alias Issue =
    { details : Details, input : Value, errors : List String, path : List PathKey, resume : Resume }


{-| An issue as `safeParse` reports it.
-}
type ZodIssue
    = ZodIssue { details : Details, path : List PathKey, message : String }


prefix : PathKey -> Issue -> Issue
prefix key issue =
    { issue | path = key :: issue.path }


{-| Zod's `finalizeIssue`.
-}
finish : Value -> Issue -> ZodIssue
finish undefined issue =
    ZodIssue
        { details = issue.details
        , path = issue.path
        , message =
            case issue.errors of
                error :: _ ->
                    error

                [] ->
                    english undefined issue.input issue.details
        }


english : Value -> Value -> Details -> String
english undefined input details =
    case details of
        InvalidType { expected } ->
            "Invalid input: expected " ++ expected ++ ", received " ++ Value.typeName undefined input

        InvalidValue [ literal ] ->
            "Invalid input: expected " ++ quoted literal

        InvalidValue literals ->
            "Invalid option: expected one of " ++ String.join "|" (List.map quoted literals)

        TooBig bound ->
            "Too big: expected " ++ size "<" bound

        TooSmall bound ->
            "Too small: expected " ++ size ">" bound

        InvalidFormat (Named { label }) ->
            "Invalid " ++ label

        InvalidFormat (Regex pattern) ->
            "Invalid string: must match pattern " ++ pattern

        InvalidFormat (Includes part) ->
            "Invalid string: must include \"" ++ part ++ "\""

        InvalidFormat (StartsWith start) ->
            "Invalid string: must start with \"" ++ start ++ "\""

        InvalidFormat (EndsWith end) ->
            "Invalid string: must end with \"" ++ end ++ "\""

        NotMultipleOf divisor ->
            "Invalid number: must be a multiple of " ++ String.fromFloat divisor

        UnrecognizedKeys [ key ] ->
            "Unrecognized key: \"" ++ key ++ "\""

        UnrecognizedKeys keys ->
            "Unrecognized keys: " ++ String.join ", " (List.map (\key -> "\"" ++ key ++ "\"") keys)

        InvalidKey _ ->
            "Invalid key in record"

        InvalidUnion _ ->
            "Invalid input"

        NoMatchingDiscriminator _ [] ->
            "Invalid input"

        NoMatchingDiscriminator _ options ->
            "Invalid discriminator value. Expected "
                ++ String.join " | " (List.map (\option -> "'" ++ Literal.toText option ++ "'") options)

        Custom ->
            "Invalid input"


{-| Zod's `stringifyPrimitive`.
-}
quoted : Literal -> String
quoted literal =
    case literal of
        TextLiteral string ->
            "\"" ++ string ++ "\""

        _ ->
            Literal.toText literal


size : String -> Bound -> String
size sign bound =
    let
        amount =
            if bound.exact then
                "exactly " ++ String.fromFloat bound.limit

            else if bound.inclusive then
                sign ++ "=" ++ String.fromFloat bound.limit

            else
                sign ++ String.fromFloat bound.limit
    in
    case bound.origin of
        "string" ->
            "string to have " ++ amount ++ " characters"

        "array" ->
            "array to have " ++ amount ++ " items"

        origin ->
            origin ++ " to be " ++ amount
