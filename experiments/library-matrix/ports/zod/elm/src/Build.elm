module Build exposing (definitions, schema)

{-| Builds the described schema, as libraries/zod/program.mjs does with Zod's combinators.
-}

import Dict exposing (Dict)
import Functions
import Issue exposing (PathKey(..))
import Json.Decode as Decode exposing (Decoder)
import Json.Encode as Encode
import Literal exposing (Literal(..))
import Pattern
import Schema exposing (Check(..), Kind(..), OptIn(..), Params, Part, Schema(..), Size(..))
import Set


definitions : Decoder (Dict String Schema)
definitions =
    Decode.dict schema


schema : Decoder Schema
schema =
    Decode.field "type" Decode.string |> Decode.andThen ofType


optionalField : String -> a -> Decoder a -> Decoder a
optionalField key default decoder =
    Decode.maybe (Decode.field key Decode.value)
        |> Decode.andThen
            (\present ->
                if present == Nothing then
                    Decode.succeed default

                else
                    Decode.field key decoder
            )


params : Decoder Params
params =
    Decode.map2 Params
        (optionalField "message" [] (Decode.map List.singleton Decode.string))
        (optionalField "abort" False Decode.bool)


make : Kind -> List String -> List Check -> Schema
make kind errors checks =
    Schema { kind = kind, errors = errors, checks = checks }


{-| A schema that takes a message.
-}
described : Decoder Kind -> Decoder Schema
described kind =
    Decode.map3 make kind (Decode.map .errors params) checkList


{-| A schema that takes none.
-}
plain : Decoder Kind -> Decoder Schema
plain kind =
    Decode.map3 make kind (Decode.succeed []) checkList


{-| A schema that is a check too: its own check runs before the others.
-}
format : Kind -> (Params -> Check) -> Decoder Schema
format kind own =
    Decode.map2 (\given checks -> make kind given.errors (own given :: checks)) params checkList


checkList : Decoder (List Check)
checkList =
    optionalField "checks" [] (Decode.list check)


child : String -> Decoder Schema
child key =
    Decode.field key (Decode.lazy (\_ -> schema))


children : String -> Decoder (List Schema)
children key =
    Decode.field key (Decode.list (Decode.lazy (\_ -> schema)))


{-| `Facts.resolve` replaces these facts.
-}
part : Schema -> Part
part inner =
    { schema = inner, optin = Required, isOptionalOut = False }


ofType : String -> Decoder Schema
ofType name =
    let
        coercible kind =
            described (Decode.map (\coerce -> kind { coerce = coerce }) (optionalField "coerce" False Decode.bool))

        value =
            Decode.maybe (Decode.field "value" Decode.value)
    in
    case name of
        "string" ->
            coercible StringType

        "number" ->
            coercible NumberType

        "boolean" ->
            coercible BooleanType

        "int" ->
            format (NumberType { coerce = False }) SafeInteger

        "email" ->
            format (StringType { coerce = False }) (NamedFormat { format = "email", label = "email address" } Pattern.email)

        "url" ->
            format (StringType { coerce = False }) UrlFormat

        "uuid" ->
            format (StringType { coerce = False }) (NamedFormat { format = "uuid", label = "UUID" } Pattern.uuid)

        "null" ->
            described (Decode.succeed NullType)

        "undefined" ->
            described (Decode.succeed UndefinedType)

        "any" ->
            plain (Decode.succeed AnyType)

        "unknown" ->
            plain (Decode.succeed AnyType)

        "never" ->
            described (Decode.succeed NeverType)

        "literal" ->
            described (Decode.map literalType (Decode.field "values" (Decode.list literal)))

        "enum" ->
            described (Decode.map enumType (Decode.field "values" (Decode.list Decode.string)))

        "array" ->
            described (Decode.map ArrayType (child "element"))

        "tuple" ->
            described
                (Decode.map2 (\items rest -> TupleType (List.map part items) rest)
                    (children "items")
                    (optionalField "rest" Nothing (Decode.lazy (\_ -> Decode.map Just schema)))
                )

        "object" ->
            described (Decode.map2 objectType (Decode.field "shape" shape) catchall)

        "record" ->
            described (Decode.map2 (\key item -> RecordType { key = key, value = item, keys = Nothing }) (child "key") (child "value"))

        "union" ->
            described (Decode.map UnionType (children "options"))

        "discriminatedUnion" ->
            described
                (Decode.map2 Tuple.pair (Decode.field "discriminator" Decode.string) (children "options")
                    |> Decode.andThen discriminatedUnion
                )

        "intersection" ->
            plain (Decode.map2 IntersectionType (child "left") (child "right"))

        "optional" ->
            plain (Decode.map (part >> OptionalType) (child "inner"))

        "nullable" ->
            plain (Decode.map NullableType (child "inner"))

        "default" ->
            plain (Decode.map2 DefaultType (child "inner") value)

        "catch" ->
            plain (Decode.map2 CatchType (child "inner") value)

        "transform" ->
            plain (Decode.map TransformType (named Functions.transforms))

        "pipe" ->
            plain (Decode.map2 PipeType (child "in") (child "out"))

        "ref" ->
            plain (Decode.map LazyType (Decode.field "name" Decode.string))

        _ ->
            Decode.fail ("unknown schema type " ++ name)


named : Dict String a -> Decoder a
named functions =
    let
        find name =
            case Dict.get name functions of
                Just function ->
                    Decode.succeed function

                Nothing ->
                    Decode.fail ("unknown function " ++ name)
    in
    Decode.field "name" Decode.string |> Decode.andThen find


shape : Decoder (List ( String, Schema ))
shape =
    Decode.keyValuePairs (Decode.lazy (\_ -> schema))


catchall : Decoder (Maybe Schema)
catchall =
    let
        ofMode mode =
            case mode of
                "strict" ->
                    Just (make NeverType [] [])

                "loose" ->
                    Just (make AnyType [] [])

                _ ->
                    Nothing
    in
    optionalField "mode" "strip" Decode.string
        |> Decode.andThen (\mode -> optionalField "catchall" (ofMode mode) (Decode.lazy (\_ -> Decode.map Just schema)))


objectType : List ( String, Schema ) -> Maybe Schema -> Kind
objectType fields rest =
    ObjectType
        { fields = List.map (Tuple.mapSecond part) fields
        , keys = List.map Tuple.first fields |> Set.fromList
        , catchall = Maybe.map part rest
        }


discriminatedUnion : ( String, List Schema ) -> Decoder Kind
discriminatedUnion ( discriminator, options ) =
    let
        lacksKey (Schema { kind }) =
            case kind of
                ObjectType { keys } ->
                    not (Set.member discriminator keys)

                _ ->
                    False
    in
    if List.any lacksKey options then
        Decode.fail "Invalid discriminated union option"

    else
        Decode.succeed (DiscriminatedUnionType { discriminator = discriminator, options = options, byValue = Err "unresolved" })


literal : Decoder Literal
literal =
    Decode.oneOf
        [ Decode.map TextLiteral Decode.string
        , Decode.map NumberLiteral Decode.float
        , Decode.map BooleanLiteral Decode.bool
        , Decode.null NullLiteral
        ]


literalType : List Literal -> Kind
literalType literals =
    LiteralType literals (Literal.fromList literals)


{-| `z.enum` makes an object from the list, whose order puts integer names first.
-}
enumType : List String -> Kind
enumType names =
    Encode.object (List.map (\name -> ( name, Encode.string name )) names)
        |> Decode.decodeValue (Decode.keyValuePairs Decode.string)
        |> Result.withDefault []
        |> List.map (Tuple.second >> TextLiteral)
        |> literalType



-- CHECKS


check : Decoder Check
check =
    Decode.field "check" Decode.string |> Decode.andThen ofCheck


ofCheck : String -> Decoder Check
ofCheck name =
    let
        withNumber toCheck =
            Decode.map2 toCheck (Decode.field "value" Decode.float) params

        withText toCheck =
            Decode.map2 toCheck (Decode.field "value" Decode.string) params

        bounded toCheck inclusive =
            withNumber (\limit -> toCheck { limit = limit, inclusive = inclusive })
    in
    case name of
        "minLength" ->
            withNumber (Length MinLength)

        "maxLength" ->
            withNumber (Length MaxLength)

        "length" ->
            withNumber (Length ExactLength)

        "regex" ->
            Decode.map3 Pattern.custom
                (Decode.field "pattern" Decode.string)
                (optionalField "flags" "" Decode.string)
                params

        "startsWith" ->
            withText StartsWith

        "endsWith" ->
            withText EndsWith

        "includes" ->
            withText Includes

        "trim" ->
            Decode.succeed (Overwrite String.trim)

        "toLowerCase" ->
            Decode.succeed (Overwrite String.toLower)

        "gt" ->
            bounded GreaterThan False

        "gte" ->
            bounded GreaterThan True

        "lt" ->
            bounded LessThan False

        "lte" ->
            bounded LessThan True

        "multipleOf" ->
            withNumber MultipleOf

        "refine" ->
            Decode.map3 Refine (named Functions.refinements) (optionalField "path" [] (Decode.list pathKey)) params

        "superRefine" ->
            Decode.map SuperRefine (named Functions.superRefinements)

        _ ->
            Decode.fail ("unknown check " ++ name)


pathKey : Decoder PathKey
pathKey =
    Decode.oneOf [ Decode.map Index Decode.int, Decode.map Name Decode.string ]
