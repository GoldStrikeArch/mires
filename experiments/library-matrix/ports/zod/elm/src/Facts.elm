module Facts exposing (resolve)

{-| Zod's lazy facts about a schema: whether its key may be absent, and which values it accepts if they are a finite
list. Elm computes them once for the places that read them, when all the definitions are known.
-}

import Dict exposing (Dict)
import Literal exposing (Literal(..), LiteralSet)
import Schema exposing (Definitions, Kind(..), OptIn(..), Part, Schema(..))
import Set exposing (Set)


{-| The definitions, and the names of those that are being read: a recursive read gives the default.
-}
type alias Scope =
    { definitions : Definitions, reading : Set String }


type alias PropValues =
    Dict String LiteralSet


follow : Scope -> a -> (Scope -> Schema -> a) -> String -> a
follow scope default fact name =
    case ( Set.member name scope.reading, Dict.get name scope.definitions ) of
        ( False, Just schema ) ->
            fact { scope | reading = Set.insert name scope.reading } schema

        _ ->
            default


{-| Fills in the facts of all the schemas inside this one.
-}
resolve : Definitions -> Schema -> Schema
resolve definitions (Schema schema) =
    let
        scope =
            { definitions = definitions, reading = Set.empty }

        inside =
            resolve definitions

        part inner =
            { schema = inside inner.schema, optin = optin scope inner.schema, isOptionalOut = isOptionalOut scope inner.schema }

        kind =
            case schema.kind of
                ArrayType element ->
                    ArrayType (inside element)

                TupleType items rest ->
                    TupleType (List.map part items) (Maybe.map inside rest)

                ObjectType object ->
                    ObjectType
                        { object | fields = List.map (Tuple.mapSecond part) object.fields, catchall = Maybe.map part object.catchall }

                RecordType record ->
                    RecordType { key = inside record.key, value = inside record.value, keys = values scope record.key }

                UnionType options ->
                    UnionType (List.map inside options)

                DiscriminatedUnionType union ->
                    let
                        options =
                            List.map inside union.options
                    in
                    DiscriminatedUnionType
                        { union | options = options, byValue = mapOptions scope union.discriminator options }

                IntersectionType left right ->
                    IntersectionType (inside left) (inside right)

                OptionalType inner ->
                    OptionalType (part inner)

                NullableType inner ->
                    NullableType (inside inner)

                DefaultType inner value ->
                    DefaultType (inside inner) value

                CatchType inner value ->
                    CatchType (inside inner) value

                PipeType from to ->
                    PipeType (inside from) (inside to)

                other ->
                    other
    in
    Schema { schema | kind = kind }


optin : Scope -> Schema -> OptIn
optin scope (Schema schema) =
    case schema.kind of
        UnionType options ->
            optinOfAny scope options

        DiscriminatedUnionType { options } ->
            optinOfAny scope options

        OptionalType inner ->
            atLeastOptional (optin scope inner.schema)

        CatchType inner _ ->
            atLeastOptional (optin scope inner)

        NullableType inner ->
            optin scope inner

        DefaultType _ _ ->
            Defaulted

        TransformType _ ->
            Optional

        PipeType from _ ->
            optin scope from

        LazyType name ->
            follow scope Required optin name

        _ ->
            Required


atLeastOptional : OptIn -> OptIn
atLeastOptional inner =
    if inner == Defaulted then
        Defaulted

    else
        Optional


optinOfAny : Scope -> List Schema -> OptIn
optinOfAny scope options =
    let
        answers =
            List.map (optin scope) options
    in
    if List.member Defaulted answers then
        Defaulted

    else if List.member Optional answers then
        Optional

    else
        Required


{-| `optout === "optional"`: the output may lack the key.
-}
isOptionalOut : Scope -> Schema -> Bool
isOptionalOut scope (Schema schema) =
    case schema.kind of
        UnionType options ->
            List.any (isOptionalOut scope) options

        DiscriminatedUnionType { options } ->
            List.any (isOptionalOut scope) options

        OptionalType _ ->
            True

        NullableType inner ->
            isOptionalOut scope inner

        CatchType inner _ ->
            isOptionalOut scope inner

        PipeType _ to ->
            isOptionalOut scope to

        LazyType name ->
            follow scope False isOptionalOut name

        _ ->
            False


values : Scope -> Schema -> Maybe LiteralSet
values scope (Schema schema) =
    let
        with extra inner =
            values scope inner |> Maybe.map (\set -> Literal.fromList (set.members ++ [ extra ]))
    in
    case schema.kind of
        NullType ->
            Just (Literal.fromList [ NullLiteral ])

        UndefinedType ->
            Just (Literal.fromList [ UndefinedLiteral ])

        LiteralType _ set ->
            Just set

        UnionType options ->
            valuesOfAll scope options

        DiscriminatedUnionType { options } ->
            valuesOfAll scope options

        OptionalType inner ->
            with UndefinedLiteral inner.schema

        NullableType inner ->
            with NullLiteral inner

        DefaultType inner _ ->
            values scope inner

        CatchType inner _ ->
            values scope inner

        PipeType from _ ->
            values scope from

        _ ->
            Nothing


valuesOfAll : Scope -> List Schema -> Maybe LiteralSet
valuesOfAll scope options =
    List.foldl (\option -> Maybe.map2 (\new known -> Literal.union known new) (values scope option))
        (Just (Literal.fromList []))
        options


{-| The finite lists of values of an object's fields, or the error that Zod throws.
-}
propValues : Scope -> Schema -> Result String PropValues
propValues scope (Schema schema) =
    case schema.kind of
        ObjectType { fields } ->
            List.filterMap (propValue scope) fields |> Dict.fromList |> Ok

        DiscriminatedUnionType { discriminator, options } ->
            propValuesOfAll scope discriminator options

        PipeType from _ ->
            propValues scope from

        LazyType name ->
            follow scope (Ok Dict.empty) propValues name

        _ ->
            Ok Dict.empty


propValue : Scope -> ( String, Part ) -> Maybe ( String, LiteralSet )
propValue scope ( key, { schema } ) =
    let
        withAbsent set =
            if optin scope schema == Required then
                set

            else
                Literal.union set (Literal.fromList [ UndefinedLiteral ])
    in
    values scope schema |> Maybe.map (\set -> ( key, withAbsent set ))


propValuesOfAll : Scope -> String -> List Schema -> Result String PropValues
propValuesOfAll scope discriminator options =
    let
        merge key set all =
            Dict.insert key (Dict.get key all |> Maybe.map (\known -> Literal.union known set) |> Maybe.withDefault set) all

        add ( index, option ) =
            Result.andThen
                (\state ->
                    propValues scope option
                        |> Result.andThen
                            (\own ->
                                if Dict.isEmpty own then
                                    Err (invalidOption index)

                                else
                                    Ok
                                        { all = Dict.foldl merge state.all own
                                        , omittable = state.omittable + omissions own
                                        }
                            )
                )

        omissions own =
            case Dict.get discriminator own |> Maybe.map (Literal.member UndefinedLiteral) of
                Just True ->
                    1

                _ ->
                    0

        settle { all, omittable } =
            if omittable > 1 then
                Dict.update discriminator (Maybe.map (Literal.remove UndefinedLiteral)) all

            else
                all
    in
    List.foldl add (Ok { all = Dict.empty, omittable = 0 }) (List.indexedMap Tuple.pair options)
        |> Result.map settle


mapOptions : Scope -> String -> List Schema -> Result String { claimed : List Literal, options : Dict Literal.Key (Maybe Schema) }
mapOptions scope discriminator options =
    let
        claim option literal =
            Result.andThen
                (\( order, map ) ->
                    if not (Dict.member (Literal.key literal) map) then
                        Ok ( literal :: order, Dict.insert (Literal.key literal) (Just option) map )

                    else if literal == UndefinedLiteral then
                        Ok ( order, Dict.insert (Literal.key literal) Nothing map )

                    else
                        Err ("Duplicate discriminator value \"" ++ Literal.toText literal ++ "\"")
                )

        add ( index, option ) state =
            case propValues scope option |> Result.map (Dict.get discriminator >> Maybe.map .members) of
                Ok (Just ((_ :: _) as members)) ->
                    List.foldl (claim option) state members

                Ok _ ->
                    state |> Result.andThen (\_ -> Err (invalidOption index))

                Err error ->
                    state |> Result.andThen (\_ -> Err error)

        finish ( order, map ) =
            let
                isClaimed literal =
                    case Dict.get (Literal.key literal) map of
                        Just (Just _) ->
                            True

                        _ ->
                            False
            in
            { claimed = List.filter isClaimed (List.reverse order), options = map }
    in
    List.foldl add (Ok ( [], Dict.empty )) (List.indexedMap Tuple.pair options) |> Result.map finish


invalidOption : Int -> String
invalidOption index =
    "Invalid discriminated union option at index \"" ++ String.fromInt index ++ "\""
