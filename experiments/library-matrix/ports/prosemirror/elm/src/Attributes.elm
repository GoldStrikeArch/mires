module Attributes exposing (check, compute, defaults, fromSpecs, hasRequired)

{-| The attributes that a node or mark type declares.
-}

import Array
import Arrays
import Error exposing (Error(..))
import Model exposing (Attribute)
import Named exposing (Named)
import Spec exposing (AttributeSpec)
import Value exposing (Attrs, Value(..))


fromSpecs : Named AttributeSpec -> Named Attribute
fromSpecs =
    Named.map (\_ spec -> { default = spec.default, validate = spec.validate })


hasRequired : Named Attribute -> Bool
hasRequired attributes =
    Named.foldl (\_ attribute found -> found || attribute.default == Nothing) False attributes


{-| The values that all nodes without attributes of their own share, unless an attribute is required.
-}
defaults : Named Attribute -> Maybe Attrs
defaults attributes =
    Named.foldl (\name attribute -> Maybe.map2 (Named.set name) attribute.default) (Just Named.empty) attributes


validate : String -> String -> Attribute -> Value -> Result Error ()
validate owner name attribute value =
    let
        found =
            Value.typeName value
    in
    if Array.isEmpty attribute.validate || Arrays.member found attribute.validate then
        Ok ()

    else
        Err
            (ValidationError
                ("Expected value of type "
                    ++ String.join "," (Array.toList attribute.validate)
                    ++ " for attribute "
                    ++ name
                    ++ " on type "
                    ++ owner
                    ++ ", got "
                    ++ found
                )
            )


{-| Fills in the defaults. Without any given values every attribute is null, which only a validation
can reject.
-}
compute : String -> Named Attribute -> Maybe Attrs -> Result Error Attrs
compute owner attributes given =
    let
        lookUp name =
            case given of
                Nothing ->
                    Just Null

                Just values ->
                    Named.get name values

        valueOf name attribute =
            case ( lookUp name, attribute.default ) of
                ( Just value, _ ) ->
                    Result.map (always value) (validate owner name attribute value)

                ( Nothing, Just default ) ->
                    Ok default

                ( Nothing, Nothing ) ->
                    Err (RangeError ("No value supplied for attribute " ++ name))

        add name attribute =
            Result.andThen (\values -> Result.map (\value -> Named.set name value values) (valueOf name attribute))
    in
    Named.foldl add (Ok Named.empty) attributes


{-| Looks for undeclared attributes and for values of the wrong type.
-}
check : String -> String -> Named Attribute -> Attrs -> Result Error ()
check kind owner attributes values =
    let
        checkName name _ =
            Result.andThen
                (\_ ->
                    if Named.member name attributes then
                        Ok ()

                    else
                        Err (RangeError ("Unsupported attribute " ++ name ++ " for " ++ kind ++ " of type " ++ owner))
                )

        checkValue name attribute =
            Result.andThen (\_ -> validate owner name attribute (Maybe.withDefault Null (Named.get name values)))
    in
    Named.foldl checkValue (Named.foldl checkName (Ok ()) values) attributes
