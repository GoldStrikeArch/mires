module Schema exposing (Bounds, Check(..), Context, Definitions, Kind(..), OptIn(..), Part, Params, Pattern, Schema(..), Size(..))

import Dict exposing (Dict)
import Host exposing (Answers)
import Issue exposing (PathKey)
import Literal exposing (Literal, LiteralSet)
import Regex exposing (Regex)
import Set exposing (Set)
import Value exposing (Value)


{-| What the user passed to a schema or a check: a message or none, and whether an issue aborts.
-}
type alias Params =
    { errors : List String, abort : Bool }


type Schema
    = Schema { kind : Kind, errors : List String, checks : List Check }


type alias Definitions =
    Dict String Schema


{-| What a schema makes of an absent key.
-}
type OptIn
    = Required
    | Optional
    | Defaulted


{-| A schema inside another one, with what that one has to know about it.
-}
type alias Part =
    { schema : Schema, optin : OptIn, isOptionalOut : Bool }


type Kind
    = StringType { coerce : Bool }
    | NumberType { coerce : Bool }
    | BooleanType { coerce : Bool }
    | NullType
    | UndefinedType
    | AnyType
    | NeverType
    | LiteralType (List Literal) LiteralSet
    | ArrayType Schema
    | TupleType (List Part) (Maybe Schema)
    | ObjectType { fields : List ( String, Part ), keys : Set String, catchall : Maybe Part }
    | RecordType { key : Schema, value : Schema, keys : Maybe LiteralSet }
    | UnionType (List Schema)
      -- `byValue` is Zod's `discriminatorMap`, or the error it throws when the map is first read. `Nothing` in it marks a
      -- value that more than one option claims.
    | DiscriminatedUnionType
        { discriminator : String
        , options : List Schema
        , byValue : Result String { claimed : List Literal, options : Dict Literal.Key (Maybe Schema) }
        }
    | IntersectionType Schema Schema
    | OptionalType Part
    | NullableType Schema
    | DefaultType Schema (Maybe Value)
    | CatchType Schema (Maybe Value)
      -- A transform gives a value, or the message of an issue.
    | TransformType (Value -> Value -> Result String Value)
    | PipeType Schema Schema
    | LazyType String


type alias Bounds =
    { limit : Float, inclusive : Bool }


type Size
    = MaxLength
    | MinLength
    | ExactLength


{-| `shown` is what `String(regExp)` gives.
-}
type alias Pattern =
    { regex : Regex, shown : String }


type Check
    = LessThan Bounds Params
    | GreaterThan Bounds Params
    | MultipleOf Float Params
    | SafeInteger Params
    | Length Size Float Params
    | NamedFormat { format : String, label : String } Pattern Params
    | UrlFormat Params
    | RegexFormat Pattern Params
    | HostRegex String String Params
    | Includes String Params
    | StartsWith String Params
    | EndsWith String Params
    | Overwrite (String -> String)
    | Refine (Value -> Value -> Bool) (List PathKey) Params
    | SuperRefine (Value -> Value -> List ( PathKey, String ))


{-| What the parsers share during a batch.
-}
type alias Context =
    { undefined : Value, definitions : Definitions, answers : Answers }
