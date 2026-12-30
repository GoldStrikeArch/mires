module Spec exposing (AttributeSpec, MarkSpec, NodeSpec, Whitespace(..), mark, node, optional, required)

{-| What node and mark types are made from. Start from `node` and `mark`, and set what is different.
-}

import Array exposing (Array)
import Named exposing (Named)
import Value exposing (Value)


{-| An attribute, with the names of the types that its values can have. Without a default it is
required.
-}
type alias AttributeSpec =
    { default : Maybe Value, validate : Array String }


required : String -> List String -> ( String, AttributeSpec )
required name validate =
    ( name, { default = Nothing, validate = Array.fromList validate } )


optional : String -> Value -> List String -> ( String, AttributeSpec )
optional name default validate =
    ( name, { default = Just default, validate = Array.fromList validate } )


type Whitespace
    = Normal
    | Pre


type alias NodeSpec =
    { name : String
    , content : String -- The content expression.
    , marks : Maybe String -- The allowed marks. Without any, inline content allows all.
    , group : String
    , inline : Bool
    , atom : Bool
    , attrs : Named AttributeSpec
    , code : Bool
    , whitespace : Maybe Whitespace -- The default is `Pre` for code, and `Normal` for everything else.
    , definingAsContext : Bool
    , definingForContent : Bool
    , isolating : Bool
    , linebreakReplacement : Bool
    }


node : String -> NodeSpec
node name =
    { name = name
    , content = ""
    , marks = Nothing
    , group = ""
    , inline = False
    , atom = False
    , attrs = Named.empty
    , code = False
    , whitespace = Nothing
    , definingAsContext = False
    , definingForContent = False
    , isolating = False
    , linebreakReplacement = False
    }


type alias MarkSpec =
    { name : String
    , attrs : Named AttributeSpec
    , inclusive : Bool
    , excludes : Maybe String -- Without any, a mark excludes others of its own type.
    , group : String
    }


mark : String -> MarkSpec
mark name =
    { name = name, attrs = Named.empty, inclusive = True, excludes = Nothing, group = "" }
