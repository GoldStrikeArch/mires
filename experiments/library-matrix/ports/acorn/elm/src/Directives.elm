module Directives exposing (adapt)

{-| The directives of a program or function body.
-}

import Ast exposing (Data(..), Literal(..), Node)
import State exposing (Config)


{-| Marks the leading string statements as directives.
-}
adapt : Config -> List Node -> List Node
adapt config statements =
    if config.ecmaVersion < 5 then
        statements

    else
        adaptFrom [] statements


adaptFrom : List Node -> List Node -> List Node
adaptFrom adapted statements =
    case statements of
        statement :: others ->
            case directive statement of
                Just marked ->
                    adaptFrom (marked :: adapted) others

                Nothing ->
                    List.foldl (::) statements adapted

        [] ->
            List.reverse adapted


directive : Node -> Maybe Node
directive node =
    case node.data of
        ExpressionStatement { expression } ->
            case expression.data of
                LiteralExpression (StringLiteral _) raw ->
                    -- A parenthesized string starts after its statement.
                    if expression.start == node.start then
                        Just { node | data = ExpressionStatement { expression = expression, directive = Just (String.slice 1 -1 raw) } }

                    else
                        Nothing

                _ ->
                    Nothing

        _ ->
            Nothing
