module Context exposing (Context(..), update)

{-| The token context stack. It decides whether a slash starts a regular expression and whether a brace
opens a block, without help from the grammar.
-}

import Token exposing (Token(..))


{-| Whether a bracket or function belongs to a statement or an expression.
-}
type Context
    = BraceStat
    | BraceExpr
    | BraceTemplate
    | ParenStat
    | ParenExpr
    | TemplateContext
    | FunctionStat
    | FunctionExpr
    | GeneratorStat
    | GeneratorExpr


isExpr : Context -> Bool
isExpr context =
    case context of
        BraceExpr ->
            True

        ParenExpr ->
            True

        TemplateContext ->
            True

        FunctionExpr ->
            True

        GeneratorExpr ->
            True

        _ ->
            False


isFunction : Context -> Bool
isFunction context =
    case context of
        FunctionStat ->
            True

        FunctionExpr ->
            True

        _ ->
            isGenerator context


isGenerator : Context -> Bool
isGenerator context =
    context == GeneratorStat || context == GeneratorExpr


{-| The stack and whether an expression may follow, after a token was read behind one of type `previous`.
-}
update :
    { previous : Token, token : Token, value : String, ecmaVersion : Int, lineBreakBefore : () -> Bool }
    -> List Context
    -> Bool
    -> ( List Context, Bool )
update info stack exprAllowed =
    let
        afterDot =
            info.previous == Dot || info.previous == QuestionDot
    in
    if afterDot && Token.isKeyword info.token then
        ( stack, False )

    else
        case info.token of
            ParenR ->
                closeBracket stack

            BraceR ->
                closeBracket stack

            BraceL ->
                if braceIsBlock info stack exprAllowed then
                    ( BraceStat :: stack, True )

                else
                    ( BraceExpr :: stack, True )

            DollarBraceL ->
                ( BraceTemplate :: stack, True )

            ParenL ->
                if opensStatementParens info.previous then
                    ( ParenStat :: stack, True )

                else
                    ( ParenExpr :: stack, True )

            IncDec ->
                -- Whether an expression may follow stays as it was.
                ( stack, exprAllowed )

            KwFunction ->
                ( functionContext info stack :: stack, False )

            KwClass ->
                ( functionContext info stack :: stack, False )

            Colon ->
                case stack of
                    top :: rest ->
                        if isFunction top then
                            ( rest, True )

                        else
                            ( stack, True )

                    [] ->
                        ( stack, True )

            BackQuote ->
                case stack of
                    TemplateContext :: rest ->
                        ( rest, False )

                    _ ->
                        ( TemplateContext :: stack, False )

            Star ->
                case ( info.previous, stack ) of
                    ( KwFunction, FunctionExpr :: rest ) ->
                        ( GeneratorExpr :: rest, True )

                    ( KwFunction, _ :: rest ) ->
                        ( GeneratorStat :: rest, True )

                    _ ->
                        ( stack, True )

            Name ->
                ( stack
                , (info.ecmaVersion >= 6)
                    && not afterDot
                    && ((info.value == "of" && not exprAllowed) || (info.value == "yield" && inGenerator stack))
                )

            _ ->
                ( stack, Token.beforeExpr info.token )


opensStatementParens : Token -> Bool
opensStatementParens token =
    case token of
        KwIf ->
            True

        KwFor ->
            True

        KwWith ->
            True

        KwWhile ->
            True

        _ ->
            False


closeBracket : List Context -> ( List Context, Bool )
closeBracket stack =
    case stack of
        BraceStat :: top :: rest ->
            if isFunction top then
                ( rest, not (isExpr top) )

            else
                ( top :: rest, True )

        closed :: top :: rest ->
            ( top :: rest, not (isExpr closed) )

        _ ->
            ( stack, True )


braceIsBlock : { info | previous : Token, lineBreakBefore : () -> Bool } -> List Context -> Bool -> Bool
braceIsBlock { previous, lineBreakBefore } stack exprAllowed =
    case ( List.head stack, previous ) of
        ( Just FunctionExpr, _ ) ->
            True

        ( Just FunctionStat, _ ) ->
            True

        ( Just BraceStat, Colon ) ->
            True

        ( Just BraceExpr, Colon ) ->
            False

        ( _, KwReturn ) ->
            lineBreakBefore ()

        ( _, Name ) ->
            exprAllowed && lineBreakBefore ()

        ( _, KwElse ) ->
            True

        ( _, Semi ) ->
            True

        ( _, Eof ) ->
            True

        ( _, ParenR ) ->
            True

        ( _, Arrow ) ->
            True

        ( top, BraceL ) ->
            top == Just BraceStat

        ( _, KwVar ) ->
            False

        ( _, KwConst ) ->
            False

        _ ->
            not exprAllowed


functionContext : { info | previous : Token, lineBreakBefore : () -> Bool } -> List Context -> Context
functionContext { previous, lineBreakBefore } stack =
    let
        isExpression =
            case previous of
                KwElse ->
                    False

                Semi ->
                    List.head stack == Just ParenStat

                KwReturn ->
                    not (lineBreakBefore ())

                Colon ->
                    List.head stack /= Just BraceStat

                BraceL ->
                    List.head stack /= Just BraceStat

                _ ->
                    Token.beforeExpr previous
    in
    if isExpression then
        FunctionExpr

    else
        FunctionStat


inGenerator : List Context -> Bool
inGenerator stack =
    case stack of
        [] ->
            False

        [ _ ] ->
            -- The stack never loses its first context, which is no function's.
            False

        top :: rest ->
            if isFunction top then
                isGenerator top

            else
                inGenerator rest
