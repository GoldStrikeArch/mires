module Grammar exposing
    ( FunctionKind(..)
    , parseAssign
    , parseClassDeclaration
    , parseExpressionStatement
    , parseFunction
    , parseStatement
    )

{-| Expressions, functions, classes and statements, which contain each other. Elm permits no import
cycles, so they are in one module.
-}

import Ast exposing (Data(..), Literal(..), Node, isIdentifier, isNamed)
import Context exposing (Context(..))
import Directives
import Eat exposing (canInsertSemicolon, commaSeparated, expect, ifEaten, is, isContextual, semicolon)
import Labels
import Lookahead
import Names exposing (parseIdentifier, parseLiteral, parseName)
import Patterns exposing (checkPattern, checkTarget)
import PrivateNames exposing (parsePrivateName)
import Properties
import Scope exposing (Binding(..))
import State exposing (ForInit(..), LabelKind(..), Loop(..), PatternErrors, ScopeKind(..), Seen, State, Step(..), TokenInfo, andThen, finish, map, raise, setErrors, setParsing, setSeen, then_, unexpected, unexpectedAt, withErrors, withoutErrors)
import Token exposing (Token(..))
import Tokenizer exposing (next)



-- EXPRESSIONS


{-| Parses an expression with commas. Here and below, what is only valid in a pattern goes to the errors
of the state if it has any, and is raised otherwise.
-}
parseExpression : ForInit -> State -> Step Node
parseExpression init state =
    case parseMaybeAssign init state of
        Good expression after ->
            if is Comma after then
                parseSequence init [ expression ] after |> andThen (SequenceExpression >> finish state.token)

            else
                Good expression after

        Bad error ->
            Bad error


parseSequence : ForInit -> List Node -> State -> Step (List Node)
parseSequence init expressions state =
    if is Comma state then
        case next state |> then_ (parseMaybeAssign init) of
            Good expression after ->
                parseSequence init (expression :: expressions) after

            Bad error ->
                Bad error

    else
        Good (List.reverse expressions) state


parseMaybeAssign : ForInit -> State -> Step Node
parseMaybeAssign init state =
    if isYield state then
        parseYield init state

    else
        case state.errors of
            Just outer ->
                parseAssignWithin outer init state

            Nothing ->
                parseAssignAlone init state


{-| Parses an assignment expression that cannot be part of a pattern.
-}
parseAssign : ForInit -> State -> Step Node
parseAssign init state =
    if isYield state then
        parseYield init state

    else
        parseAssignAlone init state


isYield : State -> Bool
isYield state =
    isContextual "yield" state && Scope.inGenerator state


parseAssignAlone : ForInit -> State -> Step Node
parseAssignAlone init state =
    case parseMaybeConditional init (startAssign State.noErrors init state) of
        Good left after ->
            let
                errors =
                    Maybe.withDefault State.noErrors after.errors
            in
            if Token.isAssign after.token.type_ then
                parseAssignment state.token left init errors (setErrors state.errors after)

            else
                Eat.checkExpressionErrors errors after |> then_ (setErrors state.errors >> Good left)

        Bad error ->
            Bad error


parseAssignWithin : PatternErrors -> ForInit -> State -> Step Node
parseAssignWithin outer init state =
    let
        started =
            startAssign
                { shorthandAssign = outer.shorthandAssign
                , trailingComma = -1
                , parenthesizedAssign = -1
                , parenthesizedBind = outer.parenthesizedBind
                , doubleProto = outer.doubleProto
                }
                init
                state

        -- The errors found here, unless there were some before.
        merge errors after =
            if outer.trailingComma > -1 || outer.parenthesizedAssign > -1 then
                setErrors
                    (Just
                        { errors
                            | trailingComma = orElse errors.trailingComma outer.trailingComma
                            , parenthesizedAssign = orElse errors.parenthesizedAssign outer.parenthesizedAssign
                        }
                    )
                    after

            else
                setErrors (Just errors) after
    in
    case parseMaybeConditional init started of
        Good left after ->
            let
                errors =
                    Maybe.withDefault State.noErrors after.errors

                -- What was detected inside an assignment is valid.
                unlessInside pos =
                    if pos >= left.start then
                        -1

                    else
                        pos
            in
            if Token.isAssign after.token.type_ then
                parseAssignment state.token left init errors after
                    |> andThen
                        (\assignment ->
                            merge
                                { shorthandAssign = unlessInside errors.shorthandAssign
                                , trailingComma = -1
                                , parenthesizedAssign = -1
                                , parenthesizedBind = errors.parenthesizedBind
                                , doubleProto = orElse (unlessInside errors.doubleProto) outer.doubleProto
                                }
                                >> Good assignment
                        )

            else
                Good left (merge errors after)

        Bad error ->
            Bad error


{-| The second position if it is one, or else the first.
-}
orElse : Int -> Int -> Int
orElse other pos =
    if pos > -1 then
        pos

    else
        other


{-| Starts to collect errors, and notes where an arrow function could start.
-}
startAssign : PatternErrors -> ForInit -> State -> State
startAssign errors init state =
    { config = state.config
    , cursor = state.cursor
    , token = state.token
    , last = state.last
    , context = state.context
    , exprAllowed =
        -- The tokenizer takes `yield` for the operator.
        state.exprAllowed && not (isContextual "yield" state)
    , arrow =
        if state.token.type_ == ParenL || state.token.type_ == Name then
            { at = state.token.start, inForAwait = init == ForAwaitHead }

        else
            state.arrow
    , errors = Just errors
    , seen = state.seen
    , parsing = state.parsing
    }


{-| Parses an assignment from its operator on.
-}
parseAssignment : TokenInfo -> Node -> ForInit -> PatternErrors -> State -> Step Node
parseAssignment at left init errors ({ token } as state) =
    let
        checkedTarget =
            if token.type_ == Eq then
                Patterns.toAssignable False (Just errors) left state
                    |> andThen (\pattern -> checkPattern Assignment pattern >> map (\_ -> pattern))

            else
                checkTarget Assignment left state |> map (\_ -> left)
    in
    checkedTarget
        |> andThen
            (\target ->
                next
                    >> then_ (parseAssign init)
                    >> andThen
                        (\right -> finish at (AssignmentExpression { operator = token.value, left = target, right = right }))
            )


parseYield : ForInit -> State -> Step Node
parseYield init ({ token, seen } as state) =
    let
        started =
            if seen.yieldAt == 0 then
                setSeen { seen | yieldAt = token.start } state

            else
                state

        parseArgument after =
            if
                (after.token.type_ /= Star && not (Token.startsExpr after.token.type_))
                    || is Semi after
                    || canInsertSemicolon after
            then
                finish token (YieldExpression { delegate = False, argument = Nothing }) after

            else
                Eat.optional Star after
                    |> andThen
                        (\delegate ->
                            parseAssign init
                                >> andThen
                                    (\argument ->
                                        finish token (YieldExpression { delegate = delegate, argument = Just argument })
                                    )
                        )
    in
    next started |> then_ parseArgument


{-| Whether the expression is an arrow function without parentheses around it.
-}
isBareArrow : Node -> TokenInfo -> Bool
isBareArrow node at =
    isArrow node && node.start == at.start


isArrow : Node -> Bool
isArrow node =
    case node.data of
        ArrowFunctionExpression _ ->
            True

        _ ->
            False


parseMaybeConditional : ForInit -> State -> Step Node
parseMaybeConditional init state =
    case parseExprOps init state of
        Good test after ->
            if not (is Question after) || Eat.hasExpressionErrors after || isBareArrow test state.token then
                Good test after

            else
                next after
                    |> then_ (parseAssign NotFor)
                    |> andThen
                        (\consequent ->
                            expect Colon
                                >> then_ (parseAssign init)
                                >> andThen
                                    (\alternate ->
                                        finish state.token
                                            (ConditionalExpression { test = test, consequent = consequent, alternate = alternate })
                                    )
                        )

        Bad error ->
            Bad error



-- BINARY OPERATORS


parseExprOps : ForInit -> State -> Step Node
parseExprOps init state =
    case parseMaybeUnary { belowUnary = False, belowIncDec = False } init state of
        Good expression after ->
            if
                (Token.precedence after.token.type_ == 0)
                    || Eat.hasExpressionErrors after
                    || isBareArrow expression state.token
            then
                Good expression after

            else
                withoutErrors (parseExprOp state.token -1 init expression) after

        Bad error ->
            Bad error


{-| Parses the operators after `left` that bind tighter than `minPrecedence`.
-}
parseExprOp : TokenInfo -> Int -> ForInit -> Node -> State -> Step Node
parseExprOp at minPrecedence init left ({ token } as state) =
    let
        precedence =
            Token.precedence token.type_

        -- The operands of `??` are those of `&&`, so that a mix of the two is noticed below.
        operandPrecedence =
            if token.type_ == Coalesce then
                Token.logicalAndPrecedence

            else
                precedence
    in
    if precedence == 0 || precedence <= minPrecedence || (init /= NotFor && token.type_ == KwIn) then
        Good left state

    else
        case next state |> then_ (parseOperand operandPrecedence init) of
            Good right after ->
                case buildBinary at token left right after of
                    Good expression end ->
                        if mixesCoalesce token.type_ end.token.type_ then
                            raise end.token.start
                                "Logical expressions and coalesce expressions cannot be mixed. Wrap either by parentheses"
                                end

                        else
                            parseExprOp at minPrecedence init expression end

                    Bad error ->
                        Bad error

            Bad error ->
                Bad error


parseOperand : Int -> ForInit -> State -> Step Node
parseOperand precedence init state =
    case parseMaybeUnary { belowUnary = False, belowIncDec = False } init state of
        Good operand after ->
            parseExprOp state.token precedence init operand after

        Bad error ->
            Bad error


isLogical : Token -> Bool
isLogical token =
    token == LogicalOr || token == LogicalAnd


mixesCoalesce : Token -> Token -> Bool
mixesCoalesce operator following =
    (isLogical operator && following == Coalesce) || (operator == Coalesce && isLogical following)


buildBinary : TokenInfo -> TokenInfo -> Node -> Node -> State -> Step Node
buildBinary at { type_, value } left right state =
    case right.data of
        PrivateIdentifier _ ->
            raise right.start "Private identifier can only be left side of binary expression" state

        _ ->
            if isLogical type_ || type_ == Coalesce then
                finish at (LogicalExpression { operator = value, left = left, right = right }) state

            else
                finish at (BinaryExpression { operator = value, left = left, right = right }) state



-- UNARY OPERATORS


{-| What an operand is directly below. `**` may not follow the operand of another unary operator.
-}
type alias Unary =
    { belowUnary : Bool, belowIncDec : Bool }


parseMaybeUnary : Unary -> ForInit -> State -> Step Node
parseMaybeUnary unary init ({ token } as state) =
    if isContextual "await" state && Scope.canAwait state then
        parseAwait init state |> andThen (parsePower { unary | belowUnary = True } token init)

    else if Token.isPrefix token.type_ then
        parsePrefix init state
            |> andThen
                (\expression ->
                    case expression.data of
                        UnaryExpression _ ->
                            parsePower { unary | belowUnary = True } token init expression

                        _ ->
                            parsePower unary token init expression
                )

    else if token.type_ == PrivateId && not unary.belowUnary then
        parsePrivateInOperand init state |> andThen (parsePower unary token init)

    else
        case parseExprSubscripts init state of
            Good expression after ->
                if Eat.hasExpressionErrors after then
                    Good expression after

                else if is IncDec after then
                    parsePostfix token expression after |> andThen (parsePower unary token init)

                else
                    parsePower unary token init expression after

            Bad error ->
                Bad error


{-| Parses the right side of `**` if it follows.
-}
parsePower : Unary -> TokenInfo -> ForInit -> Node -> State -> Step Node
parsePower { belowUnary, belowIncDec } at init left ({ token } as state) =
    if token.type_ /= StarStar || belowIncDec || isBareArrow left at then
        Good left state

    else
        next state
            |> then_
                (if belowUnary then
                    unexpectedAt token.start

                 else
                    withoutErrors (parseMaybeUnary { belowUnary = False, belowIncDec = False } init)
                        >> andThen (buildBinary at token left)
                )


parsePostfix : TokenInfo -> Node -> State -> Step Node
parsePostfix at argument ({ token } as state) =
    if token.type_ == IncDec && not (canInsertSemicolon state) then
        checkTarget Assignment argument state
            |> then_ next
            |> then_ (finish at (UpdateExpression { operator = token.value, prefix = False, argument = argument }))
            |> andThen (parsePostfix at)

    else
        Good argument state


{-| Only `#name in object` starts with a private name.
-}
parsePrivateInOperand : ForInit -> State -> Step Node
parsePrivateInOperand init state =
    if init /= NotFor || List.isEmpty state.parsing.privateNames then
        unexpected state

    else
        parsePrivateName state
            |> andThen
                (\name after ->
                    if is KwIn after then
                        Good name after

                    else
                        unexpected after
                )


parsePrefix : ForInit -> State -> Step Node
parsePrefix init ({ token } as state) =
    let
        isUpdate =
            token.type_ == IncDec

        checkErrors after =
            case after.errors of
                Just errors ->
                    Eat.checkExpressionErrors errors after

                Nothing ->
                    Good () after

        checkArgument argument after =
            if isUpdate then
                checkTarget Assignment argument after

            else if token.value == "delete" && after.parsing.strict && isIdentifier argument then
                raise token.start "Deleting local variable in strict mode" after

            else if token.value == "delete" && isPrivateFieldAccess argument then
                raise token.start "Private fields can not be deleted" after

            else
                Good () after

        build argument =
            if isUpdate then
                UpdateExpression { operator = token.value, prefix = True, argument = argument }

            else
                UnaryExpression { operator = token.value, argument = argument }
    in
    next state
        |> then_ (withoutErrors (parseMaybeUnary { belowUnary = True, belowIncDec = isUpdate } init))
        |> andThen
            (\argument ->
                checkErrors >> then_ (checkArgument argument) >> then_ (finish token (build argument))
            )


isPrivateFieldAccess : Node -> Bool
isPrivateFieldAccess node =
    case node.data of
        MemberExpression { property } ->
            case property.data of
                PrivateIdentifier _ ->
                    True

                _ ->
                    False

        ChainExpression expression ->
            isPrivateFieldAccess expression

        _ ->
            False


parseAwait : ForInit -> State -> Step Node
parseAwait init ({ token, seen } as state) =
    (if seen.awaitAt == 0 then
        setSeen { seen | awaitAt = token.start } state

     else
        state
    )
        |> next
        |> then_ (withoutErrors (parseMaybeUnary { belowUnary = True, belowIncDec = False } init))
        |> andThen (AwaitExpression >> finish token)



-- MEMBER ACCESSES AND CALLS


parseExprSubscripts : ForInit -> State -> Step Node
parseExprSubscripts init state =
    case parseExprAtom False init (hideExpressionErrors state) of
        Good atom after ->
            if isArrow atom && lastText after /= ")" then
                Good atom after

            else
                case parseSubscripts False init state.token atom after of
                    Good result end ->
                        if result.end > atom.end || Eat.hasExpressionErrors state then
                            settleErrors state.errors atom result end

                        else
                            Good result end

                    Bad error ->
                        Bad error

        Bad error ->
            Bad error


lastText : State -> String
lastText { config, last } =
    String.slice last.start last.end config.source


hideExpressionErrors : State -> State
hideExpressionErrors state =
    case ( Eat.hasExpressionErrors state, state.errors ) of
        ( True, Just errors ) ->
            setErrors (Just { errors | shorthandAssign = -1, doubleProto = -1 }) state

        _ ->
            state


{-| Restores the errors that were hidden while the atom and its subscripts were parsed. After a complete
expression, what was detected inside it is valid or an error.
-}
settleErrors : Maybe PatternErrors -> Node -> Node -> State -> Step Node
settleErrors hidden atom result state =
    case ( hidden, state.errors ) of
        ( Just outer, Just errors ) ->
            let
                isComplete =
                    result.end > atom.end

                unlessInside pos =
                    if isComplete && pos >= result.start then
                        -1

                    else
                        pos

                settled =
                    { shorthandAssign = orElse errors.shorthandAssign outer.shorthandAssign
                    , trailingComma = unlessInside errors.trailingComma
                    , parenthesizedAssign = unlessInside errors.parenthesizedAssign
                    , parenthesizedBind = unlessInside errors.parenthesizedBind
                    , doubleProto = orElse errors.doubleProto outer.doubleProto
                    }
            in
            if isComplete && Eat.hasExpressionErrors state then
                Eat.checkExpressionErrors errors state |> map (\_ -> result)

            else
                Good result (setErrors (Just settled) state)

        _ ->
            Good result state


parseSubscripts : Bool -> ForInit -> TokenInfo -> Node -> State -> Step Node
parseSubscripts noCalls init at base state =
    let
        -- `async(..)` with nothing but the name before the parenthesis may be an arrow function.
        maybeAsyncArrow =
            (state.arrow.at == base.start)
                && (state.config.ecmaVersion >= 8)
                && isNamed "async" base
                && (state.last.end == base.end)
                && (base.end - base.start == 5)
                && not (canInsertSemicolon state)
    in
    parseSubscriptsFrom noCalls init at maybeAsyncArrow False base state


parseSubscriptsFrom : Bool -> ForInit -> TokenInfo -> Bool -> Bool -> Node -> State -> Step Node
parseSubscriptsFrom noCalls init at maybeAsyncArrow inChain base state =
    if startsSubscript noCalls state.token.type_ then
        case parseSubscript noCalls init at maybeAsyncArrow inChain base state of
            Good element after ->
                case element.data of
                    ArrowFunctionExpression _ ->
                        Good element after

                    MemberExpression { optional } ->
                        parseSubscriptsFrom noCalls init at False (inChain || optional) element after

                    CallExpression { optional } ->
                        parseSubscriptsFrom noCalls init at False (inChain || optional) element after

                    _ ->
                        parseSubscriptsFrom noCalls init at False inChain element after

            Bad error ->
                Bad error

    else if inChain then
        finish at (ChainExpression base) state

    else
        Good base state


startsSubscript : Bool -> Token -> Bool
startsSubscript noCalls token =
    case token of
        Dot ->
            True

        ParenL ->
            not noCalls

        BracketL ->
            True

        QuestionDot ->
            True

        BackQuote ->
            True

        _ ->
            False


{-| Parses one member access, call or template after `base`.
-}
parseSubscript : Bool -> ForInit -> TokenInfo -> Bool -> Bool -> Node -> State -> Step Node
parseSubscript noCalls init at maybeAsyncArrow inChain base ({ token } as state) =
    case token.type_ of
        QuestionDot ->
            next state
                |> then_
                    (if noCalls then
                        raise token.start "Optional chaining cannot appear in the callee of new expressions"

                     else
                        parseOptionalSubscript init at base
                    )

        BracketL ->
            next state |> then_ (parseComputedMember at False base)

        ParenL ->
            next state |> then_ (parseCall init at { maybeAsyncArrow = maybeAsyncArrow, optional = False } base)

        BackQuote ->
            if inChain then
                raiseTaggedOptional state

            else
                parseTemplate True state
                    |> andThen (\quasi -> finish at (TaggedTemplateExpression { tag = base, quasi = quasi }))

        _ ->
            next state |> then_ (parseNamedMember at False base)


{-| Parses what is behind `?.`.
-}
parseOptionalSubscript : ForInit -> TokenInfo -> Node -> State -> Step Node
parseOptionalSubscript init at base state =
    case state.token.type_ of
        BracketL ->
            next state |> then_ (parseComputedMember at True base)

        ParenL ->
            next state |> then_ (parseCall init at { maybeAsyncArrow = False, optional = True } base)

        BackQuote ->
            raiseTaggedOptional state

        _ ->
            parseNamedMember at True base state


raiseTaggedOptional : State -> Step a
raiseTaggedOptional state =
    raise state.token.start "Optional chaining cannot appear in the tag of tagged template expressions" state


parseComputedMember : TokenInfo -> Bool -> Node -> State -> Step Node
parseComputedMember at optional object =
    withoutErrors (parseExpression NotFor)
        >> andThen
            (\property ->
                expect BracketR
                    >> then_
                        (finish at
                            (MemberExpression { object = object, property = property, computed = True, optional = optional })
                        )
            )


parseNamedMember : TokenInfo -> Bool -> Node -> State -> Step Node
parseNamedMember at optional object state =
    (if is PrivateId state && object.data /= Super then
        parsePrivateName state

     else
        parseName state
    )
        |> andThen
            (\property ->
                finish at (MemberExpression { object = object, property = property, computed = False, optional = optional })
            )


{-| Parses the arguments of a call, or the rest of an async arrow function.
-}
parseCall : ForInit -> TokenInfo -> { maybeAsyncArrow : Bool, optional : Bool } -> Node -> State -> Step Node
parseCall init at { maybeAsyncArrow, optional } callee state =
    case withErrors parseArguments (forgetSeen state) of
        Good ( arguments, errors ) after ->
            if maybeAsyncArrow && is Arrow after && not (canInsertSemicolon after) then
                next after
                    |> then_ (Eat.checkPatternErrors { isAssign = False } errors)
                    |> then_ Eat.checkDefaultValues
                    |> then_ checkAwaitIdentifier
                    |> then_ (setSeen state.seen >> parseArrow at arguments True init)

            else
                Eat.checkExpressionErrors errors after
                    |> then_
                        (mergeSeen state.seen
                            >> finish at (CallExpression { callee = callee, arguments = arguments, optional = optional })
                        )

        Bad error ->
            Bad error


checkAwaitIdentifier : State -> Step ()
checkAwaitIdentifier state =
    State.failIf (state.seen.awaitIdentAt > 0)
        state.seen.awaitIdentAt
        "Cannot use 'await' as identifier inside an async function"
        state


nothingSeen : Seen
nothingSeen =
    { yieldAt = 0, awaitAt = 0, awaitIdentAt = 0 }


hasSeen : Seen -> Bool
hasSeen { yieldAt, awaitAt, awaitIdentAt } =
    yieldAt /= 0 || awaitAt /= 0 || awaitIdentAt /= 0


{-| Starts to look for `yield` and `await` anew.
-}
forgetSeen : State -> State
forgetSeen state =
    if hasSeen state.seen then
        setSeen nothingSeen state

    else
        state


{-| Restores what was seen first.
-}
mergeSeen : Seen -> State -> State
mergeSeen old state =
    let
        first before after =
            if before /= 0 then
                before

            else
                after
    in
    if hasSeen old then
        setSeen
            { yieldAt = first old.yieldAt state.seen.yieldAt
            , awaitAt = first old.awaitAt state.seen.awaitAt
            , awaitIdentAt = first old.awaitIdentAt state.seen.awaitIdentAt
            }
            state

    else
        state


{-| Parses the arguments of a call up to its closing parenthesis.
-}
parseArguments : State -> Step (List Node)
parseArguments state =
    commaSeparated { close = ParenR, allowTrailingComma = state.config.ecmaVersion >= 8 }
        (\arguments -> parseElement >> map (\argument -> Continue (argument :: arguments)))
        []
        state
        |> map List.reverse


parseElements : State -> Step (List (Maybe Node))
parseElements =
    let
        parseMaybeElement elements state =
            if is Comma state then
                Good (Continue (Nothing :: elements)) state

            else
                parseElement state |> map (\element -> Continue (Just element :: elements))
    in
    commaSeparated { close = BracketR, allowTrailingComma = True } parseMaybeElement [] >> map List.reverse


{-| Parses an argument, or an element of an array.
-}
parseElement : State -> Step Node
parseElement state =
    if is Ellipsis state then
        parseSpread state

    else
        parseMaybeAssign NotFor state


{-| Parses `...expression`. A comma behind it would not be allowed in a pattern.
-}
parseSpread : State -> Step Node
parseSpread ({ token } as state) =
    let
        noteComma after =
            case after.errors of
                Just errors ->
                    if is Comma after && errors.trailingComma < 0 then
                        setErrors (Just { errors | trailingComma = after.token.start }) after

                    else
                        after

                Nothing ->
                    after
    in
    next state
        |> then_ (parseMaybeAssign NotFor)
        |> andThen (\argument -> noteComma >> finish token (SpreadElement argument))



-- ATOMS


parseExprAtom : Bool -> ForInit -> State -> Step Node
parseExprAtom forNew init ({ token } as state) =
    case token.type_ of
        Name ->
            parseNameOrArrow init state

        Num ->
            parseLiteral state

        StringToken ->
            parseLiteral state

        RegExp ->
            parseLiteral state

        KwThis ->
            next state |> then_ (finish token ThisExpression)

        KwNull ->
            parseConstant NullLiteral state

        KwTrue ->
            parseConstant (BooleanLiteral True) state

        KwFalse ->
            parseConstant (BooleanLiteral False) state

        ParenL ->
            parseParenthesized (state.arrow.at == token.start) init state
                |> andThen (\expression -> noteParentheses token.start expression >> Good expression)

        BracketL ->
            next state |> then_ parseElements |> andThen (ArrayExpression >> finish token)

        BraceL ->
            parseObject False (setContext BraceExpr state)

        KwFunction ->
            next state |> then_ (parseFunction token InExpression False)

        KwClass ->
            parseClassExpression state

        KwNew ->
            parseNew state

        KwSuper ->
            parseSuper state

        BackQuote ->
            parseTemplate False state

        KwImport ->
            if state.config.ecmaVersion >= 11 then
                parseExprImport forNew state

            else
                unexpected state

        Slash ->
            -- The tokenizer took the start of a regular expression for a division.
            Tokenizer.rereadRegExp state |> then_ parseLiteral

        _ ->
            unexpected state


setContext : Context -> State -> State
setContext context state =
    case state.context of
        top :: rest ->
            if top == context then
                state

            else
                { state | context = context :: rest }

        [] ->
            state


{-| Notes that an expression was in parentheses, which a pattern may not be.
-}
noteParentheses : Int -> Node -> State -> State
noteParentheses start expression state =
    let
        isSimpleTarget =
            case expression.data of
                Identifier _ ->
                    True

                MemberExpression _ ->
                    True

                _ ->
                    False
    in
    case state.errors of
        Just errors ->
            setErrors
                (Just
                    { shorthandAssign = errors.shorthandAssign
                    , trailingComma = errors.trailingComma
                    , parenthesizedAssign =
                        if isSimpleTarget then
                            errors.parenthesizedAssign

                        else
                            orElse start errors.parenthesizedAssign
                    , parenthesizedBind = orElse start errors.parenthesizedBind
                    , doubleProto = errors.doubleProto
                    }
                )
                state

        Nothing ->
            state


parseConstant : Literal -> State -> Step Node
parseConstant value ({ token } as state) =
    next state
        |> then_ (finish token (LiteralExpression value (Maybe.withDefault "" (Token.word token.type_))))


parseSuper : State -> Step Node
parseSuper ({ token } as state) =
    if not (Scope.allowSuper state) then
        raise token.start "'super' keyword outside a method" state

    else
        next state
            |> then_
                (\after ->
                    case after.token.type_ of
                        ParenL ->
                            if Scope.allowDirectSuper after then
                                finish token Super after

                            else
                                raise token.start "super() call outside constructor of a subclass" after

                        Dot ->
                            finish token Super after

                        BracketL ->
                            finish token Super after

                        _ ->
                            -- A call or a member access must follow.
                            unexpected after
                )


{-| Parses a name, an arrow function with one bare parameter, or an async function.
-}
parseNameOrArrow : ForInit -> State -> Step Node
parseNameOrArrow init ({ token } as state) =
    case parseIdentifier state of
        Good id after ->
            let
                isAsync =
                    isNamed "async" id && not token.containsEsc && state.config.ecmaVersion >= 8

                canBeArrow =
                    state.arrow.at == token.start
            in
            if isAsync && is KwFunction after && not (canInsertSemicolon after) then
                next (setContext FunctionExpr after) |> then_ (parseFunction token InExpression True)

            else if canBeArrow && is Arrow after && not (canInsertSemicolon after) then
                next after |> then_ (parseArrow token [ id ] False init)

            else if
                (canBeArrow && isAsync && is Name after)
                    && not (canInsertSemicolon after)
                    && not (state.arrow.inForAwait && isContextual "of" after)
            then
                parseIdentifier after |> andThen (parseAsyncArrow init token)

            else
                Good id after

        Bad error ->
            Bad error


{-| Parses the rest of `async name => body` from the arrow on.
-}
parseAsyncArrow : ForInit -> TokenInfo -> Node -> State -> Step Node
parseAsyncArrow init at param state =
    if canInsertSemicolon state then
        unexpected state

    else
        expect Arrow state |> then_ (parseArrow at [ param ] True init)


parseParenExpression : State -> Step Node
parseParenExpression =
    expect ParenL
        >> then_ (withoutErrors (parseExpression NotFor))
        >> andThen (\expression -> expect ParenR >> map (\_ -> expression))


{-| What was in parentheses. A rest element or a comma at the end is only valid in parameters.
-}
type alias Parenthesized =
    { expressions : List Node, endsWithComma : Bool, spread : Maybe Int }


{-| Parses a parenthesized expression or an arrow function with parenthesized parameters.
-}
parseParenthesized : Bool -> ForInit -> State -> Step Node
parseParenthesized canBeArrow init ({ seen } as state) =
    let
        -- The position of the identifier `await` stays as it is, for an async arrow function around this.
        restoreSeen after =
            setSeen { seen | awaitIdentAt = after.seen.awaitIdentAt } after

        startSeen after =
            if seen.yieldAt /= 0 || seen.awaitAt /= 0 then
                setSeen { nothingSeen | awaitIdentAt = seen.awaitIdentAt } after

            else
                after

        parseInner inner =
            startSeen inner
                |> withErrors (parseParenthesizedItems { expressions = [], endsWithComma = False, spread = Nothing })
                |> andThen
                    (\( items, errors ) end ->
                        expect ParenR end |> then_ (leave inner.token end.last items errors)
                    )

        leave inner innerEnd items errors after =
            if canBeArrow && is Arrow after && not (canInsertSemicolon after) then
                next after
                    |> then_ (Eat.checkPatternErrors { isAssign = False } errors)
                    |> then_ Eat.checkDefaultValues
                    |> then_ (restoreSeen >> parseArrow state.token items.expressions False init)

            else if List.isEmpty items.expressions || items.endsWithComma then
                unexpectedAt after.last.start after

            else
                case items.spread of
                    Just start ->
                        unexpectedAt start after

                    Nothing ->
                        Eat.checkExpressionErrors errors after
                            |> then_ (mergeSeen { seen | awaitIdentAt = 0 } >> group inner innerEnd items.expressions)

        group inner innerEnd expressions after =
            case expressions of
                [ expression ] ->
                    Good expression after

                _ ->
                    Good (State.finishAt inner innerEnd after.config (SequenceExpression expressions)) after
    in
    if state.config.ecmaVersion < 6 then
        parseParenExpression state

    else
        next state |> then_ parseInner


parseParenthesizedItems : Parenthesized -> State -> Step Parenthesized
parseParenthesizedItems items state =
    if is ParenR state then
        Good { items | expressions = List.reverse items.expressions } state

    else if List.isEmpty items.expressions then
        parseParenthesizedItem items state

    else
        case expect Comma state of
            Good _ after ->
                if is ParenR after && after.config.ecmaVersion >= 8 then
                    Good { items | expressions = List.reverse items.expressions, endsWithComma = True } after

                else
                    parseParenthesizedItem items after

            Bad error ->
                Bad error


parseParenthesizedItem : Parenthesized -> State -> Step Parenthesized
parseParenthesizedItem items state =
    if is Ellipsis state then
        parseRestBinding state
            |> andThen
                (\rest ->
                    checkNoComma
                        >> map
                            (\_ ->
                                { expressions = List.reverse (rest :: items.expressions)
                                , endsWithComma = False
                                , spread = Just state.token.start
                                }
                            )
                )

    else
        case parseMaybeAssign NotFor state of
            Good expression after ->
                parseParenthesizedItems
                    { expressions = expression :: items.expressions, endsWithComma = False, spread = Nothing }
                    after

            Bad error ->
                Bad error


checkNoComma : State -> Step ()
checkNoComma state =
    State.failIf (is Comma state) state.token.start "Comma is not permitted after the rest element" state


{-| Parses `new` with its callee, whose calls belong to the arguments, or `new.target`.
-}
parseNew : State -> Step Node
parseNew ({ token } as state) =
    let
        parseTarget after =
            parseMetaProperty token "new" "target" after |> andThen checkTargetAllowed

        checkTargetAllowed meta after =
            if Scope.allowNewDotTarget after then
                Good meta after

            else
                raise token.start "'new.target' can only be used in functions and class static block" after

        parseCallee inner =
            parseExprAtom True NotFor inner
                |> andThen (parseSubscripts True NotFor inner.token)
                |> andThen (checkCallee inner.token.start)

        checkCallee start callee after =
            if callee.data == Super then
                raise start "Invalid use of 'super'" after

            else
                Good callee after

        parseInstance =
            withoutErrors parseCallee
                >> andThen
                    (\callee ->
                        ifEaten ParenL (withoutErrors parseArguments) (Good [])
                            >> andThen
                                (\arguments -> finish token (NewExpression { callee = callee, arguments = arguments }))
                    )
    in
    if token.containsEsc then
        raise token.start "Escape sequence in keyword new" state

    else
        next state
            |> then_
                (if state.config.ecmaVersion >= 6 then
                    \after ->
                        if is Dot after then
                            parseTarget after

                        else
                            parseInstance after

                 else
                    parseInstance
                )


{-| Parses the rest of `import.meta` or `new.target` from the dot on.
-}
parseMetaProperty : TokenInfo -> String -> String -> State -> Step Node
parseMetaProperty at keyword name state =
    let
        meta =
            State.finishAt at state.last state.config (Identifier keyword)

        check containsEsc property after =
            if not (isNamed name property) then
                raise property.start
                    ("The only valid meta property for " ++ keyword ++ " is '" ++ keyword ++ "." ++ name ++ "'")
                    after

            else if containsEsc then
                raise at.start ("'" ++ keyword ++ "." ++ name ++ "' must not contain escaped characters") after

            else
                finish at (MetaProperty { meta = meta, property = property }) after
    in
    next state |> then_ (\after -> parseName after |> andThen (check after.token.containsEsc))


parseExprImport : Bool -> State -> Step Node
parseExprImport forNew ({ token } as state) =
    let
        parseMeta after =
            if is Dot after then
                parseMetaProperty token "import" "meta" after |> andThen checkInModule

            else
                unexpected after

        checkInModule meta after =
            if after.config.inModule then
                Good meta after

            else
                raise token.start "Cannot use 'import.meta' outside a module" after
    in
    if token.containsEsc then
        raise token.start "Escape sequence in keyword import" state

    else
        next state
            |> then_
                (\after ->
                    if is ParenL after && not forNew then
                        parseDynamicImport token after

                    else
                        parseMeta after
                )


parseDynamicImport : TokenInfo -> State -> Step Node
parseDynamicImport at =
    let
        rejectOptions state =
            ifEaten Comma
                (ifEaten ParenR
                    (raise state.token.start "Trailing comma is not allowed in import()")
                    (unexpectedAt state.token.start)
                )
                unexpected
                state

        parseOptions state =
            if state.config.ecmaVersion >= 16 then
                parseImportOptions state

            else
                rejectOptions state
    in
    next
        >> then_ (parseAssign NotFor)
        >> andThen
            (\source ->
                ifEaten ParenR (Good Nothing) parseOptions
                    >> andThen (\options -> finish at (ImportExpression { source = source, options = options }))
            )


parseImportOptions : State -> Step (Maybe Node)
parseImportOptions =
    let
        parseEnd options =
            ifEaten ParenR
                (Good (Just options))
                (expect Comma >> then_ (expect ParenR) >> map (\_ -> Just options))
    in
    expect Comma
        >> then_ (ifEaten ParenR (Good Nothing) (parseAssign NotFor >> andThen parseEnd))



-- TEMPLATES


parseTemplate : Bool -> State -> Step Node
parseTemplate isTagged ({ token } as state) =
    next state
        |> then_ (parseTemplateParts isTagged [] [])
        |> andThen (TemplateLiteral >> finish token)


parseTemplateParts : Bool -> List Node -> List Node -> State -> Step { quasis : List Node, expressions : List Node }
parseTemplateParts isTagged quasis expressions state =
    case parseTemplateElement isTagged state of
        Good element after ->
            if is BackQuote after then
                next after
                    |> map (\_ -> { quasis = List.reverse (element :: quasis), expressions = List.reverse expressions })

            else if is Eof after then
                raise after.cursor.pos "Unterminated template literal" after

            else
                case parseSubstitution after of
                    Good expression end ->
                        parseTemplateParts isTagged (element :: quasis) (expression :: expressions) end

                    Bad error ->
                        Bad error

        Bad error ->
            Bad error


parseSubstitution : State -> Step Node
parseSubstitution =
    expect DollarBraceL
        >> then_ (withoutErrors (parseExpression NotFor))
        >> andThen (\expression -> expect BraceR >> map (\_ -> expression))


parseTemplateElement : Bool -> State -> Step Node
parseTemplateElement isTagged ({ config, token } as state) =
    let
        normalize =
            String.replace "\u{000D}\n" "\n" >> String.replace "\u{000D}" "\n"

        element raw cooked after =
            finish token (TemplateElement { raw = normalize raw, cooked = cooked, tail = is BackQuote after }) after
    in
    if token.type_ == InvalidTemplate then
        if isTagged then
            next state |> then_ (element token.value Nothing)

        else
            raise token.start "Bad escape sequence in untagged template literal" state

    else
        next state |> then_ (element (String.slice token.start token.end config.source) (Just token.value))



-- OBJECTS


{-| Parses an object literal, which turns out to be a pattern if an assignment follows, or a pattern.
-}
parseObject : Bool -> State -> Step Node
parseObject isPattern ({ config, token } as state) =
    let
        checkClash property defined =
            if isPattern then
                Good defined

            else
                Properties.checkClash property defined

        parseItem ( properties, defined ) =
            parseProperty isPattern
                >> andThen
                    (\property ->
                        checkClash property defined >> map (\more -> Continue ( property :: properties, more ))
                    )

        build ( properties, _ ) =
            if isPattern then
                ObjectPattern (List.reverse properties)

            else
                ObjectExpression (List.reverse properties)
    in
    next state
        |> then_
            (commaSeparated { close = BraceR, allowTrailingComma = config.ecmaVersion >= 5 }
                parseItem
                ( [], Properties.noneDefined )
            )
        |> andThen (build >> finish token)


{-| What is known of a property before its value. A shorthand value starts at `valueStart`, which is 0 in
an object that cannot become a pattern.
-}
type alias Head =
    { at : TokenInfo
    , isPattern : Bool
    , valueStart : Int
    , generator : Bool
    , async : Bool
    , containsEsc : Bool
    , key : Node
    , computed : Bool
    }


parseProperty : Bool -> State -> Step Node
parseProperty isPattern ({ config, token } as state) =
    if is Ellipsis state && config.ecmaVersion >= 9 then
        if isPattern then
            next state
                |> then_ parseIdentifier
                |> andThen (\argument -> checkNoComma >> then_ (finish token (RestElement argument)))

        else
            parseSpread state

    else
        (if config.ecmaVersion >= 6 && not isPattern then
            Eat.optional Star state

         else
            Good False state
        )
            |> andThen (parsePropertyHead isPattern token)
            |> andThen parsePropertyValue


parsePropertyHead : Bool -> TokenInfo -> Bool -> State -> Step Head
parsePropertyHead isPattern at generator state =
    let
        head isGenerator isAsync ( key, computed ) =
            { at = at
            , isPattern = isPattern
            , valueStart =
                if isPattern || state.errors /= Nothing then
                    at.start

                else
                    0
            , generator = isGenerator
            , async = isAsync
            , containsEsc = state.token.containsEsc
            , key = key
            , computed = computed
            }

        parseStar after =
            if state.config.ecmaVersion >= 9 then
                Eat.optional Star after

            else
                Good False after
    in
    parsePropertyName state
        |> andThen
            (\name after ->
                if
                    not (isPattern || generator || state.token.containsEsc)
                        && (state.config.ecmaVersion >= 8)
                        && isAsyncModifier name after
                then
                    parseStar after |> andThen (\isGenerator -> parsePropertyName >> map (head isGenerator True))

                else
                    Good (head generator False name) after
            )


{-| Whether the name just read is the modifier of the name that follows on the same line.
-}
isAsyncModifier : ( Node, Bool ) -> State -> Bool
isAsyncModifier ( key, computed ) state =
    let
        namesProperty =
            case state.token.type_ of
                Name ->
                    True

                Num ->
                    True

                StringToken ->
                    True

                BracketL ->
                    True

                Star ->
                    state.config.ecmaVersion >= 9

                keyword ->
                    Token.isKeyword keyword
    in
    not computed && isNamed "async" key && namesProperty && not (State.lineBreakBefore state)


parsePropertyValue : Head -> State -> Step Node
parsePropertyValue head state =
    let
        { at, isPattern, key, computed } =
            head

        isPlain =
            not (head.generator || head.async)

        property isMethod value =
            finish at
                (Property { kind = "init", method = isMethod, shorthand = False, computed = computed, key = key, value = value })
    in
    case state.token.type_ of
        Colon ->
            if not isPlain then
                unexpected state

            else if isPattern then
                next state |> then_ parseMaybeDefault |> andThen (property False)

            else
                next state |> then_ (parseMaybeAssign NotFor) |> andThen (property False)

        ParenL ->
            if isPattern || state.config.ecmaVersion < 6 then
                unexpected state

            else
                parseMethod { generator = head.generator, async = head.async, allowDirectSuper = False } state
                    |> andThen (property True)

        _ ->
            case ( computed, key.data ) of
                ( False, Identifier name ) ->
                    if (name == "get" || name == "set") && isAccessor head state then
                        if isPlain then
                            parseAccessor at name state

                        else
                            unexpected state

                    else if isPlain && state.config.ecmaVersion >= 6 then
                        parseShorthand head name state

                    else
                        unexpected state

                _ ->
                    unexpected state


{-| Whether `get` or `set` is no shorthand property itself.
-}
isAccessor : Head -> State -> Bool
isAccessor { isPattern, containsEsc } state =
    not (isPattern || containsEsc)
        && (state.config.ecmaVersion >= 5)
        && not (is Comma state || is BraceR state || is Eq state)


parseAccessor : TokenInfo -> String -> State -> Step Node
parseAccessor at kind =
    let
        build key computed value =
            Property { kind = kind, method = False, shorthand = False, computed = computed, key = key, value = value }

        parseValue ( key, computed ) =
            parseMethod { generator = False, async = False, allowDirectSuper = False }
                >> andThen
                    (\value ->
                        Properties.checkAccessor kind value >> then_ (finish at (build key computed value))
                    )
    in
    parsePropertyName >> andThen parseValue


parseShorthand : Head -> String -> State -> Step Node
parseShorthand { at, isPattern, valueStart, key } name state =
    let
        noteAwait ({ seen } as after) =
            if name == "await" && seen.awaitIdentAt == 0 then
                setSeen { seen | awaitIdentAt = valueStart } after

            else
                after

        parseValue after =
            case after.errors of
                Just errors ->
                    if not (is Eq after) then
                        Good key after

                    else if errors.shorthandAssign < 0 then
                        parseDefault at key (setErrors (Just { errors | shorthandAssign = after.token.start }) after)

                    else
                        parseDefault at key after

                Nothing ->
                    if isPattern then
                        parseDefault at key after

                    else
                        Good key after

        build value =
            Property { kind = "init", method = False, shorthand = True, computed = False, key = key, value = value }
    in
    Names.checkUnreserved name key state
        |> then_ (noteAwait >> parseValue)
        |> andThen (build >> finish at)


{-| Parses the name of a property or class element, and whether it is computed.
-}
parsePropertyName : State -> Step ( Node, Bool )
parsePropertyName state =
    case state.token.type_ of
        BracketL ->
            if state.config.ecmaVersion >= 6 then
                next state
                    |> then_ (parseAssign NotFor)
                    |> andThen (\key -> expect BracketR >> map (\_ -> ( key, True )))

            else
                unexpected state

        Num ->
            parseLiteral state |> map (\key -> ( key, False ))

        StringToken ->
            parseLiteral state |> map (\key -> ( key, False ))

        _ ->
            parseName state |> map (\key -> ( key, False ))



-- BINDINGS


parseBindingAtom : State -> Step Node
parseBindingAtom ({ config, token } as state) =
    if is BracketL state && config.ecmaVersion >= 6 then
        next state
            |> then_ (parseBindingList { close = BracketR, element = Just, hole = Just Nothing, allowTrailingComma = True })
            |> andThen (ArrayPattern >> finish token)

    else if is BraceL state && config.ecmaVersion >= 6 then
        withoutErrors (parseObject True) state

    else
        parseIdentifier state


{-| Only array patterns have a hole.
-}
parseBindingList : { close : Token, element : Node -> a, hole : Maybe a, allowTrailingComma : Bool } -> State -> Step (List a)
parseBindingList { close, element, hole, allowTrailingComma } =
    let
        parseItem elements state =
            case hole of
                Just nothing ->
                    if is Comma state then
                        Good (Continue (nothing :: elements)) state

                    else
                        parseBinding elements state

                Nothing ->
                    parseBinding elements state

        parseBinding elements state =
            if allowTrailingComma && is close state then
                next state |> map (\_ -> Done elements)

            else if is Ellipsis state then
                parseRestBinding state
                    |> andThen
                        (\rest -> checkNoComma >> then_ (expect close) >> map (\_ -> Done (element rest :: elements)))

            else
                parseMaybeDefault state |> map (\binding -> Continue (element binding :: elements))
    in
    commaSeparated { close = close, allowTrailingComma = False } parseItem [] >> map List.reverse


parseRestBinding : State -> Step Node
parseRestBinding ({ token } as state) =
    next state
        |> then_
            (\after ->
                if after.config.ecmaVersion == 6 && not (is Name after) then
                    unexpected after

                else
                    parseBindingAtom after
            )
        |> andThen (RestElement >> finish token)


{-| Parses a binding with its default value, if it has one.
-}
parseMaybeDefault : State -> Step Node
parseMaybeDefault state =
    parseBindingAtom state |> andThen (parseDefault state.token)


parseDefault : TokenInfo -> Node -> State -> Step Node
parseDefault at left state =
    if is Eq state && state.config.ecmaVersion >= 6 then
        next state
            |> then_ (parseAssign NotFor)
            |> andThen (\right -> finish at (AssignmentPattern { left = left, right = right }))

    else
        Good left state



-- FUNCTIONS


type FunctionKind
    = InExpression
    | Declared
      -- The body of an `if` statement or a label, which declares nothing.
    | Hanging
      -- May have no name.
    | ExportDefault


{-| Parses a function after its keyword.
-}
parseFunction : TokenInfo -> FunctionKind -> Bool -> State -> Step Node
parseFunction at kind async state =
    let
        parseGenerator =
            if not (is Star state) || state.config.ecmaVersion < 6 || (async && state.config.ecmaVersion < 9) then
                Good False state

            else if kind == Hanging then
                unexpected state

            else
                next state |> map (\_ -> True)

        parseId generator after =
            if kind == InExpression || (kind == ExportDefault && not (is Name after)) then
                Good Nothing after

            else
                parseIdentifier after
                    |> andThen (\id -> declareFunction kind (generator || async) id >> map (\_ -> Just id))
    in
    parseGenerator
        |> andThen
            (\generator ->
                parseId generator
                    >> andThen
                        (parseFunctionRest at { inExpression = kind == InExpression, async = async, generator = generator })
            )


declareFunction : FunctionKind -> Bool -> Node -> State -> Step ()
declareFunction kind isSpecial id state =
    if kind == Hanging then
        Good () state

    else if state.parsing.strict || isSpecial then
        checkTarget (Scope.strictFunctionBinding state) id state

    else
        checkTarget FunctionName id state


parseFunctionRest : TokenInfo -> { inExpression : Bool, async : Bool, generator : Bool } -> Maybe Node -> State -> Step Node
parseFunctionRest at { inExpression, async, generator } declaredId state =
    let
        parseOwnId after =
            if inExpression && is Name after then
                parseIdentifier after |> map Just

            else
                Good declaredId after

        wrap =
            if inExpression then
                FunctionExpression

            else
                FunctionDeclaration

        build id params body =
            wrap { id = id, generator = generator, async = async, expression = False, params = params, body = body }
    in
    forgetSeen state
        |> Scope.enter
            (FunctionScope { async = async, generator = generator, arrow = False, allowSuper = False, allowDirectSuper = False })
        |> parseOwnId
        |> andThen
            (\id ->
                parseFunctionParams
                    >> andThen
                        (\params ->
                            parseFunctionBody { start = at.start, id = id, params = params, uniqueParams = False }
                                >> andThen (\body -> setSeen state.seen >> finish at (build id params body))
                        )
            )


parseFunctionParams : State -> Step (List Node)
parseFunctionParams state =
    expect ParenL state
        |> then_
            (parseBindingList
                { close = ParenR, element = identity, hole = Nothing, allowTrailingComma = state.config.ecmaVersion >= 8 }
            )
        |> andThen (\params -> Eat.checkDefaultValues >> map (\_ -> params))


{-| Parses the parameters and body of an object or class method.
-}
parseMethod : { generator : Bool, async : Bool, allowDirectSuper : Bool } -> State -> Step Node
parseMethod { generator, async, allowDirectSuper } ({ token } as state) =
    let
        build params body =
            FunctionExpression
                { id = Nothing, generator = generator, async = async, expression = False, params = params, body = body }
    in
    forgetSeen state
        |> Scope.enter
            (FunctionScope
                { async = async, generator = generator, arrow = False, allowSuper = True, allowDirectSuper = allowDirectSuper }
            )
        |> parseFunctionParams
        |> andThen
            (\params ->
                parseFunctionBody { start = token.start, id = Nothing, params = params, uniqueParams = True }
                    >> andThen (\body -> setSeen state.seen >> finish token (build params body))
            )


{-| Parses an arrow function after its arrow. The parameters were parsed as expressions.
-}
parseArrow : TokenInfo -> List Node -> Bool -> ForInit -> State -> Step Node
parseArrow at expressions async init state =
    let
        parseBody params after =
            if is BraceL after then
                parseFunctionBody { start = at.start, id = Nothing, params = params, uniqueParams = True } after

            else
                parseAssign init after
                    |> andThen
                        (\body ->
                            Patterns.checkParams { allowDuplicates = False } params >> then_ (Scope.exit >> Good body)
                        )

        build isExpression params body =
            ArrowFunctionExpression
                { id = Nothing, generator = False, async = async, expression = isExpression, params = params, body = body }
    in
    forgetSeen state
        |> Scope.enter
            (FunctionScope { async = async, generator = False, arrow = True, allowSuper = False, allowDirectSuper = False })
        |> Patterns.toAssignableParams expressions
        |> andThen
            (\params after ->
                parseBody params after
                    |> andThen (\body -> setSeen state.seen >> finish at (build (not (is BraceL after)) params body))
            )


{-| Parses a function's body. It checks the parameters too: a directive in the body decides the mode they
are read in.
-}
parseFunctionBody : { start : Int, id : Maybe Node, params : List Node, uniqueParams : Bool } -> State -> Step Node
parseFunctionBody { start, id, params, uniqueParams } ({ config, parsing, token } as state) =
    let
        isSimple =
            List.all isIdentifier params

        isNonSimple =
            config.ecmaVersion >= 7 && not isSimple

        useStrict =
            (not parsing.strict || isNonSimple) && Lookahead.strictDirective token.end config

        allowDuplicates =
            isSimple && not (parsing.strict || useStrict || uniqueParams)

        checkId after =
            case ( after.parsing.strict, id ) of
                ( True, Just name ) ->
                    checkTarget Outside name after

                _ ->
                    Good () after

        parseBody =
            Patterns.checkParams { allowDuplicates = allowDuplicates } params
                >> then_ checkId
                >> then_ (parseBraces { restoresSloppy = useStrict && not parsing.strict })
    in
    if useStrict && isNonSimple then
        raise start "Illegal 'use strict' directive in function with non-simple parameter list" state

    else
        setStrict (parsing.strict || useStrict) state
            |> withoutErrors (Labels.reset parseBody)
            |> andThen (\body -> Scope.exit >> finish token (BlockStatement (Directives.adapt config body)))



-- CLASSES


{-| Parses a class declaration, whose name may be missing in a default export.
-}
parseClassDeclaration : { needsName : Bool } -> State -> Step Node
parseClassDeclaration { needsName } state =
    let
        parseTail id after =
            if needsName && id == Nothing then
                unexpected after

            else
                parseClassTail state.parsing.strict after
                    |> andThen
                        (\( superClass, body ) ->
                            finish state.token (ClassDeclaration { id = id, superClass = superClass, body = body })
                        )
    in
    startClass Lexical state |> andThen parseTail


parseClassExpression : State -> Step Node
parseClassExpression state =
    startClass Outside state
        |> andThen
            (\id ->
                parseClassTail state.parsing.strict
                    >> andThen
                        (\( superClass, body ) ->
                            finish state.token (ClassExpression { id = id, superClass = superClass, body = body })
                        )
            )


{-| Parses the name of a class after its keyword, and begins strict mode.
-}
startClass : Binding -> State -> Step (Maybe Node)
startClass binding =
    let
        parseId state =
            if is Name state then
                parseIdentifier state |> andThen (\id -> checkTarget binding id >> map (\_ -> Just id))

            else
                Good Nothing state
    in
    next >> then_ (setStrict True >> parseId)


setStrict : Bool -> State -> State
setStrict strict ({ parsing } as state) =
    if parsing.strict == strict then
        state

    else
        setParsing { parsing | strict = strict } state


{-| Parses a class after its name.
-}
parseClassTail : Bool -> State -> Step ( Maybe Node, Node )
parseClassTail wasStrict =
    let
        parseBody superClass state =
            expect BraceL (PrivateNames.enterClassBody state)
                |> then_ (parseClassElements { hasSuperClass = superClass /= Nothing, hadConstructor = False } [])
                |> andThen
                    (\elements ->
                        setStrict wasStrict
                            >> next
                            >> then_ (finish state.token (ClassBody elements))
                            >> andThen (\body -> PrivateNames.exitClassBody >> map (\_ -> ( superClass, body )))
                    )
    in
    ifEaten KwExtends (withoutErrors (parseExprSubscripts NotFor) >> map Just) (Good Nothing)
        >> andThen parseBody


parseClassElements : { hasSuperClass : Bool, hadConstructor : Bool } -> List Node -> State -> Step (List Node)
parseClassElements class elements state =
    case state.token.type_ of
        BraceR ->
            Good (List.reverse elements) state

        Semi ->
            next state |> then_ (parseClassElements class elements)

        _ ->
            case parseClassElement class.hasSuperClass state of
                Good element after ->
                    if not (isConstructor element) then
                        case PrivateNames.declareElement element after of
                            Good _ declared ->
                                parseClassElements class (element :: elements) declared

                            Bad error ->
                                Bad error

                    else if class.hadConstructor then
                        raise element.start "Duplicate constructor in the same class" after

                    else
                        parseClassElements { class | hadConstructor = True } (element :: elements) after

                Bad error ->
                    Bad error


isConstructor : Node -> Bool
isConstructor element =
    case element.data of
        MethodDefinition { kind } ->
            kind == "constructor"

        _ ->
            False


type alias Modifiers =
    { static : Bool, async : Bool, generator : Bool, kind : String }


{-| Parses an element. A modifier that no name follows is a name itself.
-}
parseClassElement : Bool -> State -> Step Node
parseClassElement hasSuperClass ({ config, token } as state) =
    let
        none =
            { static = False, async = False, generator = False, kind = "method" }

        parseRest =
            parseClassMember { at = token, hasSuperClass = hasSuperClass }

        parseStatic after =
            if is BraceL after && config.ecmaVersion >= 13 then
                next after |> then_ (parseStaticBlock token)

            else if startsElementName after || is Star after then
                parseAsyncModifier { none | static = True } after |> andThen parseNamed

            else
                parseRest none ( lastAsName "static" after, False ) after

        parseNamed ( modifiers, name ) =
            case name of
                Just key ->
                    parseRest modifiers ( key, False )

                Nothing ->
                    parseClassElementName >> andThen (parseRest modifiers)
    in
    if isContextual "static" state then
        next state |> then_ parseStatic

    else
        parseAsyncModifier none state |> andThen parseNamed


{-| The modifier just read, as a name.
-}
lastAsName : String -> State -> Node
lastAsName name { config, last } =
    State.finishAt last last config (Identifier name)


parseAsyncModifier : Modifiers -> State -> Step ( Modifiers, Maybe Node )
parseAsyncModifier modifiers state =
    if isContextual "async" state && state.config.ecmaVersion >= 8 then
        next state
            |> then_
                (\after ->
                    if (startsElementName after || is Star after) && not (canInsertSemicolon after) then
                        parseKindModifier { modifiers | async = True } after

                    else
                        Good ( modifiers, Just (lastAsName "async" after) ) after
                )

    else
        parseKindModifier modifiers state


{-| Parses the star of a generator, or `get` or `set`.
-}
parseKindModifier : Modifiers -> State -> Step ( Modifiers, Maybe Node )
parseKindModifier modifiers state =
    if is Star state && (state.config.ecmaVersion >= 9 || not modifiers.async) then
        next state |> map (\_ -> ( { modifiers | generator = True }, Nothing ))

    else if not modifiers.async && (isContextual "get" state || isContextual "set" state) then
        next state
            |> then_
                (\after ->
                    if startsElementName after then
                        Good ( { modifiers | kind = state.token.value }, Nothing ) after

                    else
                        Good ( modifiers, Just (lastAsName state.token.value after) ) after
                )

    else
        Good ( modifiers, Nothing ) state


startsElementName : State -> Bool
startsElementName { token } =
    case token.type_ of
        Name ->
            True

        PrivateId ->
            True

        Num ->
            True

        StringToken ->
            True

        BracketL ->
            True

        keyword ->
            Token.isKeyword keyword


parseClassElementName : State -> Step ( Node, Bool )
parseClassElementName ({ token } as state) =
    if token.type_ /= PrivateId then
        parsePropertyName state

    else if token.value == "constructor" then
        raise token.start "Classes can't have an element named '#constructor'" state

    else
        parsePrivateName state |> map (\key -> ( key, False ))


isKeyNamed : String -> ( Node, Bool ) -> Bool
isKeyNamed expected ( key, computed ) =
    case key.data of
        LiteralExpression (StringLiteral name) _ ->
            not computed && name == expected

        _ ->
            not computed && isNamed expected key


parseClassMember : { at : TokenInfo, hasSuperClass : Bool } -> Modifiers -> ( Node, Bool ) -> State -> Step Node
parseClassMember member modifiers name state =
    if
        (state.config.ecmaVersion < 13)
            || is ParenL state
            || (modifiers.kind /= "method")
            || modifiers.generator
            || modifiers.async
    then
        parseClassMethod member modifiers name state

    else
        parseClassField member.at modifiers.static name state


parseClassMethod : { at : TokenInfo, hasSuperClass : Bool } -> Modifiers -> ( Node, Bool ) -> State -> Step Node
parseClassMethod { at, hasSuperClass } { static, async, generator, kind } (( key, computed ) as name) =
    let
        isClassConstructor =
            not static && isKeyNamed "constructor" name

        ownKind =
            if isClassConstructor then
                "constructor"

            else
                kind

        checkName =
            if isClassConstructor then
                if kind /= "method" then
                    raise key.start "Constructor can't have get/set modifier"

                else if generator then
                    raise key.start "Constructor can't be a generator"

                else if async then
                    raise key.start "Constructor can't be an async method"

                else
                    State.pass

            else if static && isKeyNamed "prototype" name then
                raise key.start "Classes may not have a static property named prototype"

            else
                State.pass

        build value =
            MethodDefinition { kind = ownKind, static = static, computed = computed, key = key, value = value }
    in
    checkName
        >> then_ (parseMethod { generator = generator, async = async, allowDirectSuper = isClassConstructor && hasSuperClass })
        >> andThen (\value -> Properties.checkAccessor ownKind value >> then_ (finish at (build value)))


parseClassField : TokenInfo -> Bool -> ( Node, Bool ) -> State -> Step Node
parseClassField at static (( key, computed ) as name) state =
    let
        parseValue =
            Scope.enter FieldInitScope
                >> parseAssign NotFor
                >> andThen (\value -> Scope.exit >> Good (Just value))

        build value =
            PropertyDefinition { static = static, computed = computed, key = key, value = value }
    in
    if isKeyNamed "constructor" name then
        raise key.start "Classes can't have a field named 'constructor'" state

    else if static && isKeyNamed "prototype" name then
        raise key.start "Classes can't have a static field named 'prototype'" state

    else
        ifEaten Eq parseValue (Good Nothing) state
            |> andThen (\value -> semicolon >> then_ (finish at (build value)))


{-| Parses `static { .. }` after its opening brace.
-}
parseStaticBlock : TokenInfo -> State -> Step Node
parseStaticBlock at =
    let
        parseBody =
            parseStatements isBraceR [] >> andThen (\body -> next >> map (\_ -> body))
    in
    Scope.enter StaticBlockScope
        >> withoutErrors (Labels.reset parseBody)
        >> andThen (\body -> Scope.exit >> finish at (StaticBlock body))



-- STATEMENTS


{-| Whose single-statement body is being parsed. Declarations are allowed in a statement list only.
-}
type StatementContext
    = InList
    | InIf
    | InLabel
      -- A loop, `with`, or a label inside one of the others.
    | InOther


{-| Parses a statement of a list. Import and export declarations are only valid at the top level, which
handles them itself.
-}
parseStatement : State -> Step Node
parseStatement =
    parseStatementIn InList


parseStatements : (Token -> Bool) -> List Node -> State -> Step (List Node)
parseStatements isEnd statements state =
    if isEnd state.token.type_ then
        Good (List.reverse statements) state

    else
        case parseStatement state of
            Good statement after ->
                parseStatements isEnd (statement :: statements) after

            Bad error ->
                Bad error


isBraceR : Token -> Bool
isBraceR token =
    token == BraceR


parseStatementIn : StatementContext -> State -> Step Node
parseStatementIn context ({ token, parsing, config } as before) =
    let
        state =
            setParsing { parsing | statementStart = token.start } before

        isBody =
            context /= InList
    in
    case token.type_ of
        Name ->
            if Lookahead.isLet isBody state then
                parseVarStatement "let" isBody state

            else
                parseNameStatement context state

        BraceL ->
            parseBlock state

        Semi ->
            next state |> then_ (finish token EmptyStatement)

        KwBreak ->
            parseJump { isBreak = True } state

        KwContinue ->
            parseJump { isBreak = False } state

        KwDebugger ->
            next state |> then_ semicolon |> then_ (finish token DebuggerStatement)

        KwDo ->
            parseDoStatement state

        KwFor ->
            parseForStatement state

        KwFunction ->
            if not isBody then
                next state |> then_ (parseFunction token Declared False)

            else if config.ecmaVersion >= 6 && (parsing.strict || context == InOther) then
                unexpected state

            else
                next state |> then_ (parseFunction token Hanging False)

        KwClass ->
            if isBody then
                unexpected state

            else
                parseClassDeclaration { needsName = True } state

        KwIf ->
            parseIfStatement state

        KwReturn ->
            parseReturnStatement state

        KwSwitch ->
            parseSwitchStatement state

        KwThrow ->
            parseThrowStatement state

        KwTry ->
            parseTryStatement state

        KwConst ->
            parseVarStatement "const" isBody state

        KwVar ->
            parseVarStatement "var" isBody state

        KwWhile ->
            parseWhileStatement state

        KwWith ->
            parseWithStatement state

        KwExport ->
            raiseNested state

        KwImport ->
            if Lookahead.isImportExpression state then
                parseExpressionStatement state

            else
                raiseNested state

        _ ->
            parseExpressionStatement state


raiseNested : State -> Step a
raiseNested state =
    raise state.token.start "'import' and 'export' may only appear at the top level" state


parseExpressionStatement : State -> Step Node
parseExpressionStatement state =
    parseExpression NotFor state |> andThen (finishExpressionStatement state.token)


finishExpressionStatement : TokenInfo -> Node -> State -> Step Node
finishExpressionStatement at expression =
    semicolon >> then_ (finish at (ExpressionStatement { expression = expression, directive = Nothing }))


{-| Parses the statements that start with a name and are no `let` declaration.
-}
parseNameStatement : StatementContext -> State -> Step Node
parseNameStatement context ({ token } as state) =
    let
        parseLabelOrExpression expression after =
            case ( is Colon after, expression.data ) of
                ( True, Identifier name ) ->
                    next after |> then_ (parseLabeledStatement context token expression name)

                _ ->
                    finishExpressionStatement token expression after
    in
    if Lookahead.isAsyncFunction state then
        if context == InList then
            next state |> then_ next |> then_ (parseFunction token Declared True)

        else
            unexpected state

    else
        case Lookahead.usingKind False state of
            Just kind ->
                parseUsingStatement kind (context /= InList) state

            Nothing ->
                parseExpression NotFor state |> andThen parseLabelOrExpression


parseLabeledStatement : StatementContext -> TokenInfo -> Node -> String -> State -> Step Node
parseLabeledStatement context at id name =
    let
        bodyContext =
            if context == InList || context == InLabel then
                InLabel

            else
                InOther
    in
    Labels.name id name (parseStatementIn bodyContext)
        >> andThen (\body -> finish at (LabeledStatement { label = id, body = body }))


parseJump : { isBreak : Bool } -> State -> Step Node
parseJump { isBreak } ({ token } as state) =
    let
        parseTarget after =
            if is Semi after || canInsertSemicolon after then
                semicolon after |> map (\_ -> Nothing)

            else if is Name after then
                parseName after |> andThen (\target -> semicolon >> map (\_ -> Just target))

            else
                unexpected after

        nameOf target =
            case target.data of
                Identifier name ->
                    Just name

                _ ->
                    Nothing

        check target after =
            if not (Labels.canJump { isBreak = isBreak } (Maybe.andThen nameOf target) after) then
                raise token.start ("Unsyntactic " ++ token.value) after

            else if isBreak then
                finish token (BreakStatement target) after

            else
                finish token (ContinueStatement target) after
    in
    next state |> then_ parseTarget |> andThen check



-- COMPOUND STATEMENTS


parseBlock : State -> Step Node
parseBlock state =
    Scope.enter BlockScope state
        |> parseBraces { restoresSloppy = False }
        |> andThen (\body -> Scope.exit >> finish state.token (BlockStatement body))


{-| Parses the statements in braces. `restoresSloppy` ends the strict mode of a function body before the
token behind it is read.
-}
parseBraces : { restoresSloppy : Bool } -> State -> Step (List Node)
parseBraces { restoresSloppy } =
    let
        restoreMode state =
            if restoresSloppy then
                setStrict False state

            else
                state
    in
    expect BraceL
        >> then_ (parseStatements isBraceR [])
        >> andThen (\statements -> restoreMode >> next >> map (\_ -> statements))


parseLoopBody : State -> Step Node
parseLoopBody =
    Labels.enclose LoopLabel (parseStatementIn InOther)


parseDoStatement : State -> Step Node
parseDoStatement ({ config, token } as state) =
    let
        parseEnd =
            if config.ecmaVersion >= 6 then
                ifEaten Semi State.pass State.pass

            else
                semicolon
    in
    next state
        |> then_ parseLoopBody
        |> andThen
            (\body ->
                expect KwWhile
                    >> then_ parseParenExpression
                    >> andThen
                        (\test -> parseEnd >> then_ (finish token (DoWhileStatement { body = body, test = test })))
            )


parseWhileStatement : State -> Step Node
parseWhileStatement ({ token } as state) =
    next state
        |> then_ parseParenExpression
        |> andThen
            (\test ->
                parseLoopBody >> andThen (\body -> finish token (WhileStatement { test = test, body = body }))
            )


parseIfStatement : State -> Step Node
parseIfStatement ({ token } as state) =
    let
        build test consequent alternate =
            finish token (IfStatement { test = test, consequent = consequent, alternate = alternate })
    in
    next state
        |> then_ parseParenExpression
        |> andThen
            (\test ->
                parseStatementIn InIf
                    >> andThen
                        (\consequent ->
                            ifEaten KwElse (parseStatementIn InIf >> map Just) (Good Nothing)
                                >> andThen (build test consequent)
                        )
            )


parseReturnStatement : State -> Step Node
parseReturnStatement ({ token } as state) =
    let
        parseArgument after =
            if is Semi after || canInsertSemicolon after then
                semicolon after |> map (\_ -> Nothing)

            else
                parseExpression NotFor after
                    |> andThen (\argument -> semicolon >> map (\_ -> Just argument))
    in
    if Scope.inFunction state then
        next state |> then_ parseArgument |> andThen (ReturnStatement >> finish token)

    else
        raise token.start "'return' outside of function" state


parseSwitchStatement : State -> Step Node
parseSwitchStatement ({ token } as state) =
    let
        parseCases =
            Scope.enter SwitchScope
                >> parseSwitchCases False []
                >> andThen (\cases -> Scope.exit >> next >> map (\_ -> cases))
    in
    next state
        |> then_ parseParenExpression
        |> andThen
            (\discriminant ->
                expect BraceL
                    >> then_ (Labels.enclose SwitchLabel parseCases)
                    >> andThen
                        (\cases -> finish token (SwitchStatement { discriminant = discriminant, cases = cases }))
            )


parseSwitchCases : Bool -> List Node -> State -> Step (List Node)
parseSwitchCases sawDefault cases state =
    if is BraceR state then
        Good (List.reverse cases) state

    else if is KwDefault state && sawDefault then
        -- The error is raised behind the keyword.
        next state |> then_ (raise state.token.start "Multiple default clauses")

    else
        case parseSwitchCase state of
            Good switchCase after ->
                parseSwitchCases (sawDefault || is KwDefault state) (switchCase :: cases) after

            Bad error ->
                Bad error


parseSwitchCase : State -> Step Node
parseSwitchCase ({ token } as state) =
    let
        isEnd type_ =
            type_ == BraceR || type_ == KwCase || type_ == KwDefault
    in
    ifEaten KwCase (parseExpression NotFor >> map Just) (expect KwDefault >> map (\_ -> Nothing)) state
        |> andThen
            (\test ->
                expect Colon
                    >> then_ (parseStatements isEnd [])
                    >> andThen (\consequent -> finish token (SwitchCase { test = test, consequent = consequent }))
            )


parseThrowStatement : State -> Step Node
parseThrowStatement ({ token } as state) =
    next state
        |> then_
            (\after ->
                if State.lineBreakBefore after then
                    raise after.last.end "Illegal newline after throw" after

                else
                    parseExpression NotFor after
            )
        |> andThen (\argument -> semicolon >> then_ (finish token (ThrowStatement argument)))


parseTryStatement : State -> Step Node
parseTryStatement ({ token } as state) =
    let
        parseHandler after =
            if is KwCatch after then
                parseCatchClause after |> map Just

            else
                Good Nothing after

        build block handler finalizer =
            if handler == Nothing && finalizer == Nothing then
                raise token.start "Missing catch or finally clause"

            else
                finish token (TryStatement { block = block, handler = handler, finalizer = finalizer })
    in
    next state
        |> then_ parseBlock
        |> andThen
            (\block ->
                parseHandler
                    >> andThen
                        (\handler ->
                            ifEaten KwFinally (parseBlock >> map Just) (Good Nothing) >> andThen (build block handler)
                        )
            )


parseCatchClause : State -> Step Node
parseCatchClause ({ token } as state) =
    let
        declare param =
            if isIdentifier param then
                Scope.enter SimpleCatchScope >> checkPattern SimpleCatch param

            else
                Scope.enter BlockScope >> checkPattern Lexical param

        parseParam =
            parseBindingAtom
                >> andThen (\param -> declare param >> then_ (expect ParenR) >> map (\_ -> Just param))

        withoutParam after =
            if after.config.ecmaVersion >= 10 then
                Good Nothing (Scope.enter BlockScope after)

            else
                unexpected after
    in
    next state
        |> then_ (ifEaten ParenL parseParam withoutParam)
        |> andThen
            (\param after ->
                parseBraces { restoresSloppy = False } after
                    |> andThen (BlockStatement >> finish after.token)
                    |> andThen (\body -> Scope.exit >> finish token (CatchClause { param = param, body = body }))
            )


parseWithStatement : State -> Step Node
parseWithStatement ({ token } as state) =
    if state.parsing.strict then
        raise token.start "'with' in strict mode" state

    else
        next state
            |> then_ parseParenExpression
            |> andThen
                (\object ->
                    parseStatementIn InOther
                        >> andThen (\body -> finish token (WithStatement { object = object, body = body }))
                )



-- DECLARATIONS


parseVarStatement : String -> Bool -> State -> Step Node
parseVarStatement kind isBody state =
    if isBody && kind /= "var" then
        unexpected state

    else
        next state |> then_ (parseDeclarations state.token kind)


parseDeclarations : TokenInfo -> String -> State -> Step Node
parseDeclarations at kind =
    parseVar NotFor kind []
        >> andThen
            (\declarations ->
                semicolon >> then_ (finish at (VariableDeclaration { kind = kind, declarations = declarations }))
            )


parseUsingStatement : String -> Bool -> State -> Step Node
parseUsingStatement kind isBody ({ token } as state) =
    if not (Scope.allowUsing state) then
        raise token.start
            "Using declaration cannot appear in the top level when source type is `script` or in the bare case statement"
            state

    else if isBody then
        raise token.start "Using declaration is not allowed in single-statement positions" state

    else if kind == "using" then
        next state |> then_ (parseDeclarations token kind)

    else if Scope.canAwait state then
        next state |> then_ next |> then_ (parseDeclarations token kind)

    else
        raise token.start "Await using cannot appear outside of async function" state


isUsing : String -> Bool
isUsing kind =
    kind == "using" || kind == "await using"


{-| Parses the declarators after the keyword.
-}
parseVar : ForInit -> String -> List Node -> State -> Step (List Node)
parseVar init kind declarations state =
    case parseDeclarator init kind state of
        Good declarator after ->
            if is Comma after then
                case next after of
                    Good _ behind ->
                        parseVar init kind (declarator :: declarations) behind

                    Bad error ->
                        Bad error

            else
                Good (List.reverse (declarator :: declarations)) after

        Bad error ->
            Bad error


parseDeclarator : ForInit -> String -> State -> Step Node
parseDeclarator init kind ({ token } as state) =
    let
        binding =
            if kind == "var" then
                Var

            else
                Lexical

        checkMissing id after =
            if init /= NotFor && (is KwIn after || Lookahead.isOf after) then
                Good Nothing after

            else if not (isIdentifier id) then
                raise after.last.end "Complex binding patterns require an initialization value" after

            else if kind /= "var" && kind /= "let" then
                raise after.last.end ("Missing initializer in " ++ kind ++ " declaration") after

            else
                Good Nothing after
    in
    (if isUsing kind then
        parseIdentifier state

     else
        parseBindingAtom state
    )
        |> andThen
            (\id ->
                checkPattern binding id
                    >> then_ (ifEaten Eq (parseAssign init >> map Just) (checkMissing id))
                    >> andThen (\value -> finish token (VariableDeclarator { id = id, init = value }))
            )



-- FOR STATEMENTS


{-| A `for` statement up to its opening parenthesis: its first token, and where `await` was.
-}
type alias ForStart =
    { at : TokenInfo, awaitAt : Maybe Int }


{-| Tells apart `for (init; test; update)`, `for (left in right)` and `for (left of right)`.
-}
parseForStatement : State -> Step Node
parseForStatement ({ token } as state) =
    let
        parseAwaitKeyword after =
            if isContextual "await" after && after.config.ecmaVersion >= 9 && Scope.canAwait after then
                next after |> map (\_ -> Just after.token.start)

            else
                Good Nothing after

        parseRest awaitAt =
            Scope.enter BlockScope
                >> Labels.enclose LoopLabel (expect ParenL >> then_ (parseForHead { at = token, awaitAt = awaitAt }))
                >> andThen (\node -> Scope.exit >> Good node)
    in
    next state |> then_ parseAwaitKeyword |> andThen parseRest


parseForHead : ForStart -> State -> Step Node
parseForHead start ({ token } as state) =
    let
        nextIfAwait after =
            if Scope.canAwait after then
                next after

            else
                raise after.token.start "Await using cannot appear outside of async function" after
    in
    if token.type_ == Semi then
        checkNotForAwait start state |> then_ (parseFor start Nothing)

    else if token.type_ == KwVar || token.type_ == KwConst || Lookahead.isLet False state then
        next state |> then_ (parseForDeclaration start token token.value)

    else
        case Lookahead.usingKind True state of
            Just "using" ->
                next state |> then_ (parseForDeclaration start token "using")

            Just kind ->
                next state |> then_ nextIfAwait |> then_ (parseForDeclaration start token kind)

            Nothing ->
                parseForExpression start state


checkNotForAwait : ForStart -> State -> Step ()
checkNotForAwait { awaitAt } =
    case awaitAt of
        Just pos ->
            unexpectedAt pos

        Nothing ->
            State.pass


parseForDeclaration : ForStart -> TokenInfo -> String -> State -> Step Node
parseForDeclaration start at kind =
    let
        parseRest declarations state =
            let
                left =
                    State.finishAt at state.last state.config (VariableDeclaration { kind = kind, declarations = declarations })
            in
            case ( declarations, is KwIn state || Lookahead.isOf state ) of
                ( [ declarator ], True ) ->
                    if not (is KwIn state) then
                        parseForIn start left state

                    else if isUsing kind && not (hasInit declarator) then
                        raise state.token.start "Using declaration is not allowed in for-in loops" state

                    else
                        checkNotForAwait start state |> then_ (parseForIn start left)

                _ ->
                    checkNotForAwait start state |> then_ (parseFor start (Just left))
    in
    parseVar ForHead kind [] >> andThen parseRest


hasInit : Node -> Bool
hasInit node =
    case node.data of
        VariableDeclarator { init } ->
            init /= Nothing

        _ ->
            False


parseForExpression : ForStart -> State -> Step Node
parseForExpression start ({ token } as state) =
    let
        parseLeft =
            if start.awaitAt == Nothing then
                parseExpression ForHead

            else
                parseExprSubscripts ForAwaitHead

        parseWithPattern left errors =
            Patterns.toAssignable False (Just errors) left
                >> andThen
                    (\pattern -> checkPattern Assignment pattern >> then_ (parseForIn start pattern))

        -- `for (async of` could start an arrow function.
        startsAsyncArrow left =
            (start.awaitAt == Nothing)
                && (state.config.ecmaVersion >= 8)
                && (left.start == token.start)
                && not token.containsEsc
                && isNamed "async" left
    in
    withErrors parseLeft state
        |> andThen
            (\( left, errors ) after ->
                if is KwIn after then
                    checkNotForAwait start after |> then_ (parseWithPattern left errors)

                else if not (Lookahead.isOf after) then
                    Eat.checkExpressionErrors errors after
                        |> then_ (checkNotForAwait start)
                        |> then_ (parseFor start (Just left))

                else if startsAsyncArrow left then
                    unexpected after

                else if isContextual "let" state then
                    raise left.start "The left-hand side of a for-of loop may not start with 'let'." after

                else
                    parseWithPattern left errors after
            )


parseFor : ForStart -> Maybe Node -> State -> Step Node
parseFor { at } init =
    let
        parseUnless end state =
            if is end state then
                Good Nothing state

            else
                parseExpression NotFor state |> map Just

        build test update body =
            finish at (ForStatement { init = init, test = test, update = update, body = body })
    in
    expect Semi
        >> then_ (parseUnless Semi)
        >> andThen
            (\test ->
                expect Semi
                    >> then_ (parseUnless ParenR)
                    >> andThen
                        (\update ->
                            expect ParenR >> then_ (parseStatementIn InOther) >> andThen (build test update)
                        )
            )


parseForIn : ForStart -> Node -> State -> Step Node
parseForIn { at, awaitAt } left state =
    let
        isForIn =
            is KwIn state

        kind =
            if isForIn then
                "for-in"

            else
                "for-of"

        parseRight =
            if isForIn then
                parseExpression NotFor

            else
                parseAssign NotFor

        build right body =
            if isForIn then
                ForInStatement { left = left, right = right, body = body }

            else
                ForOfStatement { await = awaitAt /= Nothing, left = left, right = right, body = body }

        checkInitializer after =
            State.failIf (hasForbiddenInitializer isForIn left after)
                left.start
                (kind ++ " loop variable declaration may not have an initializer")
                after
    in
    next state
        |> then_ checkInitializer
        |> then_ parseRight
        |> andThen
            (\right ->
                expect ParenR >> then_ (parseStatementIn InOther) >> andThen (build right >> finish at)
            )


hasForbiddenInitializer : Bool -> Node -> State -> Bool
hasForbiddenInitializer isForIn left state =
    case left.data of
        VariableDeclaration { kind, declarations } ->
            let
                -- ES2017 allows `for (var name = value in object)` in sloppy mode.
                isAllowed id =
                    isForIn && kind == "var" && isIdentifier id && state.config.ecmaVersion >= 8 && not state.parsing.strict

                isForbidden declarator =
                    case declarator.data of
                        VariableDeclarator { id, init } ->
                            init /= Nothing && not (isAllowed id)

                        _ ->
                            False
            in
            List.any isForbidden (List.take 1 declarations)

        _ ->
            False
