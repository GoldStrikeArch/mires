module Token exposing
    ( Token(..)
    , beforeExpr
    , fromKeyword
    , isAssign
    , isKeyword
    , isLoop
    , isPrefix
    , logicalAndPrecedence
    , precedence
    , startsExpr
    , word
    )

{-| Token types and their properties.
-}

import Dict exposing (Dict)


type Token
    = Num
    | RegExp
    | StringToken
    | Name
    | PrivateId
    | Eof
    | BracketL
    | BracketR
    | BraceL
    | BraceR
    | ParenL
    | ParenR
    | Comma
    | Semi
    | Colon
    | Dot
    | Question
    | QuestionDot
    | Arrow
    | Template
    | InvalidTemplate
    | Ellipsis
    | BackQuote
    | DollarBraceL
    | Eq
    | Assign
    | IncDec
    | Prefix
    | LogicalOr
    | LogicalAnd
    | BitwiseOr
    | BitwiseXor
    | BitwiseAnd
    | Equality
    | Relational
    | BitShift
    | PlusMin
    | Modulo
    | Star
    | Slash
    | StarStar
    | Coalesce
    | KwBreak
    | KwCase
    | KwCatch
    | KwContinue
    | KwDebugger
    | KwDefault
    | KwDo
    | KwElse
    | KwFinally
    | KwFor
    | KwFunction
    | KwIf
    | KwReturn
    | KwSwitch
    | KwThrow
    | KwTry
    | KwVar
    | KwConst
    | KwWhile
    | KwWith
    | KwNew
    | KwThis
    | KwSuper
    | KwClass
    | KwExtends
    | KwExport
    | KwImport
    | KwNull
    | KwTrue
    | KwFalse
    | KwIn
    | KwInstanceof
    | KwTypeof
    | KwVoid
    | KwDelete


{-| The word of a keyword.
-}
word : Token -> Maybe String
word token =
    case token of
        KwBreak ->
            Just "break"

        KwCase ->
            Just "case"

        KwCatch ->
            Just "catch"

        KwContinue ->
            Just "continue"

        KwDebugger ->
            Just "debugger"

        KwDefault ->
            Just "default"

        KwDo ->
            Just "do"

        KwElse ->
            Just "else"

        KwFinally ->
            Just "finally"

        KwFor ->
            Just "for"

        KwFunction ->
            Just "function"

        KwIf ->
            Just "if"

        KwReturn ->
            Just "return"

        KwSwitch ->
            Just "switch"

        KwThrow ->
            Just "throw"

        KwTry ->
            Just "try"

        KwVar ->
            Just "var"

        KwConst ->
            Just "const"

        KwWhile ->
            Just "while"

        KwWith ->
            Just "with"

        KwNew ->
            Just "new"

        KwThis ->
            Just "this"

        KwSuper ->
            Just "super"

        KwClass ->
            Just "class"

        KwExtends ->
            Just "extends"

        KwExport ->
            Just "export"

        KwImport ->
            Just "import"

        KwNull ->
            Just "null"

        KwTrue ->
            Just "true"

        KwFalse ->
            Just "false"

        KwIn ->
            Just "in"

        KwInstanceof ->
            Just "instanceof"

        KwTypeof ->
            Just "typeof"

        KwVoid ->
            Just "void"

        KwDelete ->
            Just "delete"

        _ ->
            Nothing


isKeyword : Token -> Bool
isKeyword token =
    word token /= Nothing


{-| The token of a keyword.
-}
fromKeyword : String -> Maybe Token
fromKeyword text =
    Dict.get text byKeyword


byKeyword : Dict String Token
byKeyword =
    [ KwBreak
    , KwCase
    , KwCatch
    , KwContinue
    , KwDebugger
    , KwDefault
    , KwDo
    , KwElse
    , KwFinally
    , KwFor
    , KwFunction
    , KwIf
    , KwReturn
    , KwSwitch
    , KwThrow
    , KwTry
    , KwVar
    , KwConst
    , KwWhile
    , KwWith
    , KwNew
    , KwThis
    , KwSuper
    , KwClass
    , KwExtends
    , KwExport
    , KwImport
    , KwNull
    , KwTrue
    , KwFalse
    , KwIn
    , KwInstanceof
    , KwTypeof
    , KwVoid
    , KwDelete
    ]
        |> List.filterMap (\token -> Maybe.map (\text -> ( text, token )) (word token))
        |> Dict.fromList


{-| Whether an expression may follow, so that a slash starts a regular expression.
-}
beforeExpr : Token -> Bool
beforeExpr token =
    case token of
        BracketL ->
            True

        BraceL ->
            True

        ParenL ->
            True

        Comma ->
            True

        Semi ->
            True

        Colon ->
            True

        Question ->
            True

        Arrow ->
            True

        Ellipsis ->
            True

        DollarBraceL ->
            True

        Eq ->
            True

        Assign ->
            True

        Prefix ->
            True

        LogicalOr ->
            True

        LogicalAnd ->
            True

        BitwiseOr ->
            True

        BitwiseXor ->
            True

        BitwiseAnd ->
            True

        Equality ->
            True

        Relational ->
            True

        BitShift ->
            True

        PlusMin ->
            True

        Modulo ->
            True

        Star ->
            True

        Slash ->
            True

        StarStar ->
            True

        Coalesce ->
            True

        KwCase ->
            True

        KwDefault ->
            True

        KwDo ->
            True

        KwElse ->
            True

        KwReturn ->
            True

        KwThrow ->
            True

        KwNew ->
            True

        KwExtends ->
            True

        KwIn ->
            True

        KwInstanceof ->
            True

        KwTypeof ->
            True

        KwVoid ->
            True

        KwDelete ->
            True

        _ ->
            False


{-| Whether the token can start an expression, or continue one like the inside of a string.
-}
startsExpr : Token -> Bool
startsExpr token =
    case token of
        Num ->
            True

        RegExp ->
            True

        StringToken ->
            True

        Name ->
            True

        PrivateId ->
            True

        BracketL ->
            True

        BraceL ->
            True

        ParenL ->
            True

        BackQuote ->
            True

        DollarBraceL ->
            True

        IncDec ->
            True

        Prefix ->
            True

        PlusMin ->
            True

        KwFunction ->
            True

        KwNew ->
            True

        KwThis ->
            True

        KwSuper ->
            True

        KwClass ->
            True

        KwImport ->
            True

        KwNull ->
            True

        KwTrue ->
            True

        KwFalse ->
            True

        KwTypeof ->
            True

        KwVoid ->
            True

        KwDelete ->
            True

        _ ->
            False


isPrefix : Token -> Bool
isPrefix token =
    case token of
        IncDec ->
            True

        Prefix ->
            True

        PlusMin ->
            True

        KwTypeof ->
            True

        KwVoid ->
            True

        KwDelete ->
            True

        _ ->
            False


isAssign : Token -> Bool
isAssign token =
    token == Eq || token == Assign


isLoop : Token -> Bool
isLoop token =
    token == KwDo || token == KwFor || token == KwWhile


logicalAndPrecedence : Int
logicalAndPrecedence =
    2


{-| The precedence of a binary operator, or 0.
-}
precedence : Token -> Int
precedence token =
    case token of
        LogicalOr ->
            1

        LogicalAnd ->
            logicalAndPrecedence

        BitwiseOr ->
            3

        BitwiseXor ->
            4

        BitwiseAnd ->
            5

        Equality ->
            6

        Relational ->
            7

        BitShift ->
            8

        PlusMin ->
            9

        Modulo ->
            10

        Star ->
            10

        Slash ->
            10

        Coalesce ->
            1

        KwIn ->
            7

        KwInstanceof ->
            7

        _ ->
            0
