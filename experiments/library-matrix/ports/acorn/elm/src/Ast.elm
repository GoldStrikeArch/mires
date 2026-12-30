module Ast exposing
    ( Data(..)
    , Field(..)
    , Function
    , Literal(..)
    , Location
    , Node
    , Position
    , RegExp
    , fields
    , isIdentifier
    , isNamed
    , ordinal
    , typeNames
    )

{-| The ESTree nodes. Positions count UTF-16 units.
-}

import Array exposing (Array)


type alias Position =
    { line : Int, column : Int }


type alias Location =
    { start : Position, end : Position }


{-| The location and the range are there if the options ask for them.
-}
type alias Node =
    { start : Int
    , end : Int
    , loc : Maybe Location
    , range : Maybe ( Int, Int )
    , data : Data
    }


type Literal
    = NullLiteral
    | BooleanLiteral Bool
    | NumberLiteral Float
    | StringLiteral String
      -- The decimal digits.
    | BigIntLiteral String
    | RegExpLiteral RegExp


{-| The index counts the regular expressions of the source: whether the host accepts them is answered in
that order.
-}
type alias RegExp =
    { pattern : String, flags : String, index : Int }


type alias Function =
    { id : Maybe Node
    , generator : Bool
    , async : Bool
    , expression : Bool
    , params : List Node
    , body : Node
    }


type Data
    = Program { sourceType : String, body : List Node }
    | BlockStatement (List Node)
    | StaticBlock (List Node)
    | EmptyStatement
    | DebuggerStatement
    | ExpressionStatement { expression : Node, directive : Maybe String }
    | IfStatement { test : Node, consequent : Node, alternate : Maybe Node }
    | LabeledStatement { label : Node, body : Node }
    | BreakStatement (Maybe Node)
    | ContinueStatement (Maybe Node)
    | WithStatement { object : Node, body : Node }
    | SwitchStatement { discriminant : Node, cases : List Node }
    | SwitchCase { test : Maybe Node, consequent : List Node }
    | ReturnStatement (Maybe Node)
    | ThrowStatement Node
    | TryStatement { block : Node, handler : Maybe Node, finalizer : Maybe Node }
    | CatchClause { param : Maybe Node, body : Node }
    | WhileStatement { test : Node, body : Node }
    | DoWhileStatement { body : Node, test : Node }
    | ForStatement { init : Maybe Node, test : Maybe Node, update : Maybe Node, body : Node }
    | ForInStatement { left : Node, right : Node, body : Node }
    | ForOfStatement { await : Bool, left : Node, right : Node, body : Node }
    | VariableDeclaration { kind : String, declarations : List Node }
    | VariableDeclarator { id : Node, init : Maybe Node }
    | FunctionDeclaration Function
    | FunctionExpression Function
    | ArrowFunctionExpression Function
    | ClassDeclaration { id : Maybe Node, superClass : Maybe Node, body : Node }
    | ClassExpression { id : Maybe Node, superClass : Maybe Node, body : Node }
    | ClassBody (List Node)
    | MethodDefinition { kind : String, static : Bool, computed : Bool, key : Node, value : Node }
    | PropertyDefinition { static : Bool, computed : Bool, key : Node, value : Maybe Node }
    | ImportDeclaration { specifiers : List Node, source : Node, attributes : List Node }
    | ImportSpecifier { imported : Node, local : Node }
    | ImportDefaultSpecifier Node
    | ImportNamespaceSpecifier Node
    | ImportAttribute { key : Node, value : Node }
    | ExportNamedDeclaration { declaration : Maybe Node, specifiers : List Node, source : Maybe Node, attributes : List Node }
    | ExportSpecifier { local : Node, exported : Node }
    | ExportDefaultDeclaration Node
    | ExportAllDeclaration { exported : Maybe Node, source : Node, attributes : List Node }
    | Identifier String
    | PrivateIdentifier String
    | LiteralExpression Literal String
    | ThisExpression
    | Super
    | ArrayExpression (List (Maybe Node))
    | ObjectExpression (List Node)
    | Property { kind : String, method : Bool, shorthand : Bool, computed : Bool, key : Node, value : Node }
    | TemplateLiteral { quasis : List Node, expressions : List Node }
    | TemplateElement { raw : String, cooked : Maybe String, tail : Bool }
    | TaggedTemplateExpression { tag : Node, quasi : Node }
    | MemberExpression { object : Node, property : Node, computed : Bool, optional : Bool }
    | CallExpression { callee : Node, arguments : List Node, optional : Bool }
    | NewExpression { callee : Node, arguments : List Node }
    | ChainExpression Node
    | UnaryExpression { operator : String, argument : Node }
    | UpdateExpression { operator : String, prefix : Bool, argument : Node }
    | BinaryExpression { operator : String, left : Node, right : Node }
    | LogicalExpression { operator : String, left : Node, right : Node }
    | AssignmentExpression { operator : String, left : Node, right : Node }
    | ConditionalExpression { test : Node, consequent : Node, alternate : Node }
    | SequenceExpression (List Node)
    | SpreadElement Node
    | YieldExpression { delegate : Bool, argument : Maybe Node }
    | AwaitExpression Node
    | ImportExpression { source : Node, options : Maybe Node }
    | MetaProperty { meta : Node, property : Node }
    | ArrayPattern (List (Maybe Node))
    | ObjectPattern (List Node)
    | RestElement Node
    | AssignmentPattern { left : Node, right : Node }


isIdentifier : Node -> Bool
isIdentifier node =
    case node.data of
        Identifier _ ->
            True

        _ ->
            False


isNamed : String -> Node -> Bool
isNamed expected node =
    case node.data of
        Identifier name ->
            name == expected

        _ ->
            False



-- FIELDS


type Field
    = Text String
    | OptionalText (Maybe String)
    | Flag Bool
    | Child Node
    | OptionalChild (Maybe Node)
    | Children (List Node)
    | OptionalChildren (List (Maybe Node))
    | Value Literal


{-| The fields of a node in the order of the contract.
-}
fields : Data -> List ( String, Field )
fields data =
    case data of
        Program node ->
            [ ( "sourceType", Text node.sourceType ), ( "body", Children node.body ) ]

        BlockStatement body ->
            [ ( "body", Children body ) ]

        StaticBlock body ->
            [ ( "body", Children body ) ]

        EmptyStatement ->
            []

        DebuggerStatement ->
            []

        ExpressionStatement node ->
            [ ( "expression", Child node.expression ), ( "directive", OptionalText node.directive ) ]

        IfStatement node ->
            [ ( "test", Child node.test )
            , ( "consequent", Child node.consequent )
            , ( "alternate", OptionalChild node.alternate )
            ]

        LabeledStatement node ->
            [ ( "label", Child node.label ), ( "body", Child node.body ) ]

        BreakStatement label ->
            [ ( "label", OptionalChild label ) ]

        ContinueStatement label ->
            [ ( "label", OptionalChild label ) ]

        WithStatement node ->
            [ ( "object", Child node.object ), ( "body", Child node.body ) ]

        SwitchStatement node ->
            [ ( "discriminant", Child node.discriminant ), ( "cases", Children node.cases ) ]

        SwitchCase node ->
            [ ( "test", OptionalChild node.test ), ( "consequent", Children node.consequent ) ]

        ReturnStatement argument ->
            [ ( "argument", OptionalChild argument ) ]

        ThrowStatement argument ->
            [ ( "argument", Child argument ) ]

        TryStatement node ->
            [ ( "block", Child node.block )
            , ( "handler", OptionalChild node.handler )
            , ( "finalizer", OptionalChild node.finalizer )
            ]

        CatchClause node ->
            [ ( "param", OptionalChild node.param ), ( "body", Child node.body ) ]

        WhileStatement node ->
            [ ( "test", Child node.test ), ( "body", Child node.body ) ]

        DoWhileStatement node ->
            [ ( "body", Child node.body ), ( "test", Child node.test ) ]

        ForStatement node ->
            [ ( "init", OptionalChild node.init )
            , ( "test", OptionalChild node.test )
            , ( "update", OptionalChild node.update )
            , ( "body", Child node.body )
            ]

        ForInStatement node ->
            [ ( "left", Child node.left ), ( "right", Child node.right ), ( "body", Child node.body ) ]

        ForOfStatement node ->
            [ ( "await", Flag node.await )
            , ( "left", Child node.left )
            , ( "right", Child node.right )
            , ( "body", Child node.body )
            ]

        VariableDeclaration node ->
            [ ( "kind", Text node.kind ), ( "declarations", Children node.declarations ) ]

        VariableDeclarator node ->
            [ ( "id", Child node.id ), ( "init", OptionalChild node.init ) ]

        FunctionDeclaration function ->
            functionFields function

        FunctionExpression function ->
            functionFields function

        ArrowFunctionExpression function ->
            functionFields function

        ClassDeclaration node ->
            [ ( "id", OptionalChild node.id )
            , ( "superClass", OptionalChild node.superClass )
            , ( "body", Child node.body )
            ]

        ClassExpression node ->
            [ ( "id", OptionalChild node.id )
            , ( "superClass", OptionalChild node.superClass )
            , ( "body", Child node.body )
            ]

        ClassBody body ->
            [ ( "body", Children body ) ]

        MethodDefinition node ->
            [ ( "kind", Text node.kind )
            , ( "static", Flag node.static )
            , ( "computed", Flag node.computed )
            , ( "key", Child node.key )
            , ( "value", Child node.value )
            ]

        PropertyDefinition node ->
            [ ( "static", Flag node.static )
            , ( "computed", Flag node.computed )
            , ( "key", Child node.key )
            , ( "value", OptionalChild node.value )
            ]

        ImportDeclaration node ->
            [ ( "specifiers", Children node.specifiers )
            , ( "source", Child node.source )
            , ( "attributes", Children node.attributes )
            ]

        ImportSpecifier node ->
            [ ( "imported", Child node.imported ), ( "local", Child node.local ) ]

        ImportDefaultSpecifier local ->
            [ ( "local", Child local ) ]

        ImportNamespaceSpecifier local ->
            [ ( "local", Child local ) ]

        ImportAttribute node ->
            [ ( "key", Child node.key ), ( "value", Child node.value ) ]

        ExportNamedDeclaration node ->
            [ ( "declaration", OptionalChild node.declaration )
            , ( "specifiers", Children node.specifiers )
            , ( "source", OptionalChild node.source )
            , ( "attributes", Children node.attributes )
            ]

        ExportSpecifier node ->
            [ ( "local", Child node.local ), ( "exported", Child node.exported ) ]

        ExportDefaultDeclaration declaration ->
            [ ( "declaration", Child declaration ) ]

        ExportAllDeclaration node ->
            [ ( "exported", OptionalChild node.exported )
            , ( "source", Child node.source )
            , ( "attributes", Children node.attributes )
            ]

        Identifier name ->
            [ ( "name", Text name ) ]

        PrivateIdentifier name ->
            [ ( "name", Text name ) ]

        LiteralExpression value raw ->
            [ ( "value", Value value ), ( "raw", Text raw ) ]

        ThisExpression ->
            []

        Super ->
            []

        ArrayExpression elements ->
            [ ( "elements", OptionalChildren elements ) ]

        ObjectExpression properties ->
            [ ( "properties", Children properties ) ]

        Property node ->
            [ ( "kind", Text node.kind )
            , ( "method", Flag node.method )
            , ( "shorthand", Flag node.shorthand )
            , ( "computed", Flag node.computed )
            , ( "key", Child node.key )
            , ( "value", Child node.value )
            ]

        TemplateLiteral node ->
            [ ( "quasis", Children node.quasis ), ( "expressions", Children node.expressions ) ]

        TemplateElement node ->
            [ ( "raw", Text node.raw ), ( "cooked", OptionalText node.cooked ), ( "tail", Flag node.tail ) ]

        TaggedTemplateExpression node ->
            [ ( "tag", Child node.tag ), ( "quasi", Child node.quasi ) ]

        MemberExpression node ->
            [ ( "object", Child node.object )
            , ( "property", Child node.property )
            , ( "computed", Flag node.computed )
            , ( "optional", Flag node.optional )
            ]

        CallExpression node ->
            [ ( "callee", Child node.callee )
            , ( "arguments", Children node.arguments )
            , ( "optional", Flag node.optional )
            ]

        NewExpression node ->
            [ ( "callee", Child node.callee ), ( "arguments", Children node.arguments ) ]

        ChainExpression expression ->
            [ ( "expression", Child expression ) ]

        UnaryExpression node ->
            [ ( "operator", Text node.operator )
            , ( "prefix", Flag True )
            , ( "argument", Child node.argument )
            ]

        UpdateExpression node ->
            [ ( "operator", Text node.operator )
            , ( "prefix", Flag node.prefix )
            , ( "argument", Child node.argument )
            ]

        BinaryExpression node ->
            [ ( "operator", Text node.operator )
            , ( "left", Child node.left )
            , ( "right", Child node.right )
            ]

        LogicalExpression node ->
            [ ( "operator", Text node.operator )
            , ( "left", Child node.left )
            , ( "right", Child node.right )
            ]

        AssignmentExpression node ->
            [ ( "operator", Text node.operator )
            , ( "left", Child node.left )
            , ( "right", Child node.right )
            ]

        ConditionalExpression node ->
            [ ( "test", Child node.test )
            , ( "consequent", Child node.consequent )
            , ( "alternate", Child node.alternate )
            ]

        SequenceExpression expressions ->
            [ ( "expressions", Children expressions ) ]

        SpreadElement argument ->
            [ ( "argument", Child argument ) ]

        YieldExpression node ->
            [ ( "delegate", Flag node.delegate ), ( "argument", OptionalChild node.argument ) ]

        AwaitExpression argument ->
            [ ( "argument", Child argument ) ]

        ImportExpression node ->
            [ ( "source", Child node.source ), ( "options", OptionalChild node.options ) ]

        MetaProperty node ->
            [ ( "meta", Child node.meta ), ( "property", Child node.property ) ]

        ArrayPattern elements ->
            [ ( "elements", OptionalChildren elements ) ]

        ObjectPattern properties ->
            [ ( "properties", Children properties ) ]

        RestElement argument ->
            [ ( "argument", Child argument ) ]

        AssignmentPattern node ->
            [ ( "left", Child node.left ), ( "right", Child node.right ) ]


functionFields : Function -> List ( String, Field )
functionFields function =
    [ ( "id", OptionalChild function.id )
    , ( "generator", Flag function.generator )
    , ( "async", Flag function.async )
    , ( "expression", Flag function.expression )
    , ( "params", Children function.params )
    , ( "body", Child function.body )
    ]



-- TYPES


{-| The names of the node types in the order of their ordinals.
-}
typeNames : Array String
typeNames =
    Array.fromList
        [ "ArrayExpression"
        , "ArrayPattern"
        , "ArrowFunctionExpression"
        , "AssignmentExpression"
        , "AssignmentPattern"
        , "AwaitExpression"
        , "BinaryExpression"
        , "BlockStatement"
        , "BreakStatement"
        , "CallExpression"
        , "CatchClause"
        , "ChainExpression"
        , "ClassBody"
        , "ClassDeclaration"
        , "ClassExpression"
        , "ConditionalExpression"
        , "ContinueStatement"
        , "DebuggerStatement"
        , "DoWhileStatement"
        , "EmptyStatement"
        , "ExportAllDeclaration"
        , "ExportDefaultDeclaration"
        , "ExportNamedDeclaration"
        , "ExportSpecifier"
        , "ExpressionStatement"
        , "ForInStatement"
        , "ForOfStatement"
        , "ForStatement"
        , "FunctionDeclaration"
        , "FunctionExpression"
        , "Identifier"
        , "IfStatement"
        , "ImportAttribute"
        , "ImportDeclaration"
        , "ImportDefaultSpecifier"
        , "ImportExpression"
        , "ImportNamespaceSpecifier"
        , "ImportSpecifier"
        , "LabeledStatement"
        , "Literal"
        , "LogicalExpression"
        , "MemberExpression"
        , "MetaProperty"
        , "MethodDefinition"
        , "NewExpression"
        , "ObjectExpression"
        , "ObjectPattern"
        , "PrivateIdentifier"
        , "Program"
        , "Property"
        , "PropertyDefinition"
        , "RestElement"
        , "ReturnStatement"
        , "SequenceExpression"
        , "SpreadElement"
        , "StaticBlock"
        , "Super"
        , "SwitchCase"
        , "SwitchStatement"
        , "TaggedTemplateExpression"
        , "TemplateElement"
        , "TemplateLiteral"
        , "ThisExpression"
        , "ThrowStatement"
        , "TryStatement"
        , "UnaryExpression"
        , "UpdateExpression"
        , "VariableDeclaration"
        , "VariableDeclarator"
        , "WhileStatement"
        , "WithStatement"
        , "YieldExpression"
        ]


ordinal : Data -> Int
ordinal data =
    case data of
        ArrayExpression _ ->
            0

        ArrayPattern _ ->
            1

        ArrowFunctionExpression _ ->
            2

        AssignmentExpression _ ->
            3

        AssignmentPattern _ ->
            4

        AwaitExpression _ ->
            5

        BinaryExpression _ ->
            6

        BlockStatement _ ->
            7

        BreakStatement _ ->
            8

        CallExpression _ ->
            9

        CatchClause _ ->
            10

        ChainExpression _ ->
            11

        ClassBody _ ->
            12

        ClassDeclaration _ ->
            13

        ClassExpression _ ->
            14

        ConditionalExpression _ ->
            15

        ContinueStatement _ ->
            16

        DebuggerStatement ->
            17

        DoWhileStatement _ ->
            18

        EmptyStatement ->
            19

        ExportAllDeclaration _ ->
            20

        ExportDefaultDeclaration _ ->
            21

        ExportNamedDeclaration _ ->
            22

        ExportSpecifier _ ->
            23

        ExpressionStatement _ ->
            24

        ForInStatement _ ->
            25

        ForOfStatement _ ->
            26

        ForStatement _ ->
            27

        FunctionDeclaration _ ->
            28

        FunctionExpression _ ->
            29

        Identifier _ ->
            30

        IfStatement _ ->
            31

        ImportAttribute _ ->
            32

        ImportDeclaration _ ->
            33

        ImportDefaultSpecifier _ ->
            34

        ImportExpression _ ->
            35

        ImportNamespaceSpecifier _ ->
            36

        ImportSpecifier _ ->
            37

        LabeledStatement _ ->
            38

        LiteralExpression _ _ ->
            39

        LogicalExpression _ ->
            40

        MemberExpression _ ->
            41

        MetaProperty _ ->
            42

        MethodDefinition _ ->
            43

        NewExpression _ ->
            44

        ObjectExpression _ ->
            45

        ObjectPattern _ ->
            46

        PrivateIdentifier _ ->
            47

        Program _ ->
            48

        Property _ ->
            49

        PropertyDefinition _ ->
            50

        RestElement _ ->
            51

        ReturnStatement _ ->
            52

        SequenceExpression _ ->
            53

        SpreadElement _ ->
            54

        StaticBlock _ ->
            55

        Super ->
            56

        SwitchCase _ ->
            57

        SwitchStatement _ ->
            58

        TaggedTemplateExpression _ ->
            59

        TemplateElement _ ->
            60

        TemplateLiteral _ ->
            61

        ThisExpression ->
            62

        ThrowStatement _ ->
            63

        TryStatement _ ->
            64

        UnaryExpression _ ->
            65

        UpdateExpression _ ->
            66

        VariableDeclaration _ ->
            67

        VariableDeclarator _ ->
            68

        WhileStatement _ ->
            69

        WithStatement _ ->
            70

        YieldExpression _ ->
            71
