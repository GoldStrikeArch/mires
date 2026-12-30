(* The ESTree node types, and the walk of the contract over them. *)

type position = { line : int; column : int }

type span = {
  start : int;
  stop : int;
  loc : (position * position) option;
  range : (int * int) option;
}

type literal =
  | Null
  | Bool of bool
  | Number of float
  | String of string
  | Big_int of string  (** Its decimal digits. *)
  | Regexp of {
      pattern : string;
      flags : string;
      is_valid : bool;  (** Whether the host's [RegExp] accepts the literal too. *)
    }

type node = { desc : desc; span : span }

and func = {
  id : node option;
  is_generator : bool;
  is_async : bool;
  has_expression_body : bool;
  params : node list;
  body : node;
}

and desc =
  (* Statements *)
  | Program of { source_type : string; body : node list }
  | Block_statement of node list
  | Static_block of node list
  | Empty_statement
  | Debugger_statement
  | Expression_statement of {
      expression : node;
      directive : string option;  (** The source text of a directive such as ["use strict"], without its quotes. *)
    }
  | If_statement of { test : node; consequent : node; alternate : node option }
  | Labeled_statement of { label : node; body : node }
  | Break_statement of node option
  | Continue_statement of node option
  | With_statement of { obj : node; body : node }
  | Switch_statement of { discriminant : node; cases : node list }
  | Switch_case of { test : node option; consequent : node list }
  | Return_statement of node option
  | Throw_statement of node
  | Try_statement of { block : node; handler : node option; finalizer : node option }
  | Catch_clause of { param : node option; body : node }
  | While_statement of { test : node; body : node }
  | Do_while_statement of { body : node; test : node }
  | For_statement of { init : node option; test : node option; update : node option; body : node }
  | For_in_statement of { left : node; right : node; body : node }
  | For_of_statement of { is_await : bool; left : node; right : node; body : node }
  | Variable_declaration of {
      kind : string;  (** [var], [let], [const], [using] or [await using]. *)
      declarations : node list;
    }
  | Variable_declarator of { id : node; init : node option }
  (* Functions and classes *)
  | Function_declaration of func
  | Function_expression of func
  | Arrow_function_expression of func
  | Class_declaration of { id : node option; super_class : node option; body : node }
  | Class_expression of { id : node option; super_class : node option; body : node }
  | Class_body of node list
  | Method_definition of {
      kind : string;  (** [constructor], [method], [get] or [set]. *)
      is_static : bool;
      computed : bool;
      key : node;
      value : node;
    }
  | Property_definition of { is_static : bool; computed : bool; key : node; value : node option }
  (* Modules *)
  | Import_declaration of { specifiers : node list; source : node; attributes : node list }
  | Import_specifier of { imported : node; local : node }
  | Import_default_specifier of node
  | Import_namespace_specifier of node
  | Import_attribute of { key : node; value : node }
  | Export_named_declaration of {
      declaration : node option;
      specifiers : node list;
      source : node option;
      attributes : node list;
    }
  | Export_specifier of { local : node; exported : node }
  | Export_default_declaration of node
  | Export_all_declaration of { exported : node option; source : node; attributes : node list }
  (* Expressions *)
  | Identifier of string
  | Private_identifier of string
  | Literal of { value : literal; raw : string }
  | This_expression
  | Super
  | Array_expression of node option list
  | Object_expression of node list
  | Property of {
      kind : string;  (** [init], [get] or [set]. *)
      is_method : bool;
      shorthand : bool;
      computed : bool;
      key : node;
      value : node;
    }
  | Template_literal of { quasis : node list; expressions : node list }
  | Template_element of {
      raw : string;
      cooked : string option;  (** None if an escape in the element is malformed. *)
      is_tail : bool;
    }
  | Tagged_template_expression of { tag : node; quasi : node }
  | Member_expression of { obj : node; property : node; computed : bool; optional : bool }
  | Call_expression of { callee : node; args : node list; optional : bool }
  | New_expression of { callee : node; args : node list }
  | Chain_expression of node
  | Unary_expression of { operator : string; argument : node }
  | Update_expression of { operator : string; prefix : bool; argument : node }
  | Binary_expression of { operator : string; left : node; right : node }
  | Logical_expression of { operator : string; left : node; right : node }
  | Assignment_expression of { operator : string; left : node; right : node }
  | Conditional_expression of { test : node; consequent : node; alternate : node }
  | Sequence_expression of node list
  | Spread_element of node
  | Yield_expression of { delegate : bool; argument : node option }
  | Await_expression of node
  | Import_expression of { source : node; options : node option }
  | Meta_property of { meta : node; property : node }
  (* Patterns *)
  | Array_pattern of node option list
  | Object_pattern of node list
  | Rest_element of node
  | Assignment_pattern of { left : node; right : node }

type comment = { is_block : bool; text : string; span : span }

(* The names of the node types in the order of their ordinals. *)
let type_names =
  [|
    "ArrayExpression"; "ArrayPattern"; "ArrowFunctionExpression"; "AssignmentExpression";
    "AssignmentPattern"; "AwaitExpression"; "BinaryExpression"; "BlockStatement"; "BreakStatement";
    "CallExpression"; "CatchClause"; "ChainExpression"; "ClassBody"; "ClassDeclaration";
    "ClassExpression"; "ConditionalExpression"; "ContinueStatement"; "DebuggerStatement";
    "DoWhileStatement"; "EmptyStatement"; "ExportAllDeclaration"; "ExportDefaultDeclaration";
    "ExportNamedDeclaration"; "ExportSpecifier"; "ExpressionStatement"; "ForInStatement";
    "ForOfStatement"; "ForStatement"; "FunctionDeclaration"; "FunctionExpression"; "Identifier";
    "IfStatement"; "ImportAttribute"; "ImportDeclaration"; "ImportDefaultSpecifier";
    "ImportExpression"; "ImportNamespaceSpecifier"; "ImportSpecifier"; "LabeledStatement";
    "Literal"; "LogicalExpression"; "MemberExpression"; "MetaProperty"; "MethodDefinition";
    "NewExpression"; "ObjectExpression"; "ObjectPattern"; "PrivateIdentifier"; "Program";
    "Property"; "PropertyDefinition"; "RestElement"; "ReturnStatement"; "SequenceExpression";
    "SpreadElement"; "StaticBlock"; "Super"; "SwitchCase"; "SwitchStatement";
    "TaggedTemplateExpression"; "TemplateElement"; "TemplateLiteral"; "ThisExpression";
    "ThrowStatement"; "TryStatement"; "UnaryExpression"; "UpdateExpression"; "VariableDeclaration";
    "VariableDeclarator"; "WhileStatement"; "WithStatement"; "YieldExpression";
  |]

let ordinal = function
  | Array_expression _ -> 0
  | Array_pattern _ -> 1
  | Arrow_function_expression _ -> 2
  | Assignment_expression _ -> 3
  | Assignment_pattern _ -> 4
  | Await_expression _ -> 5
  | Binary_expression _ -> 6
  | Block_statement _ -> 7
  | Break_statement _ -> 8
  | Call_expression _ -> 9
  | Catch_clause _ -> 10
  | Chain_expression _ -> 11
  | Class_body _ -> 12
  | Class_declaration _ -> 13
  | Class_expression _ -> 14
  | Conditional_expression _ -> 15
  | Continue_statement _ -> 16
  | Debugger_statement -> 17
  | Do_while_statement _ -> 18
  | Empty_statement -> 19
  | Export_all_declaration _ -> 20
  | Export_default_declaration _ -> 21
  | Export_named_declaration _ -> 22
  | Export_specifier _ -> 23
  | Expression_statement _ -> 24
  | For_in_statement _ -> 25
  | For_of_statement _ -> 26
  | For_statement _ -> 27
  | Function_declaration _ -> 28
  | Function_expression _ -> 29
  | Identifier _ -> 30
  | If_statement _ -> 31
  | Import_attribute _ -> 32
  | Import_declaration _ -> 33
  | Import_default_specifier _ -> 34
  | Import_expression _ -> 35
  | Import_namespace_specifier _ -> 36
  | Import_specifier _ -> 37
  | Labeled_statement _ -> 38
  | Literal _ -> 39
  | Logical_expression _ -> 40
  | Member_expression _ -> 41
  | Meta_property _ -> 42
  | Method_definition _ -> 43
  | New_expression _ -> 44
  | Object_expression _ -> 45
  | Object_pattern _ -> 46
  | Private_identifier _ -> 47
  | Program _ -> 48
  | Property _ -> 49
  | Property_definition _ -> 50
  | Rest_element _ -> 51
  | Return_statement _ -> 52
  | Sequence_expression _ -> 53
  | Spread_element _ -> 54
  | Static_block _ -> 55
  | Super -> 56
  | Switch_case _ -> 57
  | Switch_statement _ -> 58
  | Tagged_template_expression _ -> 59
  | Template_element _ -> 60
  | Template_literal _ -> 61
  | This_expression -> 62
  | Throw_statement _ -> 63
  | Try_statement _ -> 64
  | Unary_expression _ -> 65
  | Update_expression _ -> 66
  | Variable_declaration _ -> 67
  | Variable_declarator _ -> 68
  | While_statement _ -> 69
  | With_statement _ -> 70
  | Yield_expression _ -> 71

(* What the walk reports the fields of a node to. *)
type sink = {
  text : string -> string -> unit;
  optional_text : string -> string option -> unit;
  flag : string -> bool -> unit;
  child : string -> node -> unit;
  optional_child : string -> node option -> unit;
  list : string -> node list -> unit;
  optional_list : string -> node option list -> unit;
  literal : literal -> unit;
}

let func_fields sink f =
  sink.optional_child "id" f.id;
  sink.flag "generator" f.is_generator;
  sink.flag "async" f.is_async;
  sink.flag "expression" f.has_expression_body;
  sink.list "params" f.params;
  sink.child "body" f.body

let fields sink = function
  | Function_declaration f | Function_expression f | Arrow_function_expression f -> func_fields sink f
  | Debugger_statement | Empty_statement | Super | This_expression -> ()
  | Program { source_type; body } ->
      sink.text "sourceType" source_type;
      sink.list "body" body
  | Block_statement body ->
      sink.list "body" body
  | Static_block body ->
      sink.list "body" body
  | Expression_statement { expression; directive } ->
      sink.child "expression" expression;
      sink.optional_text "directive" directive
  | If_statement { test; consequent; alternate } ->
      sink.child "test" test;
      sink.child "consequent" consequent;
      sink.optional_child "alternate" alternate
  | Labeled_statement { label; body } ->
      sink.child "label" label;
      sink.child "body" body
  | Break_statement label ->
      sink.optional_child "label" label
  | Continue_statement label ->
      sink.optional_child "label" label
  | With_statement { obj; body } ->
      sink.child "object" obj;
      sink.child "body" body
  | Switch_statement { discriminant; cases } ->
      sink.child "discriminant" discriminant;
      sink.list "cases" cases
  | Switch_case { test; consequent } ->
      sink.optional_child "test" test;
      sink.list "consequent" consequent
  | Return_statement argument ->
      sink.optional_child "argument" argument
  | Throw_statement argument ->
      sink.child "argument" argument
  | Try_statement { block; handler; finalizer } ->
      sink.child "block" block;
      sink.optional_child "handler" handler;
      sink.optional_child "finalizer" finalizer
  | Catch_clause { param; body } ->
      sink.optional_child "param" param;
      sink.child "body" body
  | While_statement { test; body } ->
      sink.child "test" test;
      sink.child "body" body
  | Do_while_statement { body; test } ->
      sink.child "body" body;
      sink.child "test" test
  | For_statement { init; test; update; body } ->
      sink.optional_child "init" init;
      sink.optional_child "test" test;
      sink.optional_child "update" update;
      sink.child "body" body
  | For_in_statement { left; right; body } ->
      sink.child "left" left;
      sink.child "right" right;
      sink.child "body" body
  | For_of_statement { is_await; left; right; body } ->
      sink.flag "await" is_await;
      sink.child "left" left;
      sink.child "right" right;
      sink.child "body" body
  | Variable_declaration { kind; declarations } ->
      sink.text "kind" kind;
      sink.list "declarations" declarations
  | Variable_declarator { id; init } ->
      sink.child "id" id;
      sink.optional_child "init" init
  | Class_declaration { id; super_class; body } ->
      sink.optional_child "id" id;
      sink.optional_child "superClass" super_class;
      sink.child "body" body
  | Class_expression { id; super_class; body } ->
      sink.optional_child "id" id;
      sink.optional_child "superClass" super_class;
      sink.child "body" body
  | Class_body body ->
      sink.list "body" body
  | Method_definition { kind; is_static; computed; key; value } ->
      sink.text "kind" kind;
      sink.flag "static" is_static;
      sink.flag "computed" computed;
      sink.child "key" key;
      sink.child "value" value
  | Property_definition { is_static; computed; key; value } ->
      sink.flag "static" is_static;
      sink.flag "computed" computed;
      sink.child "key" key;
      sink.optional_child "value" value
  | Import_declaration { specifiers; source; attributes } ->
      sink.list "specifiers" specifiers;
      sink.child "source" source;
      sink.list "attributes" attributes
  | Import_specifier { imported; local } ->
      sink.child "imported" imported;
      sink.child "local" local
  | Import_default_specifier local ->
      sink.child "local" local
  | Import_namespace_specifier local ->
      sink.child "local" local
  | Import_attribute { key; value } ->
      sink.child "key" key;
      sink.child "value" value
  | Export_named_declaration { declaration; specifiers; source; attributes } ->
      sink.optional_child "declaration" declaration;
      sink.list "specifiers" specifiers;
      sink.optional_child "source" source;
      sink.list "attributes" attributes
  | Export_specifier { local; exported } ->
      sink.child "local" local;
      sink.child "exported" exported
  | Export_default_declaration declaration ->
      sink.child "declaration" declaration
  | Export_all_declaration { exported; source; attributes } ->
      sink.optional_child "exported" exported;
      sink.child "source" source;
      sink.list "attributes" attributes
  | Identifier name ->
      sink.text "name" name
  | Private_identifier name ->
      sink.text "name" name
  | Literal { value; raw } ->
      sink.literal value;
      sink.text "raw" raw
  | Array_expression elements ->
      sink.optional_list "elements" elements
  | Object_expression properties ->
      sink.list "properties" properties
  | Property { kind; is_method; shorthand; computed; key; value } ->
      sink.text "kind" kind;
      sink.flag "method" is_method;
      sink.flag "shorthand" shorthand;
      sink.flag "computed" computed;
      sink.child "key" key;
      sink.child "value" value
  | Template_literal { quasis; expressions } ->
      sink.list "quasis" quasis;
      sink.list "expressions" expressions
  | Template_element { raw; cooked; is_tail } ->
      sink.text "raw" raw;
      sink.optional_text "cooked" cooked;
      sink.flag "tail" is_tail
  | Tagged_template_expression { tag; quasi } ->
      sink.child "tag" tag;
      sink.child "quasi" quasi
  | Member_expression { obj; property; computed; optional } ->
      sink.child "object" obj;
      sink.child "property" property;
      sink.flag "computed" computed;
      sink.flag "optional" optional
  | Call_expression { callee; args; optional } ->
      sink.child "callee" callee;
      sink.list "arguments" args;
      sink.flag "optional" optional
  | New_expression { callee; args } ->
      sink.child "callee" callee;
      sink.list "arguments" args
  | Chain_expression expression ->
      sink.child "expression" expression
  | Unary_expression { operator; argument } ->
      sink.text "operator" operator;
      sink.flag "prefix" true;
      sink.child "argument" argument
  | Update_expression { operator; prefix; argument } ->
      sink.text "operator" operator;
      sink.flag "prefix" prefix;
      sink.child "argument" argument
  | Binary_expression { operator; left; right } ->
      sink.text "operator" operator;
      sink.child "left" left;
      sink.child "right" right
  | Logical_expression { operator; left; right } ->
      sink.text "operator" operator;
      sink.child "left" left;
      sink.child "right" right
  | Assignment_expression { operator; left; right } ->
      sink.text "operator" operator;
      sink.child "left" left;
      sink.child "right" right
  | Conditional_expression { test; consequent; alternate } ->
      sink.child "test" test;
      sink.child "consequent" consequent;
      sink.child "alternate" alternate
  | Sequence_expression expressions ->
      sink.list "expressions" expressions
  | Spread_element argument ->
      sink.child "argument" argument
  | Yield_expression { delegate; argument } ->
      sink.flag "delegate" delegate;
      sink.optional_child "argument" argument
  | Await_expression argument ->
      sink.child "argument" argument
  | Import_expression { source; options } ->
      sink.child "source" source;
      sink.optional_child "options" options
  | Meta_property { meta; property } ->
      sink.child "meta" meta;
      sink.child "property" property
  | Array_pattern elements ->
      sink.optional_list "elements" elements
  | Object_pattern properties ->
      sink.list "properties" properties
  | Rest_element argument ->
      sink.child "argument" argument
  | Assignment_pattern { left; right } ->
      sink.child "left" left;
      sink.child "right" right
