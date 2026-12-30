(* Token types. *)

type t =
  | Num
  | Regexp
  | String
  | Name
  | Private_id
  | Eof
  | Bracket_l
  | Bracket_r
  | Brace_l
  | Brace_r
  | Paren_l
  | Paren_r
  | Comma
  | Semi
  | Colon
  | Dot
  | Question
  | Question_dot
  | Arrow
  | Template
  | Invalid_template
  | Ellipsis
  | Back_quote
  | Dollar_brace_l
  | Eq
  | Assign
  | Inc_dec
  | Prefix
  | Logical_or
  | Logical_and
  | Bitwise_or
  | Bitwise_xor
  | Bitwise_and
  | Equality
  | Relational
  | Bit_shift
  | Plus_min
  | Modulo
  | Star
  | Slash
  | Star_star
  | Coalesce
  | Break
  | Case
  | Catch
  | Continue
  | Debugger
  | Default
  | Do
  | Else
  | Finally
  | For
  | Function
  | If
  | Return
  | Switch
  | Throw
  | Try
  | Var
  | Const
  | While
  | With
  | New
  | This
  | Super
  | Class
  | Extends
  | Export
  | Import
  | Null
  | True
  | False
  | In
  | Instanceof
  | Typeof
  | Void
  | Delete

let keyword = function
  | Break -> Some "break"
  | Case -> Some "case"
  | Catch -> Some "catch"
  | Continue -> Some "continue"
  | Debugger -> Some "debugger"
  | Default -> Some "default"
  | Do -> Some "do"
  | Else -> Some "else"
  | Finally -> Some "finally"
  | For -> Some "for"
  | Function -> Some "function"
  | If -> Some "if"
  | Return -> Some "return"
  | Switch -> Some "switch"
  | Throw -> Some "throw"
  | Try -> Some "try"
  | Var -> Some "var"
  | Const -> Some "const"
  | While -> Some "while"
  | With -> Some "with"
  | New -> Some "new"
  | This -> Some "this"
  | Super -> Some "super"
  | Class -> Some "class"
  | Extends -> Some "extends"
  | Export -> Some "export"
  | Import -> Some "import"
  | Null -> Some "null"
  | True -> Some "true"
  | False -> Some "false"
  | In -> Some "in"
  | Instanceof -> Some "instanceof"
  | Typeof -> Some "typeof"
  | Void -> Some "void"
  | Delete -> Some "delete"
  | _ -> None

let is_keyword token = Option.is_some (keyword token)

let by_keyword =
  let tokens = String_table.create 64 in
  List.iter
    (fun token -> Option.iter (fun word -> String_table.replace tokens word token) (keyword token))
    [
      Break; Case; Catch; Continue; Debugger; Default; Do; Else; Finally; For; Function; If; Return;
      Switch; Throw; Try; Var; Const; While; With; New; This; Super; Class; Extends; Export; Import;
      Null; True; False; In; Instanceof; Typeof; Void; Delete;
    ];
  tokens

let of_keyword word = String_table.find by_keyword word

(* Whether an expression may follow, so that a slash starts a regular expression. *)
let before_expr = function
  | Bracket_l | Brace_l | Paren_l | Comma | Semi | Colon | Question | Arrow | Ellipsis | Dollar_brace_l
  | Eq | Assign | Prefix | Logical_or | Logical_and | Bitwise_or | Bitwise_xor | Bitwise_and | Equality
  | Relational | Bit_shift | Plus_min | Modulo | Star | Slash | Star_star | Coalesce | Case | Default | Do
  | Else | Return | Throw | New | Extends | In | Instanceof | Typeof | Void | Delete ->
      true
  | _ -> false

(* Whether the token can start an expression, or continue one like the inside of a string. *)
let starts_expr = function
  | Num | Regexp | String | Name | Private_id | Bracket_l | Brace_l | Paren_l | Back_quote
  | Dollar_brace_l | Inc_dec | Prefix | Plus_min | Function | New | This | Super | Class | Import | Null
  | True | False | Typeof | Void | Delete ->
      true
  | _ -> false

let is_loop = function Do | For | While -> true | _ -> false
let is_assign = function Eq | Assign -> true | _ -> false
let is_prefix = function Inc_dec | Prefix | Plus_min | Typeof | Void | Delete -> true | _ -> false
let logical_and_precedence = 2

(* The precedence of a binary operator. *)
let binop = function
  | Logical_or | Coalesce -> Some 1
  | Logical_and -> Some logical_and_precedence
  | Bitwise_or -> Some 3
  | Bitwise_xor -> Some 4
  | Bitwise_and -> Some 5
  | Equality -> Some 6
  | Relational | In | Instanceof -> Some 7
  | Bit_shift -> Some 8
  | Plus_min -> Some 9
  | Modulo | Star | Slash -> Some 10
  | _ -> None
