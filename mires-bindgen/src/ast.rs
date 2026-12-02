//! Abstract syntax tree for TypeScript `.d.ts` declaration files.

/// A parsed TypeScript `.d.ts` file.
#[derive(Clone, Debug, Default)]
pub struct DtsFile {
    pub items: Vec<DtsItem>,
    pub warnings: Vec<String>,
}

/// Top-level or module/namespace-scoped declaration.
#[derive(Clone, Debug)]
pub enum DtsItem {
    Function(TsFunction),
    Const(TsConst),
    Class(TsClass),
    Interface(TsInterface),
    TypeAlias(TsTypeAlias),
    Enum(TsEnum),
    Namespace(TsNamespace),
    Module(TsModule),
    Global(Vec<DtsItem>),
}

/// A generic type parameter (`T extends Constraint = Default`).
#[derive(Clone, Debug)]
pub struct TsTypeParam {
    pub name: String,
    pub constraint: Option<TsType>,
    pub default: Option<TsType>,
}

/// A function, method, or callback parameter.
#[derive(Clone, Debug)]
pub struct TsParam {
    pub name: String,
    pub ty: TsType,
    pub optional: bool,
    pub rest: bool,
}

/// A TypeScript function declaration (`export function foo<T>(...): Ret;`).
#[derive(Clone, Debug)]
pub struct TsFunction {
    pub doc: Option<String>,
    pub name: String,
    pub type_params: Vec<TsTypeParam>,
    pub params: Vec<TsParam>,
    pub return_type: Option<TsType>,
}

/// A TypeScript ambient constant or variable (`export const VERSION: string;`).
#[derive(Clone, Debug)]
pub struct TsConst {
    pub doc: Option<String>,
    pub name: String,
    pub ty: TsType,
    pub mutable: bool,
}

/// A TypeScript class declaration (`export class Chart<T> extends Base { ... }`).
#[derive(Clone, Debug)]
pub struct TsClass {
    pub doc: Option<String>,
    pub name: String,
    pub type_params: Vec<TsTypeParam>,
    pub extends: Option<TsTypeRef>,
    pub implements: Vec<TsTypeRef>,
    pub is_abstract: bool,
    pub members: Vec<TsClassMember>,
}

/// One public member inside a TypeScript `class`.
#[derive(Clone, Debug)]
pub enum TsClassMember {
    Constructor {
        doc: Option<String>,
        params: Vec<TsParam>,
    },
    Property {
        doc: Option<String>,
        name: String,
        ty: TsType,
        optional: bool,
        readonly: bool,
        is_static: bool,
    },
    Getter {
        doc: Option<String>,
        name: String,
        ty: TsType,
        is_static: bool,
    },
    Setter {
        doc: Option<String>,
        name: String,
        param: TsParam,
        is_static: bool,
    },
    Method {
        doc: Option<String>,
        name: String,
        type_params: Vec<TsTypeParam>,
        params: Vec<TsParam>,
        return_type: Option<TsType>,
        is_static: bool,
    },
    IndexSignature {
        doc: Option<String>,
        key_name: String,
        key_type: TsType,
        value_type: TsType,
        readonly: bool,
    },
}

/// A TypeScript interface declaration (`export interface Config<T> extends Base { ... }`).
#[derive(Clone, Debug)]
pub struct TsInterface {
    pub doc: Option<String>,
    pub name: String,
    pub type_params: Vec<TsTypeParam>,
    pub extends: Vec<TsTypeRef>,
    pub members: Vec<TsInterfaceMember>,
}

/// One member inside a TypeScript `interface` or object type literal `{ ... }`.
#[derive(Clone, Debug)]
pub enum TsInterfaceMember {
    Property {
        doc: Option<String>,
        name: String,
        ty: TsType,
        optional: bool,
        readonly: bool,
    },
    Method {
        doc: Option<String>,
        name: String,
        type_params: Vec<TsTypeParam>,
        params: Vec<TsParam>,
        return_type: Option<TsType>,
        optional: bool,
    },
    IndexSignature {
        doc: Option<String>,
        key_name: String,
        key_type: TsType,
        value_type: TsType,
        readonly: bool,
    },
    CallSignature {
        type_params: Vec<TsTypeParam>,
        params: Vec<TsParam>,
        return_type: Option<TsType>,
    },
    ConstructSignature {
        type_params: Vec<TsTypeParam>,
        params: Vec<TsParam>,
        return_type: Option<TsType>,
    },
}

/// A TypeScript type alias (`export type Alias<T> = ...;`).
#[derive(Clone, Debug)]
pub struct TsTypeAlias {
    pub doc: Option<String>,
    pub name: String,
    pub type_params: Vec<TsTypeParam>,
    pub ty: TsType,
}

/// A TypeScript enum (`export declare enum Mode { Fast = "fast" }`).
#[derive(Clone, Debug)]
pub struct TsEnum {
    pub doc: Option<String>,
    pub name: String,
    pub members: Vec<TsEnumMember>,
}

/// One member of a TypeScript enum.
#[derive(Clone, Debug)]
pub struct TsEnumMember {
    pub doc: Option<String>,
    pub name: String,
    pub value: Option<TsEnumValue>,
}

/// Initializer value of a TypeScript enum member.
#[derive(Clone, Debug)]
pub enum TsEnumValue {
    String(String),
    Number(String),
    Expr(String),
}

/// A TypeScript namespace (`export declare namespace Foo { ... }`).
#[derive(Clone, Debug)]
pub struct TsNamespace {
    pub doc: Option<String>,
    pub name: String,
    pub items: Vec<DtsItem>,
}

/// A TypeScript ambient module (`declare module "chart.js" { ... }`).
#[derive(Clone, Debug)]
pub struct TsModule {
    pub specifier: String,
    pub items: Vec<DtsItem>,
}

/// A named type reference (`Foo`, `Ns.Bar<A, B>`).
#[derive(Clone, Debug)]
pub struct TsTypeRef {
    pub path: Vec<String>,
    pub type_args: Vec<TsType>,
}

/// Built-in TypeScript primitive/keyword types.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TsPrimitive {
    String,
    Number,
    Boolean,
    BigInt,
    Void,
    Undefined,
    Null,
    Never,
    Any,
    Unknown,
    Object,
    Symbol,
}

/// A literal singleton type (`"bar"`, `42`, `true`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TsLiteral {
    String(String),
    Number(String),
    Boolean(bool),
}

/// A TypeScript type expression.
#[derive(Clone, Debug)]
pub enum TsType {
    Primitive(TsPrimitive),
    Literal(TsLiteral),
    Reference(TsTypeRef),
    Array(Box<TsType>),
    Tuple(Vec<TsType>),
    Function {
        type_params: Vec<TsTypeParam>,
        params: Vec<TsParam>,
        return_type: Box<TsType>,
    },
    Constructor {
        type_params: Vec<TsTypeParam>,
        params: Vec<TsParam>,
        return_type: Box<TsType>,
    },
    Object(Vec<TsInterfaceMember>),
    Union(Vec<TsType>),
    Intersection(Vec<TsType>),
    Parenthesized(Box<TsType>),
    TypePredicate {
        ty: Option<Box<TsType>>,
    },
    This,
    Unknown(String),
}
