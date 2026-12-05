//! Abstract syntax tree for TypeScript `.d.ts` declaration files.

/// A parsed TypeScript `.d.ts` file.
#[derive(Clone, Debug, Default)]
pub struct DtsFile {
    pub items: Vec<DtsItem>,
    pub imports: Vec<TsImport>,
    pub exports: Vec<TsExportDirective>,
    pub references: Vec<String>,
    pub warnings: Vec<String>,
}

/// One named binding in an `import { A, B as C }` or `export { A, B as C }` list.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TsNamedBinding {
    /// Original name in the source module (or local name for local `export { local as alias }`).
    pub source_name: String,
    /// Local bound name (for `import`) or exported name (for `export`).
    pub alias: String,
    pub is_type: bool,
}

/// A top-level `import` statement.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TsImport {
    /// `import "./side-effect";`
    SideEffect { specifier: String },
    /// `import [type] DefaultName, { A, B as C } from "./spec";` or `* as Ns`.
    Clause {
        specifier: String,
        is_type: bool,
        default_binding: Option<String>,
        namespace_binding: Option<String>,
        named: Vec<TsNamedBinding>,
    },
    /// `import Foo = require("./spec");`
    EqualsRequire { alias: String, specifier: String },
}

/// A top-level non-declaration `export` directive.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TsExportDirective {
    /// `export [type] * from "./spec";`
    StarFrom { specifier: String, is_type: bool },
    /// `export [type] * as Ns from "./spec";`
    NamespaceFrom {
        alias: String,
        specifier: String,
        is_type: bool,
    },
    /// `export [type] { A, B as C } from "./spec";`
    NamedFrom {
        specifier: String,
        is_type: bool,
        bindings: Vec<TsNamedBinding>,
    },
    /// `export [type] { A, B as C };`
    LocalNamed {
        is_type: bool,
        bindings: Vec<TsNamedBinding>,
    },
    /// `export default Ident;`
    DefaultIdent(String),
    /// `export = Ident;`
    ExportEquals(String),
    /// `export as namespace Ns;`
    AsNamespace(String),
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

impl DtsItem {
    /// Returns the declared name of this item, if it introduces a named symbol.
    #[must_use]
    pub fn name(&self) -> Option<&str> {
        match self {
            Self::Function(f) => Some(&f.name),
            Self::Const(c) => Some(&c.name),
            Self::Class(c) => Some(&c.name),
            Self::Interface(i) => Some(&i.name),
            Self::TypeAlias(t) => Some(&t.name),
            Self::Enum(e) => Some(&e.name),
            Self::Namespace(n) => Some(&n.name),
            Self::Module(_) | Self::Global(_) => None,
        }
    }

    /// Whether this declaration carried an explicit `export` modifier.
    #[must_use]
    pub fn is_exported(&self) -> bool {
        match self {
            Self::Function(f) => f.exported,
            Self::Const(c) => c.exported,
            Self::Class(c) => c.exported,
            Self::Interface(i) => i.exported,
            Self::TypeAlias(t) => t.exported,
            Self::Enum(e) => e.exported,
            Self::Namespace(n) => n.exported,
            Self::Module(_) | Self::Global(_) => true,
        }
    }

    /// Whether this declaration represents a default export (`js_name == Some("default")`).
    #[must_use]
    pub fn is_default_export(&self) -> bool {
        match self {
            Self::Function(f) => f.js_name.as_deref() == Some("default") || f.name == "default",
            Self::Const(c) => c.js_name.as_deref() == Some("default") || c.name == "default",
            Self::Class(c) => c.js_name.as_deref() == Some("default") || c.name == "default",
            Self::Namespace(n) => n.js_name.as_deref() == Some("default"),
            Self::Interface(_)
            | Self::TypeAlias(_)
            | Self::Enum(_)
            | Self::Module(_)
            | Self::Global(_) => false,
        }
    }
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
    pub exported: bool,
    pub js_name: Option<String>,
    pub type_params: Vec<TsTypeParam>,
    pub params: Vec<TsParam>,
    pub return_type: Option<TsType>,
}

/// A TypeScript ambient constant or variable (`export const VERSION: string;`).
#[derive(Clone, Debug)]
pub struct TsConst {
    pub doc: Option<String>,
    pub name: String,
    pub exported: bool,
    pub js_name: Option<String>,
    pub ty: TsType,
    pub mutable: bool,
}

/// A TypeScript class declaration (`export class Chart<T> extends Base { ... }`).
#[derive(Clone, Debug)]
pub struct TsClass {
    pub doc: Option<String>,
    pub name: String,
    pub exported: bool,
    pub js_name: Option<String>,
    /// True when pulled in from an internal sub-file solely as a supporting handle type (not
    /// directly exported from the entry JS module, so constructor/static bindings are omitted).
    pub internal_only: bool,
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
    pub exported: bool,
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
    pub exported: bool,
    pub type_params: Vec<TsTypeParam>,
    pub ty: TsType,
}

/// A TypeScript enum (`export declare enum Mode { Fast = "fast" }`).
#[derive(Clone, Debug)]
pub struct TsEnum {
    pub doc: Option<String>,
    pub name: String,
    pub exported: bool,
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
    pub exported: bool,
    pub js_name: Option<String>,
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
    TemplateLiteral,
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
        is_asserts: bool,
        ty: Option<Box<TsType>>,
    },
    This,
    Unknown(String),
}
