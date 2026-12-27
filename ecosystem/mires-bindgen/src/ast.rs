//! Abstract syntax tree for TypeScript `.d.ts` declaration files.

/// A parsed TypeScript `.d.ts` file.
#[derive(Clone, Debug, Default)]
pub struct DtsFile {
    pub items: Vec<DtsItem>,
    pub imports: Vec<TsImport>,
    pub exports: Vec<TsExportDirective>,
    pub references: Vec<String>,
    pub warnings: Vec<String>,
    /// Warnings paired with their enclosing top-level declaration name (when any), allowing
    /// `--include` pruning to discard parser warnings from filtered-out declarations.
    pub decl_warnings: Vec<(Option<String>, String)>,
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

/// Bindings imported by an ES module `import` clause.
///
/// Encodes the exact grammatical forms allowed by ES modules so impossible states such as
/// simultaneous `* as Ns` and `{ A, B }` bindings cannot be represented.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ImportBindings {
    /// `import Foo from "./spec";`
    Default(String),
    /// `import * as Ns from "./spec";`
    Namespace(String),
    /// `import { A, B as C } from "./spec";`
    Named(Vec<TsNamedBinding>),
    /// `import Foo, * as Ns from "./spec";`
    DefaultAndNamespace { default: String, namespace: String },
    /// `import Foo, { A, B as C } from "./spec";`
    DefaultAndNamed {
        default: String,
        named: Vec<TsNamedBinding>,
    },
}

impl ImportBindings {
    /// Returns the default import identifier, if present.
    #[must_use]
    pub fn default_binding(&self) -> Option<&str> {
        match self {
            Self::Default(name)
            | Self::DefaultAndNamespace { default: name, .. }
            | Self::DefaultAndNamed { default: name, .. } => Some(name.as_str()),
            Self::Namespace(_) | Self::Named(_) => None,
        }
    }

    /// Returns the namespace import identifier (`* as Ns`), if present.
    #[must_use]
    pub fn namespace_binding(&self) -> Option<&str> {
        match self {
            Self::Namespace(name)
            | Self::DefaultAndNamespace {
                namespace: name, ..
            } => Some(name.as_str()),
            Self::Default(_) | Self::Named(_) | Self::DefaultAndNamed { .. } => None,
        }
    }

    /// Returns any named import bindings (`{ A, B as C }`).
    #[must_use]
    pub fn named(&self) -> &[TsNamedBinding] {
        match self {
            Self::Named(named) | Self::DefaultAndNamed { named, .. } => named.as_slice(),
            Self::Default(_) | Self::Namespace(_) | Self::DefaultAndNamespace { .. } => &[],
        }
    }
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
        bindings: ImportBindings,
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

/// Export visibility and JS binding name of a TypeScript declaration.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub enum ExportKind {
    /// Non-exported local declaration.
    #[default]
    Local,
    /// Pulled in from an internal sub-file solely as a supporting handle type (not directly
    /// exported from the entry JS module, so constructor/static bindings are omitted).
    InternalTypeOnly,
    /// Exported under its declared name (`alias: None`) or an explicit alias (`alias: Some(...)`).
    Named { alias: Option<String> },
    /// Default export (`export default ...`, `export = ...`, or `export { X as default }`).
    Default,
}

impl ExportKind {
    /// Whether this declaration is directly exported from its module.
    #[must_use]
    pub const fn is_exported(&self) -> bool {
        matches!(self, Self::Named { .. } | Self::Default)
    }

    /// Whether this declaration is a default export.
    #[must_use]
    pub const fn is_default(&self) -> bool {
        matches!(self, Self::Default)
    }

    /// Whether this declaration is an internal supporting handle type pulled from a sub-file.
    #[must_use]
    pub const fn is_internal_only(&self) -> bool {
        matches!(self, Self::InternalTypeOnly)
    }

    /// Returns the JavaScript export binding name for a declaration with `declared_name`.
    #[must_use]
    pub fn js_name<'a>(&'a self, declared_name: &'a str) -> &'a str {
        match self {
            Self::Default => "default",
            Self::Named { alias: Some(alias) } => alias.as_str(),
            Self::Local | Self::InternalTypeOnly | Self::Named { alias: None } => declared_name,
        }
    }

    /// Promotes a local or internal-only declaration to a named export without overwriting an
    /// existing default or aliased export.
    pub fn mark_exported(&mut self) {
        if matches!(self, Self::Local | Self::InternalTypeOnly) {
            *self = Self::Named { alias: None };
        }
    }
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
            Self::Function(f) => f.export.is_exported(),
            Self::Const(c) => c.export.is_exported(),
            Self::Class(c) => c.export.is_exported(),
            Self::Interface(i) => i.export.is_exported(),
            Self::TypeAlias(t) => t.export.is_exported(),
            Self::Enum(e) => e.export.is_exported(),
            Self::Namespace(n) => n.export.is_exported(),
            Self::Module(_) | Self::Global(_) => true,
        }
    }

    /// Whether this declaration represents a default export.
    #[must_use]
    pub fn is_default_export(&self) -> bool {
        match self {
            Self::Function(f) => f.export.is_default(),
            Self::Const(c) => c.export.is_default(),
            Self::Class(c) => c.export.is_default(),
            Self::Namespace(n) => n.export.is_default(),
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

/// Whether a parameter is required, optional (`x?: T`), or rest (`...xs: T[]`).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ParamKind {
    #[default]
    Required,
    Optional,
    Rest,
}

impl ParamKind {
    /// Returns `true` if this parameter is optional (`x?: T`).
    #[must_use]
    pub const fn is_optional(self) -> bool {
        matches!(self, Self::Optional)
    }

    /// Returns `true` if this parameter is a variadic rest parameter (`...xs: T[]`).
    #[must_use]
    pub const fn is_rest(self) -> bool {
        matches!(self, Self::Rest)
    }
}

/// A function, method, or callback parameter.
#[derive(Clone, Debug)]
pub struct TsParam {
    pub name: String,
    pub ty: TsType,
    pub kind: ParamKind,
}

/// A TypeScript function declaration (`export function foo<T>(...): Ret;`).
#[derive(Clone, Debug)]
pub struct TsFunction {
    pub doc: Option<String>,
    pub name: String,
    pub export: ExportKind,
    pub type_params: Vec<TsTypeParam>,
    pub params: Vec<TsParam>,
    pub return_type: Option<TsType>,
}

/// A TypeScript ambient constant or variable (`export const VERSION: string;`).
#[derive(Clone, Debug)]
pub struct TsConst {
    pub doc: Option<String>,
    pub name: String,
    pub export: ExportKind,
    pub ty: TsType,
    pub mutable: bool,
}

/// A TypeScript class declaration (`export class Chart<T> extends Base { ... }`).
#[derive(Clone, Debug)]
pub struct TsClass {
    pub doc: Option<String>,
    pub name: String,
    pub export: ExportKind,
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
    pub export: ExportKind,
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
    pub export: ExportKind,
    pub type_params: Vec<TsTypeParam>,
    pub ty: TsType,
}

/// A TypeScript enum (`export declare enum Mode { Fast = "fast" }`).
#[derive(Clone, Debug)]
pub struct TsEnum {
    pub doc: Option<String>,
    pub name: String,
    pub export: ExportKind,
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
    pub export: ExportKind,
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
    UniqueSymbol,
}

/// A literal singleton type (`"bar"`, `42`, `true`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TsLiteral {
    String(String),
    Number(String),
    Boolean(bool),
}

/// A TypeScript return type predicate (`x is T`, `asserts x`, or `asserts x is T`).
#[derive(Clone, Debug)]
pub enum TypePredicate {
    /// Narrowing predicate (`param is Type`), returning `bool` at runtime.
    Is(Box<TsType>),
    /// Assertion predicate (`asserts param` or `asserts param is Type`), returning `void` at runtime.
    Asserts(Option<Box<TsType>>),
}

/// Optionality modifier on a TypeScript mapped type (`?`, `+?`, `-?`, or unchanged).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MappedOptional {
    Preserve,
    Add,
    Remove,
}

/// A TypeScript type expression.
#[derive(Clone, Debug)]
pub enum TsType {
    Primitive(TsPrimitive),
    Literal(TsLiteral),
    TemplateLiteral,
    Reference(TsTypeRef),
    Array(Box<TsType>),
    Tuple {
        elems: Vec<TsType>,
        has_rest: bool,
    },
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
    TypePredicate(TypePredicate),
    /// Indexed access type (`T[K]`, e.g. `ButtonTypeMap['props']` or `{ bivarianceHack(x: T): void }['bivarianceHack']`).
    IndexedAccess {
        object: Box<TsType>,
        index: Box<TsType>,
    },
    /// Property key union operator (`keyof T`).
    KeyOf(Box<TsType>),
    /// Value-space type query (`typeof Foo` or `typeof Primitive.button`).
    TypeQuery(Vec<String>),
    /// Conditional type (`T extends U ? X : Y`).
    Conditional {
        check: Box<TsType>,
        extends: Box<TsType>,
        true_ty: Box<TsType>,
        false_ty: Box<TsType>,
    },
    /// Mapped object type (`{ [K in Constraint]?: Value }`).
    Mapped {
        param: String,
        constraint: Box<TsType>,
        value: Box<TsType>,
        optional: MappedOptional,
    },
    This,
    Unknown(String),
}
