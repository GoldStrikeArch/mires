//! Procedural macros for `js_bindings!`, `#[js_export]`, `#[js_opaque]`, `#[js_interface]`,
//! `#[derive(ToJs)]`, and `#[derive(FromJs)]` in `mires`.
//!
//! See [`mires_marker_abi::descriptor`] for the `js_bindings!` descriptor encoding.

use std::collections::BTreeMap;

use mires_marker_abi::descriptor::{
    BindingRoot, Descriptor, IndexedRoot, JsOp, MemberRoot, ModuleSpecifier, NonEmptySlotFacts,
    ObservationFact, ReturnKind, Shape, Slot, SlotFacts,
};
use proc_macro::TokenStream;
use quote::quote;
use syn::{
    parse::{Parse, ParseStream},
    punctuated::Punctuated,
    spanned::Spanned,
    AngleBracketedGenericArguments, Attribute, FnArg, GenericArgument, Ident, LitStr,
    PathArguments, ReturnType, Signature, Token, Type, Visibility,
};

mod async_test;
mod attr_common;
mod codec;
mod export;
mod interface;
mod js_block;
mod opaque;
mod type_bindings;

use type_bindings::{expand_bindings, Bindings};

/// Marks an `async fn` as an asynchronous test driven by `mires-test` / `cargo mires test`.
///
/// Expands to a standard `#[test]` function that drives the future via `mires::run_async_test`
/// (or `mires::run_async_test_result` for `Result<(), E>` return types), preserving attributes
/// such as `#[should_panic]` and `#[ignore]`.
///
/// Supported attribute forms:
/// - `#[mires::async_test]`
/// - `#[mires::async_test(crate = my_mires)]`
#[proc_macro_attribute]
pub fn async_test(attr: TokenStream, item: TokenStream) -> TokenStream {
    match async_test::expand_async_test(attr.into(), item.into()) {
        Ok(tokens) => tokens.into(),
        Err(error) => error.to_compile_error().into(),
    }
}

/// Declares JavaScript bindings without an unsafe foreign block.
///
/// Return host representations such as `JsString` or `JsValue`. To receive owned Rust
/// strings, vectors or records, convert the handle explicitly with `String::from` or
/// `FromJs::from_js` after calling the binding.
///
/// Supports optional block-level `module = "..";` and `crate = <path>;` headers, followed by any
/// mix of:
///
/// - Free `fn` declarations carrying `#[js(..)]`.
/// - Opaque host handle `type Foo;` / `type Signal<T>;` declarations (expanded via `#[js_opaque]`
///   semantics with automatic `Clone` / `Copy` and `HostValue`; omitted `ts` defaults to a
///   distinct branded opaque TypeScript type, and explicit `ts = ".."` / `ts_import = ".."` are
///   supported).
/// - Type-attached inherent `impl Foo { ... }` blocks declaring constructors, instance methods,
///   getters, setters, indexers, and static methods/getters/setters.
#[proc_macro]
pub fn js_bindings(input: TokenStream) -> TokenStream {
    let bindings = syn::parse_macro_input!(input as Bindings);
    match expand_bindings(&bindings) {
        Ok(tokens) => tokens.into(),
        Err(error) => error.to_compile_error().into(),
    }
}

/// Exports a Rust function, `async fn`, struct, or inherent `impl` class to JavaScript.
///
/// Supported attribute forms:
///
/// - `#[js_export]` — exports under the Rust item's name with JS boundary marshaling.
/// - `#[js_export(name = "parseMarkdown")]` — exports under `"parseMarkdown"` with JS boundary
///   marshaling.
/// - `#[js_export(rename_all = "camelCase")]` — converts snake_case function or `impl` method
///   names to camelCase (`new` remains the constructor; method-level `name = ".."` overrides).
/// - `#[js_export(chunk = "counter")]` — declares an attribute-discovered code-split chunk.
/// - `#[js_export(raw)]` — exports a synchronous function using the raw internal ABI without
///   boundary marshaling (combinable with `name = ".."` and `chunk = ".."`).
/// - `#[js_export(skip)]` — skips exporting a `pub fn` method inside a `#[js_export] impl` block.
/// - `#[js_export(crate = my_mires)]` — overrides the support crate path (defaults to `::mires`).
///
/// On native host targets (`not(mires)`), no symbol-export or `link_section` attributes are
/// emitted so exported items can be tested normally with `cargo test` without symbol collisions.
#[proc_macro_attribute]
pub fn js_export(attr: TokenStream, item: TokenStream) -> TokenStream {
    match export::expand_export(attr.into(), item.into()) {
        Ok(tokens) => tokens.into(),
        Err(error) => error.to_compile_error().into(),
    }
}

/// Declares a framework-extensible opaque JavaScript host handle wrapper over `HostHandle`.
///
/// Supported attribute forms:
///
/// - `#[js_opaque]` — emits a distinct branded opaque TypeScript type (`__MIRES_TS_TYPE = ""`).
/// - `#[js_opaque(ts = "React.ReactElement", ts_import = "* as React from \"react\"")]` — maps the
///   handle to the given TypeScript type spelling and emits `import type * as React from "react";`
///   in `.d.mts`.
/// - `#[js_opaque(ts = "Signal<T>", crate = my_mires)]` — overrides the support crate path
///   (defaults to `::mires`).
#[proc_macro_attribute]
pub fn js_opaque(attr: TokenStream, item: TokenStream) -> TokenStream {
    match opaque::expand_opaque(attr.into(), item.into()) {
        Ok(tokens) => tokens.into(),
        Err(error) => error.to_compile_error().into(),
    }
}

/// Declares a zero-allocation typed JavaScript object/props view over `HostHandle`.
///
/// Generates a `#[repr(transparent)]` wrapper around `HostHandle` with lazy property getter
/// methods (preserving fine-grained reactivity in frameworks like SolidJS and zero-copy object
/// identity in React), optional mutable setters, a getter-capable builder, and automatic
/// `#[js_export]` / `.d.mts` TypeScript interface support.
#[proc_macro_attribute]
pub fn js_interface(attr: TokenStream, item: TokenStream) -> TokenStream {
    match interface::expand_interface(attr.into(), item.into()) {
        Ok(tokens) => tokens.into(),
        Err(error) => error.to_compile_error().into(),
    }
}

/// Derives zero-`serde` `mires::ToJs` encoding into native JavaScript values (`Object`,
/// `Array`, `string`, `number`, `boolean`, `null`).
///
/// Supported `#[js(..)]` attributes:
/// - Container: `rename_all = "camelCase" | "snake_case" | "PascalCase" | "kebab-case" | "SCREAMING_SNAKE_CASE"`, `tag = "<field>"` (enums), `crate = <path>`.
/// - Field: `rename = ".."`, `skip`, `skip_serializing_if_none`.
/// - Variant: `rename = ".."`, `rename_all = ".."`.
#[proc_macro_derive(ToJs, attributes(js))]
pub fn derive_to_js(item: TokenStream) -> TokenStream {
    match codec::expand_derive_to_js(item.into()) {
        Ok(tokens) => tokens.into(),
        Err(error) => error.to_compile_error().into(),
    }
}

/// Applies the export parameter conversion to an individual framework input.
#[doc(hidden)]
#[proc_macro]
pub fn __decode_export_input(input: TokenStream) -> TokenStream {
    use syn::parse::Parser;

    export::decode_export_input
        .parse(input)
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}

/// Internal type-checked entry point invoked by `mires::js!`.
#[doc(hidden)]
#[proc_macro]
pub fn __js_checked(input: TokenStream) -> TokenStream {
    js_block::expand_checked_macro(input)
}

/// Derives zero-`serde` `mires::FromJs` decoding from native JavaScript values.
///
/// Supported `#[js(..)]` attributes:
/// - Container: `rename_all = "camelCase" | "snake_case" | "PascalCase" | "kebab-case" | "SCREAMING_SNAKE_CASE"`, `tag = "<field>"` (enums), `crate = <path>`.
/// - Field: `rename = ".."`, `default`, `skip`.
/// - Variant: `rename = ".."`, `rename_all = ".."`.
#[proc_macro_derive(FromJs, attributes(js))]
pub fn derive_from_js(item: TokenStream) -> TokenStream {
    match codec::expand_derive_from_js(item.into()) {
        Ok(tokens) => tokens.into(),
        Err(error) => error.to_compile_error().into(),
    }
}

/// Canonical resolved root target (never uses `""` as a global sentinel).
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum RootTarget {
    /// Rooted at global scope (`explicit_flag` records whether the wire `g` flag is written).
    Global { explicit_flag: bool },
    /// Imported from a non-empty ES module specifier.
    Module(ModuleSpecifier),
}

impl RootTarget {
    /// Resolves a free-function declaration's effective root from its item override and enclosing
    /// block module (`None` leaves member/indexed shapes on argument 0 and calls/news on global).
    fn resolve_decl(
        override_spec: Option<&RootOverride>,
        block_module: Option<&ModuleSpecifier>,
    ) -> Option<Self> {
        match override_spec {
            Some(RootOverride::ExplicitGlobal) => Some(Self::Global {
                explicit_flag: true,
            }),
            Some(RootOverride::ClearModule) => None,
            Some(RootOverride::Module(spec)) => Some(Self::Module(spec.clone())),
            None => block_module.cloned().map(Self::Module),
        }
    }
}

/// Item-, type-, impl-, or method-level root override inside `#[js(..)]`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum RootOverride {
    /// Explicit `global` flag (clears enclosing module and sets the wire `g` flag).
    ExplicitGlobal,
    /// `module = ""` (clears enclosing module without setting the wire `g` flag).
    ClearModule,
    /// Non-empty `module = "specifier"`.
    Module(ModuleSpecifier),
}

impl RootOverride {
    /// Combines optional `global` and `module = ".."` attribute entries, rejecting conflicts.
    pub(crate) fn from_flags(
        global: Option<proc_macro2::Span>,
        module: Option<(proc_macro2::Span, String)>,
    ) -> syn::Result<Option<Self>> {
        if let (Some(span), Some((_, value))) = (global, &module) {
            if !value.is_empty() {
                return Err(syn::Error::new(
                    span,
                    format!("`global` and `module = \"{value}\"` name two different roots"),
                ));
            }
        }
        if global.is_some() {
            return Ok(Some(Self::ExplicitGlobal));
        }
        Ok(
            module.map(|(_, value)| match ModuleSpecifier::from_string(value) {
                Some(spec) => Self::Module(spec),
                None => Self::ClearModule,
            }),
        )
    }
}

/// Validated `#[js(..)]` operation shape carrying only the return-adaptation and variadic flags
/// legal for that shape.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ValidatedShape {
    Call {
        return_kind: ReturnKind,
        variadic: bool,
    },
    New {
        return_kind: ReturnKind,
        variadic: bool,
    },
    Method {
        return_kind: ReturnKind,
        variadic: bool,
    },
    Get {
        return_kind: ReturnKind,
    },
    Set,
    Index {
        nullable: bool,
    },
    IndexSet,
    Has {
        nullable: bool,
    },
    ComputedMethod {
        return_kind: ReturnKind,
        variadic: bool,
    },
}

impl ValidatedShape {
    /// Validates raw shape + flag spans into a typed [`ValidatedShape`].
    pub(crate) fn from_raw(
        shape: Shape,
        nullable: Option<proc_macro2::Span>,
        fallible: Option<proc_macro2::Span>,
        variadic: Option<proc_macro2::Span>,
    ) -> syn::Result<Self> {
        if let Some(span) = variadic {
            if !shape.supports_variadic() {
                return Err(syn::Error::new(
                    span,
                    "`variadic` applies only to `call`, `new`, `method` or `computed_method`",
                ));
            }
        }
        if let Some(span) = nullable {
            if !shape.returns_a_value() {
                return Err(syn::Error::new(
                    span,
                    "`nullable` describes a returned value, and this shape returns none",
                ));
            }
        }
        if let Some(span) = fallible {
            if !matches!(
                shape,
                Shape::Call | Shape::New | Shape::Method | Shape::ComputedMethod | Shape::Get
            ) {
                return Err(syn::Error::new(
                    span,
                    "`fallible` applies to a call, construction, method or property read",
                ));
            }
        }
        let return_kind = match (nullable, fallible) {
            (Some(_), Some(span)) => {
                return Err(syn::Error::new(
                    span,
                    "`fallible` and `nullable` cannot describe the same declaration",
                ));
            }
            (Some(_), None) => ReturnKind::Nullable,
            (None, Some(_)) => ReturnKind::Fallible,
            (None, None) => ReturnKind::Plain,
        };
        let variadic = variadic.is_some();

        Ok(match shape {
            Shape::Call => Self::Call {
                return_kind,
                variadic,
            },
            Shape::New => Self::New {
                return_kind,
                variadic,
            },
            Shape::Method => Self::Method {
                return_kind,
                variadic,
            },
            Shape::Get => Self::Get { return_kind },
            Shape::Set => Self::Set,
            Shape::Index => Self::Index {
                nullable: return_kind == ReturnKind::Nullable,
            },
            Shape::IndexSet => Self::IndexSet,
            Shape::Has => Self::Has {
                nullable: return_kind == ReturnKind::Nullable,
            },
            Shape::ComputedMethod => Self::ComputedMethod {
                return_kind,
                variadic,
            },
        })
    }

    const fn is_fallible(self) -> bool {
        matches!(
            self,
            Self::Call {
                return_kind: ReturnKind::Fallible,
                ..
            } | Self::New {
                return_kind: ReturnKind::Fallible,
                ..
            } | Self::Method {
                return_kind: ReturnKind::Fallible,
                ..
            } | Self::Get {
                return_kind: ReturnKind::Fallible,
            } | Self::ComputedMethod {
                return_kind: ReturnKind::Fallible,
                ..
            }
        )
    }

    const fn is_variadic(self) -> bool {
        matches!(
            self,
            Self::Call { variadic: true, .. }
                | Self::New { variadic: true, .. }
                | Self::Method { variadic: true, .. }
                | Self::ComputedMethod { variadic: true, .. }
        )
    }

    const fn shape(self) -> Shape {
        match self {
            Self::Call { .. } => Shape::Call,
            Self::New { .. } => Shape::New,
            Self::Method { .. } => Shape::Method,
            Self::Get { .. } => Shape::Get,
            Self::Set => Shape::Set,
            Self::Index { .. } => Shape::Index,
            Self::IndexSet => Shape::IndexSet,
            Self::Has { .. } => Shape::Has,
            Self::ComputedMethod { .. } => Shape::ComputedMethod,
        }
    }

    fn into_js_op(self, target: Option<RootTarget>) -> JsOp {
        let binding_root = || match target.clone() {
            Some(RootTarget::Global {
                explicit_flag: true,
            }) => BindingRoot::ExplicitGlobal,
            Some(RootTarget::Global {
                explicit_flag: false,
            })
            | None => BindingRoot::Global,
            Some(RootTarget::Module(spec)) => BindingRoot::Module(spec),
        };
        let member_root = || match target.clone() {
            Some(RootTarget::Global { .. }) => MemberRoot::Global,
            Some(RootTarget::Module(spec)) => MemberRoot::Module(spec),
            None => MemberRoot::Argument,
        };
        let indexed_root = || match target {
            Some(RootTarget::Global { .. }) => IndexedRoot::Global,
            Some(RootTarget::Module(_)) | None => IndexedRoot::Argument,
        };

        match self {
            Self::Call {
                return_kind,
                variadic,
            } => JsOp::Call {
                root: binding_root(),
                return_kind,
                variadic,
            },
            Self::New {
                return_kind,
                variadic,
            } => JsOp::New {
                root: binding_root(),
                return_kind,
                variadic,
            },
            Self::Method {
                return_kind,
                variadic,
            } => JsOp::Method {
                root: member_root(),
                return_kind,
                variadic,
            },
            Self::Get { return_kind } => JsOp::Get {
                root: member_root(),
                return_kind,
            },
            Self::Set => JsOp::Set {
                root: member_root(),
            },
            Self::Index { nullable } => JsOp::Index {
                root: indexed_root(),
                return_kind: if nullable {
                    ReturnKind::Nullable
                } else {
                    ReturnKind::Plain
                },
            },
            Self::IndexSet => JsOp::IndexSet {
                root: indexed_root(),
            },
            Self::Has { nullable } => JsOp::Has {
                root: indexed_root(),
                return_kind: if nullable {
                    ReturnKind::Nullable
                } else {
                    ReturnKind::Plain
                },
            },
            Self::ComputedMethod {
                return_kind,
                variadic,
            } => JsOp::ComputedMethod {
                root: indexed_root(),
                return_kind,
                variadic,
            },
        }
    }
}

/// One declaration's validated `#[js(..)]`: typed shape, optional JS path, and optional root override.
pub(crate) struct JsAttr {
    pub(crate) shape: ValidatedShape,
    pub(crate) name: Option<String>,
    pub(crate) root: Option<RootOverride>,
}

impl Parse for JsAttr {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let mut shape = None;
        let mut name = None;
        let mut nullable = None;
        let mut fallible = None;
        let mut global = None;
        let mut variadic = None;
        let mut module = None;

        for entry in Punctuated::<JsEntry, Token![,]>::parse_terminated(input)? {
            match entry {
                JsEntry::Shape(span, found, value) => {
                    if shape.is_some() {
                        return Err(syn::Error::new(span, "a declaration has one shape"));
                    }
                    shape = Some(found);
                    name = value;
                }
                JsEntry::Nullable(span) => {
                    if nullable.is_some() {
                        return Err(syn::Error::new(span, "duplicate `nullable` in `#[js(..)]`"));
                    }
                    nullable = Some(span);
                }
                JsEntry::Fallible(span) => {
                    if fallible.is_some() {
                        return Err(syn::Error::new(span, "duplicate `fallible` in `#[js(..)]`"));
                    }
                    fallible = Some(span);
                }
                JsEntry::Global(span) => {
                    if global.is_some() {
                        return Err(syn::Error::new(span, "duplicate `global` in `#[js(..)]`"));
                    }
                    global = Some(span);
                }
                JsEntry::Variadic(span) => {
                    if variadic.is_some() {
                        return Err(syn::Error::new(span, "duplicate `variadic` in `#[js(..)]`"));
                    }
                    variadic = Some(span);
                }
                JsEntry::Module(span, value) => {
                    if module.is_some() {
                        return Err(syn::Error::new(span, "duplicate `module` in `#[js(..)]`"));
                    }
                    module = Some((span, value));
                }
            }
        }

        let shape = shape.ok_or_else(|| {
            input.error(
                "`#[js(..)]` needs a shape: `call`, `new`, `method`, `computed_method`, `get`, \
                 `set`, `index`, `index_set` or `has`",
            )
        })?;
        let validated_shape = ValidatedShape::from_raw(shape, nullable, fallible, variadic)?;
        let root = RootOverride::from_flags(global, module)?;
        Ok(Self {
            shape: validated_shape,
            name,
            root,
        })
    }
}

/// One entry inside `#[js(..)]`.
enum JsEntry {
    /// A shape, with the JavaScript name it was given.
    Shape(proc_macro2::Span, Shape, Option<String>),
    Nullable(proc_macro2::Span),
    Fallible(proc_macro2::Span),
    Global(proc_macro2::Span),
    Variadic(proc_macro2::Span),
    Module(proc_macro2::Span, String),
}

impl Parse for JsEntry {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let key: Ident = input.parse()?;
        match key.to_string().as_str() {
            "nullable" => {
                if input.peek(Token![=]) {
                    return Err(syn::Error::new(key.span(), "`nullable` takes no value"));
                }
                return Ok(JsEntry::Nullable(key.span()));
            }
            "fallible" => {
                if input.peek(Token![=]) {
                    return Err(syn::Error::new(key.span(), "`fallible` takes no value"));
                }
                return Ok(JsEntry::Fallible(key.span()));
            }
            "global" => {
                if input.peek(Token![=]) {
                    return Err(syn::Error::new(key.span(), "`global` takes no value"));
                }
                return Ok(JsEntry::Global(key.span()));
            }
            "variadic" => {
                if input.peek(Token![=]) {
                    return Err(syn::Error::new(key.span(), "`variadic` takes no value"));
                }
                return Ok(JsEntry::Variadic(key.span()));
            }
            _ => {}
        }

        let value = if input.peek(Token![=]) {
            input.parse::<Token![=]>()?;
            Some(input.parse::<LitStr>()?.value())
        } else {
            None
        };

        let shape = match key.to_string().as_str() {
            "call" => Shape::Call,
            "new" => Shape::New,
            "method" => Shape::Method,
            "get" => Shape::Get,
            "set" => Shape::Set,
            "index" => Shape::Index,
            "index_set" => Shape::IndexSet,
            "has" => Shape::Has,
            "computed_method" => Shape::ComputedMethod,
            "module" => {
                let value = value.ok_or_else(|| {
                    syn::Error::new(key.span(), "`module` takes a module specifier")
                })?;
                return Ok(JsEntry::Module(key.span(), value));
            }
            other => {
                return Err(syn::Error::new(
                    key.span(),
                    format!("`{other}` is not a `#[js(..)]` entry"),
                ));
            }
        };
        Ok(JsEntry::Shape(key.span(), shape, value))
    }
}

/// One parameter's `#[js(..)]`: effect annotations for that argument (`throws`).
struct SlotAttr(NonEmptySlotFacts);

impl Parse for SlotAttr {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let mut facts = SlotFacts::EMPTY;
        while !input.is_empty() {
            let key: Ident = input.parse()?;
            let obs = ObservationFact::from_word(&key.to_string()).ok_or_else(|| {
                syn::Error::new(
                    key.span(),
                    format!(
                        "`{key}` is not a parameter fact: {}",
                        format_words(ObservationFact::all().map(ObservationFact::word))
                    ),
                )
            })?;
            facts = facts.with_observation(obs);
            if input.is_empty() {
                break;
            }
            input.parse::<Token![,]>()?;
        }
        let non_empty = facts
            .into_non_empty()
            .ok_or_else(|| input.error("a parameter's `#[js(..)]` says at least one thing"))?;
        Ok(Self(non_empty))
    }
}

/// The words a set of facts can be spelled with, for an error message.
fn format_words<'a>(words: impl Iterator<Item = &'a str>) -> String {
    words
        .map(|word| format!("`{word}`"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Takes every parameter's `#[js(..)]` off `signature`, as the slot facts they declare.
///
/// The attributes are removed rather than copied through, because what the macro writes is an
/// ordinary Rust function and `#[js(..)]` is not an attribute rustc knows.
fn take_slots(signature: &mut Signature) -> syn::Result<BTreeMap<Slot, NonEmptySlotFacts>> {
    let mut slots = BTreeMap::new();
    let inputs = signature.inputs.span();
    for (index, argument) in signature.inputs.iter_mut().enumerate() {
        let attrs = match argument {
            FnArg::Receiver(receiver) => &mut receiver.attrs,
            FnArg::Typed(typed) => &mut typed.attrs,
        };
        let mut facts = None;
        let mut kept = Vec::new();
        for attr in attrs.drain(..) {
            if !attr.path().is_ident("js") {
                kept.push(attr);
                continue;
            }
            if facts.is_some() {
                return Err(syn::Error::new(
                    attr.span(),
                    "a parameter has one `#[js(..)]`",
                ));
            }
            facts = Some(attr.parse_args::<SlotAttr>()?.0);
        }
        *attrs = kept;
        if let Some(facts) = facts {
            let index = u32::try_from(index)
                .map_err(|_| syn::Error::new(inputs, "too many parameters to declare"))?;
            slots.insert(Slot::Parameter(index), facts);
        }
    }
    Ok(slots)
}

/// Parsed parts of one `js_bindings!` function declaration before validation.
struct ParsedDecl<'a> {
    block_module: Option<&'a ModuleSpecifier>,
    js: JsAttr,
    kept_attrs: Vec<&'a Attribute>,
    visibility: &'a Visibility,
    signature: Signature,
    slots: BTreeMap<Slot, NonEmptySlotFacts>,
}

impl<'a> ParsedDecl<'a> {
    /// Extracts `#[js(..)]` and parameter slot attributes from one declaration's parts.
    fn from_parts(
        block_module: Option<&'a ModuleSpecifier>,
        attrs: &'a [Attribute],
        visibility: &'a Visibility,
        signature: &Signature,
    ) -> syn::Result<Self> {
        let mut js = None;
        let mut kept_attrs = Vec::new();
        for attr in attrs {
            if attr.path().is_ident("js") {
                if js.is_some() {
                    return Err(syn::Error::new(
                        attr.span(),
                        "a declaration has one `#[js(..)]`",
                    ));
                }
                js = Some(attr.parse_args::<JsAttr>()?);
            } else {
                kept_attrs.push(attr);
            }
        }
        let js = js.ok_or_else(|| {
            syn::Error::new(
                signature.ident.span(),
                "every `js_bindings!` declaration needs a `#[js(..)]` naming its shape",
            )
        })?;

        Self::from_js_attr(block_module, js, kept_attrs, visibility, signature)
    }

    /// Constructs a [`ParsedDecl`] from a pre-parsed [`JsAttr`] and extracts parameter slot facts.
    fn from_js_attr(
        block_module: Option<&'a ModuleSpecifier>,
        js: JsAttr,
        kept_attrs: Vec<&'a Attribute>,
        visibility: &'a Visibility,
        signature: &Signature,
    ) -> syn::Result<Self> {
        let mut signature = signature.clone();
        let slots = take_slots(&mut signature)?;
        if let Some(variadic) = &signature.variadic {
            return Err(syn::Error::new(
                variadic.span(),
                "a declaration is not variadic",
            ));
        }

        Ok(Self {
            block_module,
            js,
            kept_attrs,
            visibility,
            signature,
            slots,
        })
    }

    /// Validates signature return type, name, and arity, returning the wire [`Descriptor`].
    fn into_descriptor(self) -> syn::Result<Descriptor> {
        let js = self.js;
        let signature = &self.signature;
        let ident = &signature.ident;

        if js.shape.is_fallible() && !returns_result_js_value(signature) {
            return Err(syn::Error::new(
                signature.output.span(),
                "a `fallible` declaration returns `Result<T, JsValue>`",
            ));
        }

        let coarse_shape = js.shape.shape();
        let variadic = js.shape.is_variadic();

        // An index off the receiver itself needs no path; everything else defaults to the Rust
        // name, which is what makes the common declaration a one liner.
        let name = match (coarse_shape, js.name) {
            (Shape::Index | Shape::IndexSet | Shape::Has | Shape::ComputedMethod, None) => {
                String::new()
            }
            (_, Some(name)) => name,
            (_, None) => ident.to_string(),
        };
        if !name.is_empty() && !is_js_name(&name) {
            return Err(syn::Error::new(
                ident.span(),
                format!("`{name}` is not a JavaScript path"),
            ));
        }

        let target = RootTarget::resolve_decl(js.root.as_ref(), self.block_module);
        let op = js.shape.into_js_op(target);

        let descriptor = Descriptor {
            op,
            name,
            slots: self.slots,
        };

        if !descriptor.acts_on_argument() && descriptor.name.is_empty() {
            return Err(syn::Error::new(
                ident.span(),
                "this shape is rooted at a module binding or a global, so it needs a name",
            ));
        }

        // The arity is checked here rather than in the backend alone, so a wrong declaration is a
        // spanned error on the declaration instead of a zombie at the call site.
        let arguments = signature.inputs.len();
        let required = descriptor.required_arguments();
        if arguments < required {
            let takes = match (descriptor.acts_on_argument(), coarse_shape) {
                (true, Shape::Index) => "the value it indexes and the key",
                (true, Shape::IndexSet) => "the value it indexes, the key and the value to write",
                (true, Shape::Has | Shape::ComputedMethod) => "the receiver and the key",
                (true, Shape::Set) => "the receiver and the value to write",
                (true, _) => "the receiver",
                (false, Shape::Has | Shape::ComputedMethod) => "the key",
                (false, _) => "the value to write",
            };
            return Err(syn::Error::new(
                signature.inputs.span(),
                format!(
                    "this shape takes {takes}, so it needs at least {required} argument(s) and \
                     has {arguments}"
                ),
            ));
        }
        let passed = arguments - required;
        if variadic && passed == 0 {
            return Err(syn::Error::new(
                signature.inputs.span(),
                "`#[js(variadic)]` requires at least one trailing argument to spread",
            ));
        }
        if coarse_shape == Shape::Has && passed != 0 {
            return Err(syn::Error::new(
                signature.inputs.span(),
                "a `has` declaration takes only its receiver and key",
            ));
        }
        if coarse_shape == Shape::ComputedMethod && !variadic && passed > 2 {
            return Err(syn::Error::new(
                signature.inputs.span(),
                "a `computed_method` declaration takes at most two method arguments",
            ));
        }

        Ok(descriptor)
    }
}

/// Emits a placeholder marker function item carrying `descriptor` in its `link_section`.
fn emit_marker_fn(
    kept_attrs: &[&Attribute],
    vis: proc_macro2::TokenStream,
    signature: &Signature,
    descriptor: &Descriptor,
    display_name: &str,
) -> proc_macro2::TokenStream {
    let section = descriptor.encode();
    let unreachable =
        format!("mires JS binding '{display_name}' is only available on the mires JS target");
    quote! {
        #(#kept_attrs)*
        #[cfg_attr(mires, unsafe(link_section = #section))]
        #[inline(never)]
        // The body names none of the parameters and never can: it is a placeholder for an
        // emission, and the signature is the declaration's own.
        #[allow(
            unused_variables,
            reason = "marker body is a placeholder lowered by mires"
        )]
        #vis #signature {
            // Never runs: the backend replaces every call by its `link_section`. Reaching this
            // body means the crate was compiled by a backend that does not know the declaration.
            ::core::unreachable!(#unreachable)
        }
    }
}

/// Emits the placeholder marker function carrying `descriptor` in its `link_section`.
///
/// Places the marker inside a private module carrying `#[allow(unexpected_cfgs, ...)]` and
/// re-exports it under the caller's exact visibility. Enclosing `#[allow(unexpected_cfgs)]`
/// suppresses `unexpected_cfgs` on `#[cfg_attr(mires, ...)]` under Cargo's `--check-cfg` in
/// external crates without adding any wrapper function to MIR.
fn emit_marker(
    kept_attrs: &[&Attribute],
    visibility: &Visibility,
    signature: &Signature,
    descriptor: &Descriptor,
) -> proc_macro2::TokenStream {
    let ident = &signature.ident;
    let mod_ident = quote::format_ident!("__mires_binding_{ident}");
    let cfg_attrs = attr_common::extract_cfg_attrs(kept_attrs.iter().copied());
    let inner_vis = match visibility {
        Visibility::Inherited => quote! { pub(super) },
        Visibility::Public(_) => quote! { pub },
        Visibility::Restricted(res) if res.path.is_ident("self") => quote! { pub(super) },
        Visibility::Restricted(res) if res.path.is_ident("crate") => quote! { pub(crate) },
        Visibility::Restricted(_) => quote! { pub },
    };
    let use_allow = if matches!(visibility, Visibility::Inherited) {
        quote! { #[allow(unused_imports, reason = "re-exports marker binding into declaring scope")] }
    } else {
        quote! {}
    };
    let marker_fn = emit_marker_fn(
        kept_attrs,
        inner_vis,
        signature,
        descriptor,
        &ident.to_string(),
    );
    quote! {
        #(#cfg_attrs)*
        #[allow(
            unexpected_cfgs,
            non_snake_case,
            reason = "mires target cfg is supplied by cargo-mires and binding preserves JS identifier"
        )]
        mod #mod_ident {
            #[allow(unused_imports, reason = "brings declaring scope types into marker module")]
            use super::*;

            #marker_fn
        }
        #(#cfg_attrs)*
        #use_allow
        #visibility use #mod_ident::#ident;
    }
}

/// One declaration, as the marker function that carries its descriptor.
pub(crate) fn marker(
    block_module: Option<&ModuleSpecifier>,
    attrs: &[Attribute],
    visibility: &Visibility,
    signature: &Signature,
) -> syn::Result<proc_macro2::TokenStream> {
    let decl = ParsedDecl::from_parts(block_module, attrs, visibility, signature)?;
    let kept_attrs = decl.kept_attrs.clone();
    let visibility = decl.visibility;
    let cleaned_signature = decl.signature.clone();
    let descriptor = decl.into_descriptor()?;
    Ok(emit_marker(
        &kept_attrs,
        visibility,
        &cleaned_signature,
        &descriptor,
    ))
}

/// Validates a pre-built [`JsAttr`] against `signature` and emits a private marker function item
/// suitable for embedding inside an inherent `impl` method body.
pub(crate) fn inline_marker(
    block_module: Option<&ModuleSpecifier>,
    js: JsAttr,
    signature: &Signature,
    display_name: &str,
) -> syn::Result<proc_macro2::TokenStream> {
    let vis = Visibility::Inherited;
    let decl = ParsedDecl::from_js_attr(block_module, js, Vec::new(), &vis, signature)?;
    let cleaned_signature = decl.signature.clone();
    let descriptor = decl.into_descriptor()?;
    Ok(emit_marker_fn(
        &[],
        proc_macro2::TokenStream::new(),
        &cleaned_signature,
        &descriptor,
        display_name,
    ))
}

/// Whether a signature spells the boundary type a fallible declaration promises.
fn returns_result_js_value(signature: &Signature) -> bool {
    let ReturnType::Type(_, ty) = &signature.output else {
        return false;
    };
    let Type::Path(result) = ty.as_ref() else {
        return false;
    };
    let Some(segment) = result.path.segments.last() else {
        return false;
    };
    if segment.ident != "Result" {
        return false;
    }
    let PathArguments::AngleBracketed(AngleBracketedGenericArguments { args, .. }) =
        &segment.arguments
    else {
        return false;
    };
    let mut types = args.iter().filter_map(|argument| match argument {
        GenericArgument::Type(ty) => Some(ty),
        _ => None,
    });
    let (Some(_), Some(Type::Path(error)), None) = (types.next(), types.next(), types.next())
    else {
        return false;
    };
    error
        .path
        .segments
        .last()
        .is_some_and(|segment| segment.ident == "JsValue")
}

/// Whether `name` can be written as a single JavaScript identifier.
fn is_js_ident(name: &str) -> bool {
    let mut characters = name.chars();
    characters
        .next()
        .is_some_and(|first| first.is_ascii_alphabetic() || first == '_' || first == '$')
        && characters.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '$')
}

/// Whether `name` can be written as a JavaScript identifier, or as a dotted path of them.
///
/// A path is what a walk needs. `instance.data.datasets` is one property read written twice, and
/// declaring a getter per segment would turn one interface into three for nothing; `Math.max` and
/// `window.crypto` are the same idea rooted at a global instead.
pub(crate) fn is_js_name(name: &str) -> bool {
    !name.is_empty() && name.split('.').all(is_js_ident)
}

#[cfg(test)]
mod tests {
    use super::export::{expand_export, JS_RESERVED_WORDS};
    use super::*;
    use syn::{ForeignItem, ItemForeignMod};

    fn descriptor(module: &str, source: &str) -> Result<String, String> {
        let block: syn::ItemForeignMod = syn::parse_str(source).expect("the block parses");
        let function = match &block.items[0] {
            syn::ForeignItem::Fn(function) => function,
            _ => panic!("the fixture declares a function"),
        };
        let spec = ModuleSpecifier::new(module);
        marker(spec.as_ref(), &function.attrs, &function.vis, &function.sig)
            .map(|tokens| {
                let text = tokens.to_string();
                let start = text.find("mires.ext.").expect("the section is written");
                let end = text[start..].find('"').expect("the section is a literal") + start;
                text[start..end].to_owned()
            })
            .map_err(|error| error.to_string())
    }

    #[test]
    fn each_shape_encodes_to_its_letter() {
        for (attr, letter) in [
            ("call", 'c'),
            ("new", 'n'),
            ("index", 'i'),
            ("index_set", 'j'),
            ("has", 'h'),
            ("computed_method", 'm'),
        ] {
            let parameters = if attr == "has" {
                "a: u32, b: u32"
            } else {
                "a: u32, b: u32, c: u32"
            };
            let source =
                format!(r#"unsafe extern "C" {{ #[js({attr})] fn f({parameters}) -> u32; }}"#);
            let encoded = descriptor("m.js", &source).expect("it expands");
            assert!(
                encoded.starts_with(&format!("mires.ext.3.{letter}")),
                "{encoded}"
            );
        }
        // The member shapes take a receiver, so they are declared with one.
        for (attr, letter) in [("method", 's'), ("get", 'g'), ("set", 't')] {
            let source =
                format!(r#"unsafe extern "C" {{ #[js({attr})] fn f(a: u32, b: u32) -> u32; }}"#);
            let encoded = descriptor("", &source).expect("it expands");
            assert!(
                encoded.starts_with(&format!("mires.ext.3.{letter}")),
                "{encoded}"
            );
        }
    }

    #[test]
    fn the_rust_name_is_the_default_javascript_name() {
        assert_eq!(
            descriptor(
                "chart.js",
                r#"unsafe extern "C" { #[js(new)] fn Chart(); }"#
            )
            .unwrap(),
            "mires.ext.3.n-.-.8,5.chart.jsChart",
        );
        assert_eq!(
            descriptor(
                "chart.js",
                r#"unsafe extern "C" { #[js(new = "Chart")] fn make(); }"#
            )
            .unwrap(),
            "mires.ext.3.n-.-.8,5.chart.jsChart",
        );
    }

    #[test]
    fn nullable_sets_the_flag_and_only_where_a_value_comes_back() {
        assert_eq!(
            descriptor(
                "",
                r#"unsafe extern "C" { #[js(get = "w", nullable)] fn w(a: u32) -> u32; }"#
            )
            .unwrap(),
            "mires.ext.3.gn.-.0,1.w",
        );
        let error = descriptor(
            "",
            r#"unsafe extern "C" { #[js(set = "w", nullable)] fn w(a: u32, b: u32); }"#,
        )
        .unwrap_err();
        assert!(error.contains("returns none"), "{error}");
    }

    #[test]
    fn fallible_sets_the_flag_and_requires_the_host_result() {
        assert_eq!(
            descriptor(
                "",
                r#"unsafe extern "C" {
                    #[js(call = "JSON.parse", fallible)]
                    fn parse(value: &str) -> Result<u32, JsValue>;
                }"#,
            )
            .unwrap(),
            "mires.ext.3.cf.-.0,10.JSON.parse",
        );
        for result in ["u32", "Result<u32, u32>"] {
            let source = format!(
                r#"unsafe extern "C" {{
                    #[js(call = "JSON.parse", fallible)] fn parse() -> {result};
                }}"#,
            );
            let error = descriptor("", &source).unwrap_err();
            assert!(error.contains("Result<T, JsValue>"), "{error}");
        }
        let error = descriptor(
            "",
            r#"unsafe extern "C" {
                #[js(index, fallible)] fn at(a: u32, b: u32) -> Result<u32, JsValue>;
            }"#,
        )
        .unwrap_err();
        assert!(
            error.contains("call, construction, method or property"),
            "{error}"
        );
    }

    #[test]
    fn duplicate_js_attr_entries_are_refused() {
        for (attr, why) in [
            ("get = \"w\", nullable, nullable", "duplicate `nullable`"),
            ("call = \"f\", fallible, fallible", "duplicate `fallible`"),
            ("get = \"w\", global, global", "duplicate `global`"),
            (
                "call = \"f\", module = \"a.js\", module = \"b.js\"",
                "duplicate `module`",
            ),
        ] {
            let source = format!(
                r#"unsafe extern "C" {{ #[js({attr})] fn f(a: u32) -> Result<u32, JsValue>; }}"#
            );
            let error = descriptor("", &source).expect_err("duplicate attr is refused");
            assert!(error.contains(why), "`{attr}` reported `{error}`");
        }
    }

    #[test]
    fn js_reserved_words_list_is_sorted() {
        assert!(
            JS_RESERVED_WORDS.windows(2).all(|pair| pair[0] < pair[1]),
            "JS_RESERVED_WORDS must remain strictly sorted for binary_search"
        );
    }

    #[test]
    fn js_export_default_emits_export_name_and_marshal_section() {
        let attr = proc_macro2::TokenStream::new();
        let item: proc_macro2::TokenStream = "pub fn add(a: i32, b: i32) -> i32 { a + b }"
            .parse()
            .unwrap();
        let expanded = expand_export(attr, item).unwrap().to_string();
        assert!(expanded.contains("allow (unexpected_cfgs"), "{expanded}");
        assert!(expanded.contains("# [cfg (mires)]"), "{expanded}");
        assert!(
            expanded.contains(r#"unsafe (export_name = "add")"#),
            "{expanded}"
        );
        assert!(
            expanded.contains(r#"unsafe (link_section = "mires.export.v1")"#),
            "{expanded}"
        );
        assert!(expanded.contains("pub fn add"), "{expanded}");
    }

    #[test]
    fn js_export_with_name_emits_export_name_and_marshal_section() {
        for valid_name in ["parseMarkdown", "_private", "$helper", "a1_b$2"] {
            let attr: proc_macro2::TokenStream =
                format!(r#"name = "{valid_name}""#).parse().unwrap();
            let item: proc_macro2::TokenStream = "pub fn parse() {}".parse().unwrap();
            let expanded = expand_export(attr, item).unwrap().to_string();
            assert!(
                expanded.contains(&format!(r#"unsafe (export_name = "{valid_name}")"#)),
                "{expanded}"
            );
            assert!(
                expanded.contains(r#"unsafe (link_section = "mires.export.v1")"#),
                "{expanded}"
            );
            assert!(!expanded.contains("no_mangle"), "{expanded}");
        }
    }

    #[test]
    fn js_export_raw_omits_marshal_section() {
        let attr: proc_macro2::TokenStream = "raw".parse().unwrap();
        let item: proc_macro2::TokenStream = "pub fn fast_entry() {}".parse().unwrap();
        let expanded = expand_export(attr, item).unwrap().to_string();
        assert!(
            expanded.contains(r#"unsafe (export_name = "fast_entry")"#),
            "{expanded}"
        );
        assert!(!expanded.contains("mires.export.v1"), "{expanded}");
        assert!(!expanded.contains("link_section"), "{expanded}");
    }

    #[test]
    fn js_export_name_and_raw_work_in_either_order() {
        for attr_src in [
            r#"name = "foo", raw"#,
            r#"raw, name = "foo""#,
            r#"raw, name = "foo","#,
        ] {
            let attr: proc_macro2::TokenStream = attr_src.parse().unwrap();
            let item: proc_macro2::TokenStream = "pub fn f() {}".parse().unwrap();
            let expanded = expand_export(attr, item).unwrap().to_string();
            assert!(
                expanded.contains(r#"unsafe (export_name = "foo")"#),
                "`{attr_src}` -> {expanded}"
            );
            assert!(
                !expanded.contains("no_mangle"),
                "`{attr_src}` -> {expanded}"
            );
            assert!(
                !expanded.contains("mires.export.v1"),
                "`{attr_src}` -> {expanded}"
            );
        }
    }

    #[test]
    fn js_export_rejects_invalid_and_reserved_names() {
        let item: proc_macro2::TokenStream = "pub fn f() {}".parse().unwrap();
        for (bad_name, expected_fragment) in [
            ("", "must not be empty"),
            ("1abc", "not a valid JavaScript identifier"),
            ("foo-bar", "not a valid JavaScript identifier"),
            ("foo.bar", "not a valid JavaScript identifier"),
            ("foo bar", "not a valid JavaScript identifier"),
            ("class", "JavaScript reserved word"),
            ("return", "JavaScript reserved word"),
            ("default", "JavaScript reserved word"),
            ("function", "JavaScript reserved word"),
            ("null", "JavaScript reserved word"),
            ("true", "JavaScript reserved word"),
            ("await", "JavaScript reserved word"),
            ("yield", "JavaScript reserved word"),
        ] {
            let attr: proc_macro2::TokenStream = format!(r#"name = "{bad_name}""#).parse().unwrap();
            let err = expand_export(attr, item.clone()).unwrap_err().to_string();
            assert!(
                err.contains(expected_fragment),
                "name `{bad_name}` reported `{err}`"
            );
        }
    }

    #[test]
    fn js_export_rejects_unknown_duplicate_and_malformed_arguments() {
        let item: proc_macro2::TokenStream = "pub fn f() {}".parse().unwrap();
        for (attr_src, expected_fragment) in [
            ("foo", "unknown `#[js_export]` argument `foo`"),
            (r#"foo = "bar""#, "unknown `#[js_export]` argument `foo`"),
            ("raw, raw", "duplicate `raw`"),
            (r#"name = "a", name = "b""#, "duplicate `name`"),
            (
                r#"raw = "yes""#,
                "`raw` in `#[js_export(..)]` takes no value",
            ),
            ("name", "`name` in `#[js_export(..)]` requires"),
        ] {
            let attr: proc_macro2::TokenStream = attr_src.parse().unwrap();
            let err = expand_export(attr, item.clone()).unwrap_err().to_string();
            assert!(
                err.contains(expected_fragment),
                "`{attr_src}` reported `{err}`"
            );
        }
    }

    #[test]
    fn computed_shapes_take_a_key_and_methods_are_fixed_arity() {
        assert_eq!(
            descriptor(
                "",
                r#"unsafe extern "C" { #[js(has)] fn has(a: u32, key: &str) -> bool; }"#,
            )
            .unwrap(),
            "mires.ext.3.h-.-.0,0.",
        );
        for arity in 0..=2 {
            let args = (0..arity)
                .map(|n| format!(", a{n}: u32"))
                .collect::<String>();
            let source = format!(
                r#"unsafe extern "C" {{
                    #[js(computed_method)] fn call(receiver: u32, key: &str{args}) -> u32;
                }}"#,
            );
            assert!(descriptor("", &source).is_ok(), "{source}");
        }
        let error = descriptor(
            "",
            r#"unsafe extern "C" {
                #[js(computed_method)]
                fn call(receiver: u32, key: &str, a: u32, b: u32, c: u32) -> u32;
            }"#,
        )
        .unwrap_err();
        assert!(error.contains("at most two"), "{error}");
    }

    #[test]
    fn a_shape_that_needs_a_receiver_says_so_on_the_declaration() {
        for (attr, arity) in [("method", 0), ("get", 0), ("set", 1), ("index_set", 2)] {
            let params: Vec<String> = (0..arity).map(|n| format!("a{n}: u32")).collect();
            let source = format!(
                r#"unsafe extern "C" {{ #[js({attr})] fn f({}); }}"#,
                params.join(", ")
            );
            let error = descriptor("", &source).unwrap_err();
            assert!(error.contains("at least"), "`{attr}` reported `{error}`");
        }
    }

    #[test]
    fn a_member_shape_with_a_module_is_a_static_and_takes_no_receiver() {
        // `Chart.version`: rooted at the module's export, so no argument at all.
        assert_eq!(
            descriptor(
                "chart.js",
                r#"unsafe extern "C" { #[js(get = "Chart.version")] fn v() -> u32; }"#,
            )
            .unwrap(),
            "mires.ext.3.g-.-.8,13.chart.jsChart.version",
        );
        // The same shape with no module needs the receiver it acts on.
        let error = descriptor(
            "",
            r#"unsafe extern "C" { #[js(get = "data")] fn f() -> u32; }"#,
        )
        .unwrap_err();
        assert!(error.contains("at least 1"), "{error}");
    }

    #[test]
    fn an_index_takes_a_path_and_may_take_none() {
        // Straight off the receiver.
        assert_eq!(
            descriptor(
                "",
                r#"unsafe extern "C" { #[js(index)] fn at(a: u32, k: u32) -> u32; }"#
            )
            .unwrap(),
            "mires.ext.3.i-.-.0,0.",
        );
        // Or after a walk: `a.data.datasets[k]`, which is one declaration and three operations.
        assert_eq!(
            descriptor(
                "",
                r#"unsafe extern "C" { #[js(index = "data.datasets")] fn at(a: u32, k: u32) -> u32; }"#,
            )
            .unwrap(),
            "mires.ext.3.i-.-.0,13.data.datasets",
        );
    }

    #[test]
    fn a_shape_rooted_at_a_binding_needs_a_name() {
        // The Rust name is the default, so this only bites when it is emptied deliberately.
        let error = descriptor(
            "chart.js",
            r#"unsafe extern "C" { #[js(call = "")] fn f(); }"#,
        )
        .unwrap_err();
        assert!(error.contains("needs a name"), "{error}");
    }

    #[test]
    fn a_declaration_without_a_shape_is_rejected() {
        let block: ItemForeignMod =
            syn::parse_str(r#"unsafe extern "C" { fn f(); }"#).expect("it parses");
        let ForeignItem::Fn(function) = &block.items[0] else {
            panic!()
        };
        let spec = ModuleSpecifier::new("m.js");
        let error = marker(spec.as_ref(), &function.attrs, &function.vis, &function.sig)
            .unwrap_err()
            .to_string();
        assert!(error.contains("needs a `#[js(..)]`"), "{error}");
    }

    #[test]
    fn a_per_declaration_module_overrides_the_blocks() {
        assert_eq!(
            descriptor(
                "chart.js",
                r#"unsafe extern "C" { #[js(new, module = "")] fn EventSource(u: u32); }"#,
            )
            .unwrap(),
            "mires.ext.3.n-.-.0,11.EventSource",
        );
    }

    #[test]
    fn global_roots_a_member_shape_that_would_otherwise_take_a_receiver() {
        // The flag is what this buys: without it a `get` with no module reads a property of
        // argument zero, and there is no argument to read one off.
        assert_eq!(
            descriptor(
                "",
                r#"unsafe extern "C" { #[js(global, get = "location.href")] fn href() -> u32; }"#,
            )
            .unwrap(),
            "mires.ext.3.gg.-.0,13.location.href",
        );
        // The same declaration without it needs the receiver it would have acted on.
        let error = descriptor(
            "",
            r#"unsafe extern "C" { #[js(get = "location.href")] fn href() -> u32; }"#,
        )
        .unwrap_err();
        assert!(error.contains("at least 1"), "{error}");
    }

    #[test]
    fn global_clears_the_blocks_module_and_refuses_to_sit_beside_one() {
        // The dashboard's shape: a browser global declared inside a block that names a package.
        assert_eq!(
            descriptor(
                "chart.js",
                r#"unsafe extern "C" { #[js(global, new = "EventSource")] fn source(u: &str) -> u32; }"#,
            )
            .unwrap(),
            "mires.ext.3.ng.-.0,11.EventSource",
        );
        let error = descriptor(
            "",
            r#"unsafe extern "C" { #[js(global, module = "chart.js", new = "Chart")] fn f(); }"#,
        )
        .unwrap_err();
        assert!(error.contains("two different roots"), "{error}");
    }

    #[test]
    fn a_call_and_a_new_are_global_without_the_flag_because_they_have_no_receiver() {
        // Unchanged by the flag's arrival: these two never acted on an argument.
        assert_eq!(
            descriptor(
                "",
                r#"unsafe extern "C" { #[js(new)] fn EventSource(u: &str) -> u32; }"#
            )
            .unwrap(),
            "mires.ext.3.n-.-.0,11.EventSource",
        );
        assert_eq!(
            descriptor(
                "",
                r#"unsafe extern "C" { #[js(call = "Math.max")] fn max(a: u32) -> u32; }"#
            )
            .unwrap(),
            "mires.ext.3.c-.-.0,8.Math.max",
        );
    }

    #[test]
    fn a_global_may_be_a_dotted_path_and_not_arbitrary_text() {
        assert!(is_js_name("EventSource"));
        assert!(is_js_name("Math.max"));
        assert!(is_js_name("$"));
        assert!(is_js_name("_a$1"));
        assert!(!is_js_name("1a"));
        assert!(!is_js_name("a-b"));
        assert!(!is_js_name("a..b"));
        assert!(!is_js_name(""));
    }

    #[test]
    fn the_expansion_keeps_the_signature_and_the_docs() {
        let block: ItemForeignMod = syn::parse_str(
            r#"unsafe extern "C" { /// docs
                #[js(new)] pub fn Chart(canvas: &str) -> u32; }"#,
        )
        .expect("it parses");
        let ForeignItem::Fn(function) = &block.items[0] else {
            panic!()
        };
        let spec = ModuleSpecifier::new("chart.js");
        let text = marker(spec.as_ref(), &function.attrs, &function.vis, &function.sig)
            .unwrap()
            .to_string();
        assert!(
            text.contains("pub fn Chart (canvas : & str) -> u32"),
            "{text}"
        );
        assert!(text.contains("doc"), "{text}");
        assert!(text.contains("inline (never)"), "{text}");
        assert!(text.contains("allow (unexpected_cfgs"), "{text}");
        assert!(
            text.contains("cfg_attr (mires , unsafe (link_section"),
            "{text}"
        );
        assert!(text.contains(":: core :: unreachable !"), "{text}");
        assert!(
            text.contains("mires JS binding 'Chart' is only available on the mires JS target"),
            "{text}"
        );
    }

    #[test]
    fn safe_bindings_reuse_the_foreign_descriptor_path() {
        let bindings: Bindings = syn::parse_str(
            r#"
                #[js(call = "Math.max")]
                pub fn max(a: f64, b: f64) -> f64;
            "#,
        )
        .unwrap();
        let text = expand_bindings(&bindings).unwrap().to_string();
        assert!(
            text.contains("pub fn max (a : f64 , b : f64) -> f64"),
            "{text}"
        );
        assert!(text.contains("mires.ext.3.c-.-.0,8.Math.max"), "{text}");
    }

    #[test]
    fn safe_bindings_accept_option_parameters() {
        let bindings: Bindings = syn::parse_str(
            r#"
                #[js(call = "fetch")]
                pub fn fetch(url: &str, init: Option<JsValue>) -> JsValue;

                pub type Element;
                impl Element {
                    pub fn set_attr(&self, name: &str, val: Option<&str>);
                }
            "#,
        )
        .unwrap();
        let text = expand_bindings(&bindings).unwrap().to_string();
        assert!(
            text.contains("pub fn fetch (url : & str , init : Option < JsValue >) -> JsValue"),
            "{text}"
        );
        assert!(text.contains("mires.ext.3.c-.-.0,5.fetch"), "{text}");
        assert!(text.contains("val : Option < & str >"), "{text}");
    }

    #[test]
    fn safe_bindings_accept_a_module_header() {
        let bindings: Bindings = syn::parse_str(
            r#"
                module = "chart.js";
                #[js(new = "Chart")]
                fn chart(canvas: JsValue) -> JsValue;
            "#,
        )
        .unwrap();
        let text = expand_bindings(&bindings).unwrap().to_string();
        assert!(
            text.contains("mires.ext.3.n-.-.8,5.chart.jsChart"),
            "{text}"
        );
    }

    #[test]
    fn a_parameter_declares_what_the_host_does_with_it() {
        let bindings: Bindings = syn::parse_str(
            r#"
                #[js(method = "write")]
                fn write(
                    sink: JsValue,
                    #[js(throws)] text: &str,
                );
            "#,
        )
        .unwrap();
        let text = expand_bindings(&bindings).unwrap().to_string();
        assert!(text.contains("mires.ext.3.s-.1x.0,5.write"), "{text}");
        // `#[js(..)]` is not an attribute rustc knows, so nothing of it survives the expansion.
        assert!(!text.contains("# [js"), "{text}");
        assert!(text.contains("text : & str"), "{text}");
    }

    #[test]
    fn a_parameter_fact_that_names_nothing_is_refused() {
        for (attr, why) in [
            ("#[js(reeds)]", "not a parameter fact"),
            ("#[js(host_string)]", "not a parameter fact"),
            ("#[js()]", "says at least one thing"),
            ("#[js(throws)] #[js(throws)]", "one `#[js(..)]`"),
        ] {
            let source = format!(
                r#"unsafe extern "C" {{ #[js(method = "m")] fn f(a: u32, {attr} b: u32); }}"#
            );
            let error = descriptor("", &source).expect_err("it is refused");
            assert!(error.contains(why), "`{attr}` reported `{error}`");
        }
    }

    #[test]
    fn variadic_encodes_on_call_new_method_and_computed_method() {
        for (module, source, expected) in [
            (
                "",
                r#"unsafe extern "C" { #[js(call = "console.log", variadic)] fn log(args: &[JsValue]); }"#,
                "mires.ext.3.cv.-.0,11.console.log",
            ),
            (
                "",
                r#"unsafe extern "C" { #[js(module = "react", call = "createElement", variadic)] fn create_element(tag: &str, props: JsValue, children: &[JsValue]) -> JsValue; }"#,
                "mires.ext.3.cv.-.5,13.reactcreateElement",
            ),
            (
                "",
                r#"unsafe extern "C" { #[js(method = "push", variadic)] fn array_push(arr: JsValue, items: JsArray<JsValue>) -> usize; }"#,
                "mires.ext.3.sv.-.0,4.push",
            ),
            (
                "",
                r#"unsafe extern "C" { #[js(method = "splice", variadic)] fn splice(arr: JsValue, start: usize, delete: usize, items: &[JsValue]) -> JsValue; }"#,
                "mires.ext.3.sv.-.0,6.splice",
            ),
            (
                "",
                r#"unsafe extern "C" { #[js(new = "Array", variadic)] fn new_array(items: &[JsValue]) -> JsValue; }"#,
                "mires.ext.3.nv.-.0,5.Array",
            ),
            (
                "pkg",
                r#"unsafe extern "C" { #[js(new = "Widget", variadic)] fn new_widget(name: &str, opts: &[JsValue]) -> JsValue; }"#,
                "mires.ext.3.nv.-.3,6.pkgWidget",
            ),
            (
                "",
                r#"unsafe extern "C" { #[js(computed_method, variadic)] fn invoke(obj: JsValue, key: &str, rest: &[JsValue]) -> JsValue; }"#,
                "mires.ext.3.mv.-.0,0.",
            ),
            (
                "",
                r#"unsafe extern "C" { #[js(computed_method, variadic)] fn invoke_many(obj: JsValue, key: &str, a: u32, b: u32, rest: &[JsValue]) -> JsValue; }"#,
                "mires.ext.3.mv.-.0,0.",
            ),
            (
                "",
                r#"unsafe extern "C" { #[js(call = "find", nullable, variadic)] fn find(args: &[JsValue]) -> Option<JsValue>; }"#,
                "mires.ext.3.cnv.-.0,4.find",
            ),
            (
                "",
                r#"unsafe extern "C" { #[js(call = "run", fallible, variadic)] fn run(args: &[JsValue]) -> Result<JsValue, JsValue>; }"#,
                "mires.ext.3.cfv.-.0,3.run",
            ),
            (
                "pkg",
                r#"unsafe extern "C" { #[js(global, method = "console.log", variadic)] fn glog(args: &[JsValue]); }"#,
                "mires.ext.3.sgv.-.0,11.console.log",
            ),
            (
                "",
                r#"unsafe extern "C" { #[js(global, computed_method = "window", variadic)] fn ginvoke(key: &str, args: &[JsValue]) -> JsValue; }"#,
                "mires.ext.3.mgv.-.0,6.window",
            ),
        ] {
            let encoded = descriptor(module, source).expect("valid variadic declaration");
            assert_eq!(encoded, expected, "{source}");
            let body = encoded
                .strip_prefix(mires_marker_abi::descriptor::PREFIX)
                .expect("descriptor prefix");
            let decoded = Descriptor::decode(body).expect("descriptor decodes cleanly");
            assert!(decoded.is_variadic(), "{source}");
        }

        // Also verify `js_bindings!` accepts `variadic` cleanly.
        let bindings: Bindings = syn::parse_str(
            r#"
                #[js(call = "console.log", variadic)]
                fn console_log(args: &[JsValue]);

                #[js(module = "react", call = "createElement", variadic)]
                fn create_element(tag: &str, props: JsValue, children: &[JsValue]) -> JsValue;

                #[js(method = "push", variadic)]
                fn array_push(arr: JsValue, items: JsArray<JsValue>) -> usize;

                #[js(new = "Array", variadic)]
                fn new_array(items: &[JsValue]) -> JsValue;
            "#,
        )
        .unwrap();
        let text = expand_bindings(&bindings).unwrap().to_string();
        assert!(text.contains("mires.ext.3.cv.-.0,11.console.log"), "{text}");
        assert!(
            text.contains("mires.ext.3.cv.-.5,13.reactcreateElement"),
            "{text}"
        );
        assert!(text.contains("mires.ext.3.sv.-.0,4.push"), "{text}");
        assert!(text.contains("mires.ext.3.nv.-.0,5.Array"), "{text}");
    }

    #[test]
    fn variadic_is_refused_on_non_call_shapes() {
        for (attr, params) in [
            (r#"get = "x", variadic"#, "obj: JsValue"),
            (r#"set = "x", variadic"#, "obj: JsValue, v: JsValue"),
            ("index, variadic", "obj: JsValue, k: usize"),
            ("index_set, variadic", "obj: JsValue, k: usize, v: JsValue"),
            ("has, variadic", "obj: JsValue, k: &str"),
        ] {
            let source =
                format!(r#"unsafe extern "C" {{ #[js({attr})] fn f({params}) -> JsValue; }}"#);
            let error = descriptor("", &source).expect_err("non-call variadic is refused");
            assert!(
                error.contains("`variadic` applies only to"),
                "`{attr}` reported `{error}`"
            );
        }
    }

    #[test]
    fn variadic_rejects_duplicate_and_value_arguments() {
        for (attr, why) in [
            (r#"call = "f", variadic, variadic"#, "duplicate `variadic`"),
            (
                r#"call = "f", variadic = "true""#,
                "`variadic` takes no value",
            ),
            (
                r#"call = "f", variadic = true"#,
                "`variadic` takes no value",
            ),
        ] {
            let source =
                format!(r#"unsafe extern "C" {{ #[js({attr})] fn f(args: &[JsValue]); }}"#);
            let error = descriptor("", &source).expect_err("invalid variadic attr is refused");
            assert!(error.contains(why), "`{attr}` reported `{error}`");
        }
    }

    #[test]
    fn variadic_requires_a_trailing_argument_to_spread() {
        for source in [
            r#"unsafe extern "C" { #[js(call = "f", variadic)] fn f(); }"#,
            r#"unsafe extern "C" { #[js(new = "Array", variadic)] fn new_array() -> JsValue; }"#,
            r#"unsafe extern "C" { #[js(method = "m", variadic)] fn m(recv: JsValue); }"#,
            r#"unsafe extern "C" { #[js(global, method = "console.log", variadic)] fn log(); }"#,
            r#"unsafe extern "C" { #[js(module = "pkg", method = "Api.call", variadic)] fn call(); }"#,
            r#"unsafe extern "C" { #[js(computed_method, variadic)] fn cm(recv: JsValue, key: &str); }"#,
            r#"unsafe extern "C" { #[js(global, computed_method = "window", variadic)] fn gcm(key: &str); }"#,
        ] {
            let error = descriptor("", source).expect_err("variadic without trailing arg refused");
            assert!(
                error.contains("at least one trailing argument to spread"),
                "`{source}` reported `{error}`"
            );
        }
    }

    #[test]
    fn marker_propagates_cfg_and_cfg_attr_gates_to_mod_and_reexport() {
        let block: syn::ItemForeignMod = syn::parse_str(
            r#"unsafe extern "C" {
                #[cfg(feature = "a")]
                #[cfg_attr(feature = "b", cfg(feature = "c"), allow(dead_code))]
                #[cfg_attr(feature = "d", allow(unused_variables))]
                #[doc = "hello"]
                #[js(call = "foo")]
                pub fn foo() -> u32;
            }"#,
        )
        .expect("parses");
        let syn::ForeignItem::Fn(function) = &block.items[0] else {
            panic!("expected fn");
        };
        let tokens =
            marker(None, &function.attrs, &function.vis, &function.sig).expect("marker expands");
        let file = syn::parse2::<syn::File>(tokens.clone()).expect("valid Rust file");
        assert_eq!(file.items.len(), 2, "expected mod + use: {tokens}");

        let syn::Item::Mod(item_mod) = &file.items[0] else {
            panic!("expected mod item");
        };
        let syn::Item::Use(item_use) = &file.items[1] else {
            panic!("expected use item");
        };
        let mod_rendered: Vec<String> = item_mod
            .attrs
            .iter()
            .map(|a| quote!(#a).to_string())
            .collect();
        let use_rendered: Vec<String> = item_use
            .attrs
            .iter()
            .map(|a| quote!(#a).to_string())
            .collect();
        assert!(
            mod_rendered
                .iter()
                .any(|a| a == r#"# [cfg (feature = "a")]"#),
            "{mod_rendered:?}"
        );
        assert!(
            mod_rendered
                .iter()
                .any(|a| a == r#"# [cfg_attr (feature = "b" , cfg (feature = "c"))]"#),
            "{mod_rendered:?}"
        );
        assert!(
            !mod_rendered
                .iter()
                .any(|a| a.contains("dead_code") || a.contains("unused_variables")),
            "non-gating cfg_attr must not leak onto mod: {mod_rendered:?}"
        );
        assert_eq!(
            use_rendered,
            vec![
                r#"# [cfg (feature = "a")]"#,
                r#"# [cfg_attr (feature = "b" , cfg (feature = "c"))]"#,
            ]
        );
    }
}
