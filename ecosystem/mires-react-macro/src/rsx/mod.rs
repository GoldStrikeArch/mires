//! Implementation of the `rsx!` procedural macro for `mires-react`.

mod ast;
mod expand;
mod parse;
#[cfg(test)]
mod tests;

use proc_macro2::TokenStream;

pub(crate) use self::ast::{
    AttrValue, ComponentAttr, ComponentElement, HtmlAttr, HtmlElement, RsxChild, RsxElse, RsxFor,
    RsxIf, RsxMatch, RsxNode, TextSegment,
};
pub(crate) use self::parse::parse_rsx_tokens;

use self::expand::{NodeExpander as _, PlainExpander};

/// Expands an `rsx!(...)` invocation into `::mires_react::__private::*` object-literal/JSX calls.
pub(crate) fn expand_rsx(input: TokenStream) -> syn::Result<TokenStream> {
    let node = parse_rsx_tokens(input)?;
    let mut plain = PlainExpander::default();
    Ok(plain.expand_node(&node))
}
