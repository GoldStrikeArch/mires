//! Implementation of `mires_react::extern_components!` for strongly typed external JS/npm React
//! components usable directly inside `rsx!`.

mod emit;
mod mixins;
mod parse;
mod setters;
#[cfg(test)]
mod tests;

use proc_macro2::TokenStream;

pub(crate) use self::mixins::emit_mixin_prop_methods;

use self::emit::emit_extern_component;
use self::parse::ExternComponentsBlock;

/// Expands `mires_react::extern_components! { ... }`.
pub(crate) fn expand_extern_components(input: TokenStream) -> syn::Result<TokenStream> {
    let block: ExternComponentsBlock = syn::parse2(input)?;
    let mut out = TokenStream::new();
    for item in &block.items {
        out.extend(emit_extern_component(&block, item)?);
    }
    Ok(out)
}
