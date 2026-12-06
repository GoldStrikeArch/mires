//! Common imports for `mires-react` applications and components.

pub use mires_react_macro::{component, rsx};

pub use crate::dom::{create_root, hydrate_root, Root};
pub use crate::element::{Component, Element, IntoKey, IntoPropValue, IntoReactNode, ReactNode};
pub use crate::events::{
    Callback, ChangeEvent, FocusEvent, FormEvent, IntoEventHandler, KeyboardEvent, MouseEvent,
    SyntheticEvent,
};
pub use crate::hooks::{
    create_context, use_context, use_dom_ref, use_effect, use_effect_with_cleanup, use_id,
    use_memo, use_ref, use_state, use_typed_dom_ref, Context, DepValue, EveryRender, IntoDeps,
    Memo, NodeRef, Ref, State, StateSetter,
};
pub use crate::server::{render_to_static_markup, render_to_string, SsrHtml};
