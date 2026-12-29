//! Common imports for `mires-react` applications and components.

pub use mires::JsInterfaceExt;
pub use mires_react_macro::{component, extern_components, rsx};

pub use crate::classes;
pub use crate::dom::{create_portal, create_portal_keyed, create_root, hydrate_root, Root};
pub use crate::element::{
    create_element, create_element_keyed, create_element_raw, create_element_raw_keyed, Component,
    Element, IntoExternJsProp, IntoKey, IntoPropValue, IntoReactNode, NumOrStr, ReactNode,
    RestProps,
};
pub use crate::events::{
    Callback, ChangeEvent, FocusEvent, FormEvent, IntoEventHandler, KeyboardEvent, MouseEvent,
    SelectChangeEvent, SyntheticEvent, TextAreaChangeEvent,
};
pub use crate::hooks::{
    create_context, create_js_context, try_use_js_context, use_callback, use_context,
    use_context_value, use_deferred_value, use_dom_ref, use_effect, use_effect_with_cleanup,
    use_id, use_js, use_js_context, use_layout_effect, use_layout_effect_with_cleanup, use_memo,
    use_promise, use_reducer, use_ref, use_state, use_sync_external_store, use_transition,
    use_typed_dom_ref, Context, Deferrable, DepValue, Dispatch, EveryRender, IntoDeps, JsContext,
    Memo, NodeRef, Ref, State, StateSetter, TransitionStarter,
};
pub use crate::primitives::{suspense, ErrorBoundary, IntoErrorFallback, Suspense};
#[cfg(feature = "ssr")]
pub use crate::server::{render_to_static_markup, render_to_string, SsrHtml};
pub use crate::style::{Classes, IntoClassPart, IntoStyle, Style};
