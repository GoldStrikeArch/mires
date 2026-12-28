//! Ergonomic, zero-`unsafe` React 19 bindings, hooks, events, client DOM mounting, SSR,
//! `rsx!`, and `#[component]` runtime support for `mires`.
//!
//! ## Server-side rendering
//!
//! Framework-managed SSR (`react-dom/server` in Next.js, TanStack Start, React Router, or a host
//! server entry) works with default features. Calling `mires_react::render_to_string` or
//! `mires_react::render_to_static_markup` directly from Rust (compiled direct-to-HTML SSR) is
//! opt-in so client bundles stay lean; enable `features = ["ssr"]` on `mires-react` in
//! `Cargo.toml`.

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;
#[cfg(not(mires))]
extern crate std;

pub mod dom;
mod dom_island;
pub mod element;
pub mod events;
pub mod hooks;
mod memo_cache;
#[cfg(not(mires))]
mod native_arena;
pub mod prelude;
pub mod primitives;
#[cfg(feature = "ssr")]
pub mod server;
#[cfg(feature = "ssr")]
mod ssr;
pub mod style;

#[doc(hidden)]
#[path = "private.rs"]
pub mod __private;

pub use mires::JsInterfaceExt;
pub use mires_react_macro::{component, extern_components, rsx};

pub use dom::{create_portal, create_portal_keyed, create_root, hydrate_root, Root};
pub use element::{
    create_element, create_element_keyed, create_element_raw, create_element_raw_keyed, Component,
    Element, IntoExternJsProp, IntoKey, IntoPropValue, IntoReactNode, NumOrStr, ReactNode,
    RestProps,
};
pub use events::{
    Callback, ChangeEvent, FocusEvent, FormEvent, IntoEventHandler, KeyboardEvent, MouseEvent,
    ReactEvent, SelectChangeEvent, SyntheticEvent, TextAreaChangeEvent,
};
pub use hooks::{
    create_context, create_js_context, try_use_js_context, use_callback, use_context,
    use_context_value, use_deferred_value, use_dom_ref, use_effect, use_effect_with_cleanup,
    use_id, use_js, use_js_context, use_layout_effect, use_layout_effect_with_cleanup, use_memo,
    use_promise, use_reducer, use_ref, use_state, use_sync_external_store, use_transition,
    use_typed_dom_ref, Context, Deferrable, DepValue, Dispatch, EveryRender, IntoDeps, JsContext,
    Memo, NodeRef, Ref, State, StateSetter, TransitionStarter,
};
pub use primitives::{suspense, ErrorBoundary, IntoErrorFallback, Suspense};
#[cfg(feature = "ssr")]
pub use server::{render_to_static_markup, render_to_string, SsrHtml};
pub use style::{Classes, IntoClassPart, IntoStyle, Style};

#[cfg(test)]
extern crate self as mires_react;

#[cfg(test)]
mod tests {
    use alloc::boxed::Box;
    use alloc::format;
    use alloc::rc::Rc;
    use alloc::string::String;
    use alloc::vec;
    use alloc::vec::Vec;
    use core::cell::Cell;
    use core::mem::size_of;

    use mires::{HostBox, HostHandle, JsArray, JsFn, JsObject, JsString, JsValue};

    use crate::prelude::*;

    #[test]
    fn opaque_react_handles_are_single_host_words_with_ts_types() {
        assert_eq!(size_of::<Element>(), size_of::<HostHandle>());
        assert_eq!(size_of::<ReactNode>(), size_of::<HostHandle>());
        assert_eq!(size_of::<Component>(), size_of::<HostHandle>());
        assert_eq!(size_of::<Component<String>>(), size_of::<HostHandle>());
        assert_eq!(size_of::<SyntheticEvent>(), size_of::<HostHandle>());
        assert_eq!(size_of::<MouseEvent>(), size_of::<HostHandle>());
        assert_eq!(size_of::<ChangeEvent>(), size_of::<HostHandle>());
        assert_eq!(size_of::<TextAreaChangeEvent>(), size_of::<HostHandle>());
        assert_eq!(size_of::<SelectChangeEvent>(), size_of::<HostHandle>());
        assert_eq!(size_of::<FormEvent>(), size_of::<HostHandle>());
        assert_eq!(size_of::<KeyboardEvent>(), size_of::<HostHandle>());
        assert_eq!(size_of::<FocusEvent>(), size_of::<HostHandle>());
        assert_eq!(size_of::<NodeRef>(), size_of::<HostHandle>());
        assert_eq!(size_of::<NodeRef<Element>>(), size_of::<HostHandle>());
        assert_eq!(size_of::<Context<String>>(), size_of::<HostHandle>());
        assert_eq!(size_of::<Root>(), size_of::<HostHandle>());
        assert_eq!(size_of::<RestProps>(), size_of::<HostHandle>());
        #[cfg(feature = "ssr")]
        assert_eq!(size_of::<SsrHtml>(), size_of::<JsValue>());
        assert_eq!(
            size_of::<crate::__private::MemoCache>(),
            size_of::<JsValue>()
        );
        assert_eq!(
            size_of::<
                crate::__private::RawExportPropsWithExt<String, crate::__private::RestButtonAttrs>,
            >(),
            size_of::<HostHandle>()
        );
        assert_eq!(
            size_of::<crate::__private::RawExportPropsOnlyExt<crate::__private::RestHtmlAttrs>>(),
            size_of::<HostHandle>()
        );

        assert_eq!(Element::__MIRES_TS_TYPE, "React.ReactElement");
        assert_eq!(Element::__MIRES_TS_IMPORT, "* as React from \"react\"");
        assert_eq!(ReactNode::__MIRES_TS_TYPE, "React.ReactNode");
        assert_eq!(ReactNode::__MIRES_TS_IMPORT, "* as React from \"react\"");
        assert_eq!(Component::<()>::__MIRES_TS_TYPE, "React.ComponentType<any>");
        assert_eq!(
            Component::<()>::__MIRES_TS_IMPORT,
            "* as React from \"react\""
        );
        assert_eq!(SyntheticEvent::__MIRES_TS_TYPE, "React.SyntheticEvent");
        assert_eq!(MouseEvent::__MIRES_TS_TYPE, "React.MouseEvent");
        assert_eq!(
            ChangeEvent::__MIRES_TS_TYPE,
            "React.ChangeEvent<HTMLInputElement>"
        );
        assert_eq!(
            TextAreaChangeEvent::__MIRES_TS_TYPE,
            "React.ChangeEvent<HTMLTextAreaElement>"
        );
        assert_eq!(
            TextAreaChangeEvent::__MIRES_TS_IMPORT,
            "* as React from \"react\""
        );
        assert_eq!(
            SelectChangeEvent::__MIRES_TS_TYPE,
            "React.ChangeEvent<HTMLSelectElement>"
        );
        assert_eq!(
            SelectChangeEvent::__MIRES_TS_IMPORT,
            "* as React from \"react\""
        );
        assert_eq!(FormEvent::__MIRES_TS_TYPE, "React.FormEvent");
        assert_eq!(KeyboardEvent::__MIRES_TS_TYPE, "React.KeyboardEvent");
        assert_eq!(FocusEvent::__MIRES_TS_TYPE, "React.FocusEvent");
        assert_eq!(
            NodeRef::<JsValue>::__MIRES_TS_TYPE,
            "React.RefObject<T | null>"
        );
        assert_eq!(Context::<i32>::__MIRES_TS_TYPE, "React.Context<any>");
        assert_eq!(JsContext::<String>::__MIRES_TS_TYPE, "React.Context<T>");
        assert_eq!(NumOrStr::__MIRES_TS_TYPE, "number | string");
        assert_eq!(Style::__MIRES_TS_TYPE, "React.CSSProperties");
        assert_eq!(Style::__MIRES_TS_IMPORT, "* as React from \"react\"");
        assert_eq!(Root::__MIRES_TS_TYPE, "ReactDOM.Root");
        assert_eq!(
            Root::__MIRES_TS_IMPORT,
            "* as ReactDOM from \"react-dom/client\""
        );
        assert_eq!(RestProps::__MIRES_TS_TYPE, "Record<string, unknown>");
        assert_eq!(
            crate::__private::RawExportPropsWithExt::<(), ()>::__MIRES_TS_TYPE,
            "T&Omit<E, keyof T>"
        );
        assert_eq!(
            crate::__private::RawExportPropsOnlyExt::<()>::__MIRES_TS_TYPE,
            "E"
        );
        assert_eq!(
            crate::__private::RestAnyAttrs::__MIRES_TS_TYPE,
            "Record<string, unknown>"
        );
        assert_eq!(
            crate::__private::RestHtmlAttrs::__MIRES_TS_TYPE,
            "React.HTMLAttributes<HTMLElement>&React.RefAttributes<HTMLElement>"
        );
        assert_eq!(
            crate::__private::RestHtmlAttrs::__MIRES_TS_IMPORT,
            "* as React from \"react\""
        );
        assert_eq!(
            crate::__private::RestButtonAttrs::__MIRES_TS_TYPE,
            "React.ButtonHTMLAttributes<HTMLButtonElement>&React.RefAttributes<HTMLButtonElement>"
        );
        assert_eq!(
            crate::__private::RestInputAttrs::__MIRES_TS_TYPE,
            "React.InputHTMLAttributes<HTMLInputElement>&React.RefAttributes<HTMLInputElement>"
        );
        assert_eq!(
            crate::__private::RestAnchorAttrs::__MIRES_TS_TYPE,
            "React.AnchorHTMLAttributes<HTMLAnchorElement>&React.RefAttributes<HTMLAnchorElement>"
        );
        assert_eq!(
            crate::__private::RestTextareaAttrs::__MIRES_TS_TYPE,
            "React.TextareaHTMLAttributes<HTMLTextAreaElement>&React.RefAttributes<HTMLTextAreaElement>"
        );
        assert_eq!(
            crate::__private::RestSelectAttrs::__MIRES_TS_TYPE,
            "React.SelectHTMLAttributes<HTMLSelectElement>&React.RefAttributes<HTMLSelectElement>"
        );
        assert_eq!(
            crate::__private::RestFormAttrs::__MIRES_TS_TYPE,
            "React.FormHTMLAttributes<HTMLFormElement>&React.RefAttributes<HTMLFormElement>"
        );
        assert_eq!(
            crate::__private::RestLabelAttrs::__MIRES_TS_TYPE,
            "React.LabelHTMLAttributes<HTMLLabelElement>&React.RefAttributes<HTMLLabelElement>"
        );
        assert_eq!(
            crate::__private::RestImgAttrs::__MIRES_TS_TYPE,
            "React.ImgHTMLAttributes<HTMLImageElement>&React.RefAttributes<HTMLImageElement>"
        );
        assert_eq!(
            crate::__private::RestSvgAttrs::__MIRES_TS_TYPE,
            "React.SVGProps<SVGSVGElement>"
        );
        assert_eq!(
            crate::__private::RestSvgAttrs::__MIRES_TS_IMPORT,
            "* as React from \"react\""
        );
    }

    #[test]
    fn non_copy_type_params_keep_handles_copy_or_clone() {
        fn assert_copy<T: Copy>() {}

        struct NonCopyNonClone;

        assert_copy::<Component<NonCopyNonClone>>();
        assert_copy::<StateSetter<NonCopyNonClone>>();
        assert_copy::<Dispatch<NonCopyNonClone>>();
        assert_copy::<TransitionStarter>();
        assert_copy::<Context<NonCopyNonClone>>();
        assert_copy::<NodeRef>();
        assert_copy::<NodeRef<NonCopyNonClone>>();
        assert_copy::<Style>();
        assert_copy::<State<NonCopyNonClone>>();
        assert_copy::<Memo<NonCopyNonClone>>();
        assert_copy::<Ref<NonCopyNonClone>>();
        assert_copy::<Callback<NonCopyNonClone>>();
        assert_copy::<RestProps>();
        assert_copy::<
            crate::__private::RawExportPropsWithExt<
                NonCopyNonClone,
                crate::__private::RestButtonAttrs,
            >,
        >();
        assert_copy::<crate::__private::RawExportPropsOnlyExt<NonCopyNonClone>>();
    }

    #[test]
    fn callback_clone_emit_from_and_noop_work_natively() {
        let total = Rc::new(Cell::new(0_i32));
        let total_ref = Rc::clone(&total);

        let cb = Callback::new(move |delta: i32| {
            total_ref.set(total_ref.get() + delta);
        });
        let cb2 = cb;

        cb.emit(10);
        cb2.emit(32);
        assert_eq!(total.get(), 42);

        let from_closure: Callback<i32> = {
            let total_ref = Rc::clone(&total);
            (move |delta: i32| total_ref.set(total_ref.get() + delta)).into()
        };
        from_closure.emit(8);
        assert_eq!(total.get(), 50);

        struct NonClonePayload(i32);
        let seen = Rc::new(Cell::new(0_i32));
        let seen_ref = Rc::clone(&seen);
        let non_clone_cb = Callback::new(move |p: NonClonePayload| {
            seen_ref.set(p.0);
        });
        let non_clone_cb2 = non_clone_cb;
        non_clone_cb.emit(NonClonePayload(12));
        assert_eq!(seen.get(), 12);
        non_clone_cb2.emit(NonClonePayload(99));
        assert_eq!(seen.get(), 99);

        let noop: Callback<NonClonePayload> = Callback::noop();
        noop.emit(NonClonePayload(1));
        let default_cb: Callback<i32> = Callback::default();
        default_cb.emit(123);
        assert_eq!(format!("{default_cb:?}"), "Callback(\"..\")");
    }

    #[test]
    fn host_box_state_and_ref_support_nested_shared_borrows_and_mutation() {
        let state = State::from_box(HostBox::new(String::from("hello")));
        let state_copy = state;
        assert_eq!(state.with(String::len), 5);
        assert_eq!(state_copy.get(), "hello");
        let combined = state.with(|a| state_copy.with(|b| a.len() + b.len()));
        assert_eq!(combined, 10);

        let memo = Memo::from_box(HostBox::new(vec![1_i32, 2, 3]));
        let memo_copy = memo;
        assert_eq!(memo.with(Vec::len), 3);
        assert_eq!(memo_copy.get(), vec![1, 2, 3]);

        let r = Ref::from_box(HostBox::new(10_i32));
        let r_copy = r;
        assert_eq!(r.get(), 10);
        r.with_mut(|n| *n += 5);
        assert_eq!(r_copy.with_ref(|n| *n), 15);
        r.set(42);
        assert_eq!(r_copy.get(), 42);
        assert_eq!(r.replace(7), 42);
        assert_eq!(r_copy.get(), 7);
    }

    #[test]
    #[should_panic(expected = "already borrowed")]
    fn ref_reentrant_mut_borrow_panics_on_host() {
        let r = Ref::from_box(HostBox::new(1_i32));
        r.with_ref(|_| {
            r.with_mut(|n| *n += 1);
        });
    }

    #[test]
    #[should_panic(expected = "only available on the mires JS target")]
    fn use_id_panics_cleanly_on_native_host() {
        let _ = use_id();
    }

    #[test]
    #[should_panic(expected = "only available on the mires JS target")]
    fn props_new_panics_cleanly_on_native_host() {
        let _ = crate::__private::props_new();
    }

    #[test]
    fn trait_implementations_and_private_contract_typecheck() {
        fn assert_into_node<T: IntoReactNode>() {}
        fn assert_into_prop<T: IntoPropValue>() {}
        fn assert_into_key<T: IntoKey>() {}
        fn assert_into_deps<T: IntoDeps>() {}
        fn assert_into_event<E, H: IntoEventHandler<E>>() {}

        assert_into_node::<ReactNode>();
        assert_into_node::<Element>();
        assert_into_node::<()>();
        assert_into_node::<bool>();
        assert_into_node::<&str>();
        assert_into_node::<String>();
        assert_into_node::<&String>();
        assert_into_node::<JsString>();
        assert_into_node::<JsValue>();
        assert_into_node::<i8>();
        assert_into_node::<i16>();
        assert_into_node::<i32>();
        assert_into_node::<i64>();
        assert_into_node::<isize>();
        assert_into_node::<u8>();
        assert_into_node::<u16>();
        assert_into_node::<u32>();
        assert_into_node::<u64>();
        assert_into_node::<usize>();
        assert_into_node::<f32>();
        assert_into_node::<f64>();
        assert_into_node::<Option<Element>>();
        assert_into_node::<Vec<Element>>();
        assert_into_node::<&[ReactNode]>();

        assert_into_prop::<bool>();
        assert_into_prop::<i8>();
        assert_into_prop::<i16>();
        assert_into_prop::<i32>();
        assert_into_prop::<i64>();
        assert_into_prop::<isize>();
        assert_into_prop::<u8>();
        assert_into_prop::<u16>();
        assert_into_prop::<u32>();
        assert_into_prop::<u64>();
        assert_into_prop::<usize>();
        assert_into_prop::<f32>();
        assert_into_prop::<f64>();
        assert_into_prop::<&str>();
        assert_into_prop::<String>();
        assert_into_prop::<&String>();
        assert_into_prop::<JsString>();
        assert_into_prop::<JsValue>();
        assert_into_prop::<JsObject>();
        assert_into_prop::<JsArray<JsValue>>();
        assert_into_prop::<JsArray<i32>>();
        assert_into_prop::<Element>();
        assert_into_prop::<ReactNode>();
        assert_into_prop::<HostHandle>();
        assert_into_prop::<NodeRef>();
        assert_into_prop::<Option<&str>>();
        assert_into_prop::<JsFn<(MouseEvent,), ()>>();
        assert_into_prop::<RestProps>();

        assert_into_key::<&str>();
        assert_into_key::<String>();
        assert_into_key::<&String>();
        assert_into_key::<JsString>();
        assert_into_key::<i8>();
        assert_into_key::<i16>();
        assert_into_key::<i32>();
        assert_into_key::<i64>();
        assert_into_key::<isize>();
        assert_into_key::<u8>();
        assert_into_key::<u16>();
        assert_into_key::<u32>();
        assert_into_key::<u64>();
        assert_into_key::<usize>();
        assert_into_key::<JsValue>();

        assert_into_deps::<()>();
        assert_into_deps::<EveryRender>();
        assert_into_deps::<bool>();
        assert_into_deps::<i32>();
        assert_into_deps::<usize>();
        assert_into_deps::<f64>();
        assert_into_deps::<&str>();
        assert_into_deps::<String>();
        assert_into_deps::<&String>();
        assert_into_deps::<JsString>();
        assert_into_deps::<JsValue>();
        assert_into_deps::<State<i32>>();
        assert_into_deps::<&State<i32>>();
        assert_into_deps::<Memo<i32>>();
        assert_into_deps::<(i32,)>();
        assert_into_deps::<(i32, &str)>();
        assert_into_deps::<(i32, String, bool)>();
        assert_into_deps::<(i32, &str, bool, JsValue)>();
        assert_into_deps::<[i32; 3]>();

        assert_into_event::<MouseEvent, fn(MouseEvent)>();
        assert_into_event::<MouseEvent, Callback<MouseEvent>>();
        assert_into_event::<MouseEvent, &Callback<MouseEvent>>();
        assert_into_event::<MouseEvent, Option<Callback<MouseEvent>>>();
        assert_into_event::<MouseEvent, Option<&Callback<MouseEvent>>>();
        assert_into_event::<MouseEvent, JsFn<(MouseEvent,), ()>>();
        assert_into_event::<MouseEvent, Option<JsFn<(MouseEvent,), ()>>>();
        assert_into_event::<ChangeEvent, Callback<ChangeEvent>>();
        assert_into_event::<ChangeEvent, Option<Callback<ChangeEvent>>>();
        assert_into_event::<TextAreaChangeEvent, fn(TextAreaChangeEvent)>();
        assert_into_event::<TextAreaChangeEvent, Callback<TextAreaChangeEvent>>();
        assert_into_event::<TextAreaChangeEvent, Option<Callback<TextAreaChangeEvent>>>();
        assert_into_event::<SelectChangeEvent, fn(SelectChangeEvent)>();
        assert_into_event::<SelectChangeEvent, Callback<SelectChangeEvent>>();
        assert_into_event::<SelectChangeEvent, Option<Callback<SelectChangeEvent>>>();
        assert_into_event::<KeyboardEvent, Callback<KeyboardEvent>>();
        assert_into_event::<FormEvent, Callback<FormEvent>>();
        assert_into_event::<FocusEvent, Callback<FocusEvent>>();
        assert_into_event::<SyntheticEvent, Callback<SyntheticEvent>>();

        struct SurfaceArgs {
            el: Element,
            node: ReactNode,
            container: JsValue,
            mouse: MouseEvent,
            change: ChangeEvent,
            textarea_change: TextAreaChangeEvent,
            select_change: SelectChangeEvent,
            key_ev: KeyboardEvent,
            form_ev: FormEvent,
            focus_ev: FocusEvent,
            synth_ev: SyntheticEvent,
        }

        // Type-check runtime hooks, DOM, SSR, events, and `__private` helper signatures.
        fn check_full_surface(args: SurfaceArgs) {
            let SurfaceArgs {
                el,
                node,
                container,
                mouse,
                change,
                textarea_change,
                select_change,
                key_ev,
                form_ev,
                focus_ev,
                synth_ev,
            } = args;
            let _ = (el.as_node(), el.into_value(), ReactNode::from(el));
            let _ = ReactNode::from_iter([el, el]);
            let _ = [el, el].into_iter().collect::<ReactNode>();

            mouse.prevent_default();
            mouse.stop_propagation();
            let _ = (
                mouse.target(),
                mouse.current_target(),
                mouse.button(),
                mouse.client_x(),
                mouse.client_y(),
                mouse.alt_key(),
                mouse.ctrl_key(),
                mouse.meta_key(),
                mouse.shift_key(),
                SyntheticEvent::from(mouse),
            );
            let _ = (
                change.target_value(),
                change.target_checked(),
                textarea_change.target_value(),
                textarea_change.target(),
                textarea_change.current_target(),
                textarea_change.as_synthetic(),
                SyntheticEvent::from(textarea_change),
                select_change.target_value(),
                select_change.target(),
                select_change.current_target(),
                select_change.as_synthetic(),
                SyntheticEvent::from(select_change),
                key_ev.key(),
                key_ev.code(),
                key_ev.alt_key(),
                key_ev.ctrl_key(),
                key_ev.meta_key(),
                key_ev.shift_key(),
                form_ev.target(),
                focus_ev.current_target(),
                synth_ev.target(),
            );

            let (count, set_count) = use_state(|| 0_i32);
            set_count.set(1);
            set_count.update(|n| *n + 1);
            use_effect(|| {}, ());
            use_effect(|| {}, EveryRender);
            use_effect(|| {}, (count.get(), "k"));
            use_effect_with_cleanup(|| Some(Box::new(|| {}) as Box<dyn FnOnce()>), ());
            use_effect_with_cleanup(|| Some(Box::new(|| {})), ());
            use_effect_with_cleanup(|| Some(|| {}), ());
            use_layout_effect_with_cleanup(
                move || {
                    if count.get() == 0 {
                        return None;
                    }
                    Some(Box::new(|| {}))
                },
                count.get(),
            );
            let _memo = use_memo(|| 123_i32, count.get());
            let r = use_ref(|| String::from("abc"));
            r.set(String::from("def"));
            let dom_ref = use_dom_ref();
            let _ = (dom_ref.current(), dom_ref.current_raw());
            let typed_ref: NodeRef<Element> = use_typed_dom_ref::<Element>();
            let _: Option<Element> = typed_ref.current();
            let _id = use_id();

            let ctx = create_context(0_i32);
            let _provided: Element = ctx.provider(5, node);
            let _ctx_val: State<i32> = use_context(&ctx);

            let root = create_root(container);
            root.render(el);
            root.unmount();
            let _hydrated = hydrate_root(container, el);

            #[cfg(feature = "ssr")]
            {
                let _html: String = render_to_string(el);
                let _static_html: String = render_to_static_markup(el);
            }

            let props = crate::__private::props_new();
            crate::__private::props_set(&props, "id", "app");
            crate::__private::props_set(&props, "ref", dom_ref);
            crate::__private::props_set_event::<MouseEvent, _>(
                &props,
                "onClick",
                |e: MouseEvent| {
                    e.prevent_default();
                },
            );
            crate::__private::props_set_children(&props, crate::__private::into_react_node("hi"));
            crate::__private::props_set_children_slice(&props, &[node]);
            let _ = crate::__private::children_from_slice(&[node]);
            let packed = crate::__private::pack_rust_props(42_i32);
            let _ =
                crate::__private::unpack_rust_props::<i32, i32>(packed.as_value(), "Demo", |v| *v);
            let packed_rest =
                crate::__private::pack_rust_props_with_rest(42_i32, Some(RestProps::new()));
            let _ = crate::__private::unpack_rust_props_declared::<i32, i32>(
                packed_rest.as_value(),
                |v| *v,
            );
            crate::__private::warn_dropped_props_dev(packed.as_value(), "Demo");
            let f: JsFn<(JsValue,), Element> = JsFn::new(move |_raw: JsValue| el);
            let _reg: Component<i32> =
                crate::__private::register_component(f, "Demo", "demo::Demo");
            let _ = crate::__private::jsx_component_with_ref_unkeyed(_reg, packed_rest);
            let _ = crate::__private::jsx_component_with_ref_keyed(_reg, packed_rest, container);
            let _ = crate::__private::jsx_type_with_ref_unkeyed(container, packed_rest);
            let _ = crate::__private::jsx_type_with_ref_keyed(container, packed_rest, container);
        }

        let _keep: fn(SurfaceArgs) = check_full_surface;
    }

    #[test]
    fn rsx_and_component_compile_with_inferred_event_closures_and_optional_string_literals() {
        #[component]
        fn DemoCard(title: String, subtitle: Option<String>, children: ReactNode) -> Element {
            rsx! {
                <section class="demo">
                    <h2>{title}</h2>
                    {subtitle.map(|s| rsx! { <p>{s}</p> })}
                    <div>{children}</div>
                </section>
            }
        }

        fn check_ergonomics(
            on_toggle: Callback<MouseEvent>,
            on_area_change: Callback<TextAreaChangeEvent>,
            on_select_change: Callback<SelectChangeEvent>,
            on_form_change: Callback<FormEvent>,
        ) -> Element {
            rsx! {
                <>
                    <DemoCard title="No Subtitle">
                        <input on_change={move |e| { let _ = e.target_value(); }} />
                        <textarea on_change={on_area_change} on_input={move |e| { let _ = e.target_value(); }} />
                        <select on_change={on_select_change} on_input={move |e| { let _ = e.target_value(); }}>
                            <option value="a">"A"</option>
                        </select>
                        <button on_click={on_toggle}>"Toggle"</button>
                    </DemoCard>
                    <DemoCard title="Lit Subtitle" subtitle="Direct string literal">
                        <form on_change={on_form_change} on_submit={move |e| e.prevent_default()}>
                            <button on_click={move |e| e.stop_propagation()}>"Submit"</button>
                        </form>
                    </DemoCard>
                    <DemoCard title="Some Subtitle" subtitle={Some(String::from("Explicit Some"))}>
                        <span>"ok"</span>
                    </DemoCard>
                    <DemoCard title="Owned Subtitle" subtitle={String::from("Direct String")}>
                        <span>"ok"</span>
                    </DemoCard>
                    <DemoCard title="None Subtitle" subtitle={None}>
                        <span>"ok"</span>
                    </DemoCard>
                </>
            }
        }

        type ErgonomicsFn = fn(
            Callback<MouseEvent>,
            Callback<TextAreaChangeEvent>,
            Callback<SelectChangeEvent>,
            Callback<FormEvent>,
        ) -> Element;
        let _keep: ErgonomicsFn = check_ergonomics;
    }

    #[test]
    fn use_sync_external_store_distinguishes_stateless_and_capturing_subscribers() {
        type Unsubscribe = Option<Box<dyn FnOnce()>>;
        type SubFnPtr = fn(Callback<()>) -> Unsubscribe;

        fn global_sub(_cb: Callback<()>) -> Unsubscribe {
            None
        }

        fn check_stateless<F: Fn(Callback<()>) -> Unsubscribe + 'static>(_: &F) -> bool {
            crate::hooks::subscriber_is_stateless::<F>()
        }

        let non_capturing = |_cb: Callback<()>| None;
        let room = String::from("lobby");
        let capturing = move |_cb: Callback<()>| {
            let _ = &room;
            None
        };
        let fn_ptr: SubFnPtr = global_sub;

        assert!(check_stateless(&global_sub));
        assert!(check_stateless(&non_capturing));
        assert!(!check_stateless(&capturing));
        assert!(!check_stateless(&fn_ptr));

        fn check_room_subscriber_typechecks(room: String) -> State<Vec<String>> {
            let room_sub = room.clone();
            use_sync_external_store(
                move |_cb| {
                    let _ = &room_sub;
                    None
                },
                move || vec![room.clone()],
                None::<fn() -> Vec<String>>,
            )
        }
        let _keep: fn(String) -> State<Vec<String>> = check_room_subscriber_typechecks;
    }

    #[test]
    fn private_memo_jsx_ssr_extern_and_export_contracts_typecheck() {
        use crate::__private::{
            export_decode_prop, extern_prop_probe, memo_sentinel, MemoCache, RawExportProps,
        };

        #[derive(Clone)]
        struct CustomStruct {
            _id: u32,
        }
        struct NonCloneStruct {
            _id: u32,
        }

        let direct_str = String::from("hi");
        let fallback_custom = CustomStruct { _id: 1 };
        assert!(extern_prop_probe(&42_i32).is_direct_prop());
        assert!(extern_prop_probe(&direct_str).is_direct_prop());
        assert!(!extern_prop_probe(&fallback_custom).is_direct_prop());
        assert_eq!(
            size_of::<crate::__private::ExternPropProbe<CustomStruct>>(),
            0
        );

        let (thunk_num, thunk_setter) =
            crate::__private::use_state_with_thunk(mires::js_once(|| {
                crate::__private::make_state_init_thunk(|| 0)
            }));
        thunk_setter.set(7_u32);
        assert_eq!(thunk_num.get(), 0_u32);

        let (thunk_non_clone, _) = crate::__private::use_state_with_thunk(mires::js_once(|| {
            crate::__private::make_state_init_thunk(|| NonCloneStruct { _id: 11 })
        }));
        assert_eq!(thunk_non_clone.with(|v| v._id), 11);

        fn check_private_runtime_helpers(
            el: Element,
            node: ReactNode,
            comp: Component<i32>,
            raw: JsValue,
        ) {
            let cache = MemoCache::new(0);
            let _cache_raw: JsValue = cache.as_value();
            let _sentinel: JsValue = memo_sentinel();

            let props = crate::__private::obj2(
                "className",
                crate::__private::prop_val("card"),
                "children",
                crate::__private::arr2(
                    crate::__private::node_val(node),
                    crate::__private::node_val("hi"),
                ),
            );
            crate::__private::prop_set(
                &props,
                "onClick",
                crate::__private::event_closure_val::<MouseEvent, _>(|e| e.prevent_default()),
            );
            crate::__private::prop_set(
                &props,
                "onFocus",
                crate::__private::event_val::<FocusEvent, _>(Callback::<FocusEvent>::noop()),
            );
            let key = crate::__private::into_key(1_i32);
            let _ = crate::__private::jsx_tag_unkeyed("div", props);
            let _ = crate::__private::jsx_tag_keyed("div", props, key);
            let _ = crate::__private::jsxs_tag_unkeyed("div", props);
            let _ = crate::__private::jsxs_tag_keyed("div", props, key);
            let _ = crate::__private::jsx_fragment_unkeyed(props);
            let _ = crate::__private::jsx_fragment_keyed(props, key);
            let _ = crate::__private::jsxs_fragment_unkeyed(props);
            let _ = crate::__private::jsxs_fragment_keyed(props, key);
            let _ = crate::__private::jsx_component_unkeyed(comp, props);
            let _ = crate::__private::jsx_component_keyed(comp, props, key);
            let _ = crate::__private::jsxs_component_unkeyed(comp, props);
            let _ = crate::__private::jsxs_component_keyed(comp, props, key);

            let _ = crate::__private::set_fresh_element_key(el, key);
            let _ = crate::__private::clone_element_with_key(el, key);
            #[cfg(feature = "ssr")]
            {
                let frag: SsrHtml = crate::__private::ssr_add(
                    crate::__private::ssr_html_from_str("<div"),
                    crate::__private::ssr_add(
                        crate::__private::ssr_attr_normal(" class=\"", "a"),
                        crate::__private::ssr_child(42_i32),
                    ),
                );
                let _ = crate::__private::ssr_html_element(frag);
                let _ = crate::__private::ssr_html_node(frag);
            }

            let _raw_type_check: Option<RawExportProps<CustomStruct>> = None;
            crate::__private::assert_props_object(raw);
            let _: CustomStruct = export_decode_prop::<CustomStruct>(raw);
            let _: NonCloneStruct = export_decode_prop::<NonCloneStruct>(raw);
            let v = 42_i32;
            let _ = extern_prop_probe(&v).into_extern_prop(v);
            let cv = CustomStruct { _id: 1 };
            let _ = extern_prop_probe(&cv).into_extern_prop(cv);
        }
        let _keep: fn(Element, ReactNode, Component<i32>, JsValue) = check_private_runtime_helpers;
    }

    #[test]
    fn breakthroughs_components_flattened_keyed_cache_context_and_ssr_typecheck() {
        #[derive(Clone)]
        struct ItemRow {
            id: i32,
            vals: [i32; 4],
            label: String,
        }

        #[component]
        fn LeafCell(cell_id: i32, val: i32, active: bool, on_pick: Callback<i32>) -> Element {
            rsx! {
                <td data-id={cell_id} aria-selected={active} on_click={move |_| on_pick.emit(cell_id)}>
                    {val}
                </td>
            }
        }

        #[component]
        fn NestedRow(row: ItemRow, active_id: i32, on_pick: Callback<i32>) -> Element {
            let rid = row.id;
            let cells: Vec<Element> = row
                .vals
                .iter()
                .enumerate()
                .map(|(i, &v)| {
                    let cid = rid * 4 + (i as i32);
                    rsx! { <LeafCell key={i as i32} cell_id={cid} val={v} active={cid == active_id} on_pick={on_pick} /> }
                })
                .collect();
            rsx! {
                <tr data-row={rid} title={row.label}>
                    {cells}
                </tr>
            }
        }

        #[component(export)]
        pub fn GridApp() -> Element {
            let (rows, _set_rows) = use_state(|| {
                vec![ItemRow {
                    id: 0,
                    vals: [1, 2, 3, 4],
                    label: String::from("r0"),
                }]
            });
            let (active, set_active) = use_state(|| 0_i32);
            let active_val = active.get();
            let on_pick = Callback::new(move |id: i32| set_active.set(id));
            let row_els: Vec<Element> = rows.with(|list| {
                list.iter()
                    .map(|r| {
                        rsx! { <NestedRow key={r.id} row={r.clone()} active_id={active_val} on_pick={on_pick} /> }
                    })
                    .collect()
            });
            let ctx = create_context(active_val);
            ctx.provider(
                active_val,
                rsx! {
                    <div>
                        <h1>"Grid"</h1>
                        <table><tbody>{row_els}</tbody></table>
                    </div>
                },
            )
        }

        #[component]
        fn GuardedEarlyReturn(show: bool) -> Element {
            if !show {
                return rsx! { <span>"hidden"</span> };
            }
            rsx! { <div>"visible"</div> }
        }

        #[component]
        fn MoveClosureKeyedList(items: Vec<i32>, on_pick: Callback<i32>) -> Element {
            let cells: Vec<Element> = items
                .into_iter()
                .map(move |v| {
                    rsx! { <LeafCell key={v} cell_id={v} val={v} active={false} on_pick={on_pick} /> }
                })
                .collect();
            rsx! { <tr>{cells}</tr> }
        }

        let _keep: fn() -> Element = GridApp;
        let _keep_guarded: fn(bool) -> Element = GuardedEarlyReturn;
        let _keep_move: fn(Vec<i32>, Callback<i32>) -> Element = MoveClosureKeyedList;
    }

    #[test]
    fn phase2_bidirectional_interop_hooks_style_spread_if_for_and_copy_handles_typecheck() {
        // Non-Clone prop compiles cleanly on an exported component without requiring Clone.
        pub struct NonCloneToken {
            pub id: u32,
        }

        #[component(export)]
        pub fn NonCloneExport(token: NonCloneToken, on_ack: Callback<String>) -> Element {
            let label = format!("token-{}", token.id);
            rsx! {
                <button on_click={move |_| on_ack.emit(label.clone())}>
                    {token.id}
                </button>
            }
        }

        #[component(export)]
        pub fn ExportedCard(
            title: String,
            subtitle: Option<String>,
            on_select: Option<Callback<String>>,
            children: ReactNode,
        ) -> Element {
            let (count, set_count) = use_state(|| 0_u32);
            let doubled = use_memo(move || count.get() * 2, count);
            let clicks = use_ref(|| 0_u32);
            let (reduced, dispatch) = use_reducer(|s: &i32, a: &i32| *s + *a, || 10_i32);
            let (is_pending, start_transition) = use_transition();
            let deferred = use_deferred_value(count);
            let stable_cb = use_callback(
                move |delta: u32| set_count.update(move |n| n + delta),
                count,
            );
            use_layout_effect(
                move || {
                    clicks.with_mut(|n| *n += 1);
                },
                (
                    count,
                    doubled,
                    clicks,
                    reduced,
                    dispatch,
                    start_transition,
                    deferred,
                    stable_cb,
                    1_i32,
                    2_i32,
                    3_i32,
                    4_i32,
                ),
            );

            // Copy handles: capture count, doubled, clicks, on_select in multiple closures with ZERO `.clone()`.
            let style = Style::new()
                .display("flex")
                .gap("8px")
                .color("#0f172a")
                .set("--count", count.get());
            let extra = mires::js_obj0();
            let items = vec!["a", "b"];

            rsx! {
                <section style={style} {...extra}>
                    <h2>{title}</h2>
                    if let Some(sub) = subtitle {
                        <p>{sub}</p>
                    }
                    if is_pending {
                        <span>"Updating..."</span>
                    } else {
                        <span>{format!("{} / {} / {}", count.get(), doubled.get(), reduced.get())}</span>
                    }
                    <button on_click={move |_| {
                        start_transition.start(move || dispatch.dispatch(1));
                        stable_cb.emit(1);
                    }}>
                        "Inc"
                    </button>
                    <button on_click={move |_| {
                        let summary = format!("{}:{}", count.get(), clicks.get());
                        if let Some(cb) = on_select {
                            cb.emit(summary);
                        }
                    }}>
                        "Select"
                    </button>
                    <ul>
                        for item in items {
                            <li key={item}>{item}</li>
                        }
                    </ul>
                    {children}
                </section>
            }
        }

        crate::extern_components! {
            module = "@mui/material";

            #[js(name = "Button")]
            pub fn MuiButton(
                variant: Option<&str>,
                disabled: Option<bool>,
                #[js(rename = "aria-label")]
                aria_label: Option<&str>,
                style: Option<Style>,
                on_click: Option<Callback<MouseEvent>>,
                children: ReactNode,
            );

            #[js(default, module = "@mui/material/Chip")]
            pub fn MuiChip(label: String);
        }

        fn check_external_and_boundaries(
            container: JsValue,
            extra: JsObject,
            promise: mires::TypedPromise<String>,
        ) -> Element {
            let click_cb = Callback::new(|_ev: MouseEvent| {});
            let resolved = use_promise(&promise);
            let ctx = create_context(String::from("light"));
            let theme = use_context_value(&ctx);
            let store = use_sync_external_store(|_notify| None, || 1_u32, Some(|| 1_u32));
            let comp = MuiButton::as_component();
            let raw_el = create_element(comp, extra);
            let _direct_el = comp.render_empty();
            let portal = create_portal(rsx! { <div>{resolved}</div> }, container);
            let _ = (theme.get(), store.get());
            rsx! {
                <ErrorBoundary fallback={move |_err: JsValue| rsx! { <p>"Err"</p> }}>
                    <Suspense fallback={rsx! { <span>"Loading"</span> }}>
                        <MuiButton
                            variant="contained"
                            aria_label="Save"
                            style={Style::new().padding("4px")}
                            on_click={click_cb}
                            {...extra}
                        >
                            "Save"
                        </MuiButton>
                        <MuiChip label={String::from("tag")} />
                        <ExportedCard title={String::from("Hi")}>
                            {raw_el}
                            {portal}
                        </ExportedCard>
                    </Suspense>
                </ErrorBoundary>
            }
        }

        let _keep_non_clone: fn(NonCloneToken, Callback<String>) -> Element = NonCloneExport;
        let _keep_export_wrapper: fn(NonCloneExportProps) -> Element =
            __mires_export_NonCloneExport;
        let _keep_card_wrapper: fn(ExportedCardProps) -> Element = __mires_export_ExportedCard;
        let _keep_check: fn(JsValue, JsObject, mires::TypedPromise<String>) -> Element =
            check_external_and_boundaries;
    }

    #[test]
    fn ergonomics_prop_attrs_spread_js_context_num_coercion_and_ssr_typecheck() {
        #[component(export)]
        pub fn ErgonomicCard(
            /// Primary heading shown at the top of the card.
            #[prop(into)]
            title: String,
            /// Initial counter value.
            #[prop(default = 10_i32)]
            count: i32,
            /// Optional subheading.
            #[prop(into)]
            subtitle: Option<String>,
        ) -> Element {
            let (n, _set_n) = use_state(move || count);
            rsx! {
                <article>
                    <input read_only />
                    <span>"Title: " {title}</span>
                    <span>"Count: " {n.get()}</span>
                    {subtitle.map(|s| rsx! { <p>{s}</p> })}
                </article>
            }
        }

        crate::extern_components! {
            module = "lucide-react";

            pub fn CheckIcon(
                size: Option<NumOrStr>,
                stroke_width: Option<f64>,
                r#ref: Option<NodeRef<Element>>,
            );
        }

        fn check_ergonomic_surface(
            raw_ctx: JsValue,
            title_slice: &str,
            dom_ref: NodeRef<Element>,
        ) -> Element {
            let js_ctx: JsContext<String> = create_js_context(String::from("dark"));
            let foreign_ctx: JsContext<String> = JsContext::from_raw(raw_ctx);
            let theme: String = use_js_context(&js_ctx);
            let _checked: Result<String, mires::JsDecodeError> = try_use_js_context(&foreign_ctx);

            let base_props = ErgonomicCardProps {
                title: String::from("Base"),
                count: None,
                subtitle: None,
            };

            js_ctx.provider(
                theme,
                rsx! {
                    <>
                        <ErgonomicCard title={title_slice} subtitle={title_slice} />
                        <ErgonomicCard title={title_slice} subtitle={None} count={5} />
                        <ErgonomicCard {...base_props} count={42} title="Override" />
                        <CheckIcon size={16} stroke_width={2} r#ref={dom_ref} />
                        <CheckIcon size="1.5rem" stroke_width={1.5} />
                        <CheckIcon size={None} stroke_width={None} />
                    </>
                },
            )
        }

        let _keep: fn(JsValue, &str, NodeRef<Element>) -> Element = check_ergonomic_surface;
    }

    #[test]
    fn alpha_dx_generics_mixins_class_alias_match_interpolation_and_classes_typecheck() {
        #[derive(Clone)]
        struct Item {
            id: i32,
            label: String,
        }

        enum LoadState {
            Loading,
            Empty,
            Ready(Vec<Item>),
        }

        #[component]
        fn GenericList<T: Clone + 'static>(
            items: Vec<T>,
            render_item: Callback<T>,
            empty_label: Option<String>,
        ) -> Element {
            let count = items.len();
            let _ = render_item;
            rsx! {
                <div class={classes!("list", count == 0 => "list-empty")}>
                    <span>"Total items: {count}"</span>
                    if count == 0 {
                        <p>{empty_label.unwrap_or_default()}</p>
                    }
                </div>
            }
        }

        #[component]
        fn ConstBadge<const N: usize>(title: String) -> Element {
            rsx! { <span>"{title} ({N})"</span> }
        }

        crate::extern_components! {
            module = "@radix-ui/react-dialog";

            #[props(html = "button")]
            pub fn DialogTrigger(as_child: Option<bool>, children: Option<ReactNode>);

            #[props(svg)]
            pub fn LucideIcon(size: Option<NumOrStr>);

            pub fn DataTable<T: Clone>(
                rows: Vec<T>,
                class_name: Option<String>,
                on_row_click: Option<Callback<T>>,
            );
        }

        fn check_all(state: LoadState, active: bool, on_pick: Callback<Item>) -> Element {
            let cls = classes!("btn", active.then_some("btn-active"), active => "ring");
            let on_click_cb: Callback<MouseEvent> = Callback::noop();
            rsx! {
                <section>
                    <DialogTrigger
                        class={cls}
                        disabled={!active}
                        aria-label="Open dialog"
                        data-testid="open-btn"
                        aria_expanded={active}
                        on_click={on_click_cb}
                    >
                        <LucideIcon size={16} stroke="currentColor" class="icon" />
                        "Open {{dialog}}"
                    </DialogTrigger>
                    <ConstBadge::<3> title="Beta" />
                    match state {
                        LoadState::Loading => <span>"Loading..."</span>,
                        LoadState::Empty => {
                            <p>"Nothing to show"</p>
                        }
                        LoadState::Ready(items) => {
                            <GenericList items={items.clone()} render_item={on_pick} empty_label="None" />
                            <GenericList::<Item> items={items.clone()} render_item={on_pick} />
                            <DataTable::<Item>
                                rows={items}
                                class="w-full"
                                on_row_click={on_pick}
                                data-table="main"
                            />
                        }
                    }
                </section>
            }
        }

        let _keep: fn(LoadState, bool, Callback<Item>) -> Element = check_all;
        let _sample_items = vec![Item {
            id: 1,
            label: String::from("Alpha"),
        }];
        let _ = (_sample_items[0].id, &_sample_items[0].label);
        let _states = [
            LoadState::Loading,
            LoadState::Empty,
            LoadState::Ready(_sample_items),
        ];
    }

    #[test]
    fn option_callback_event_handlers_work_natively_and_in_rsx() {
        struct HandlerArgs {
            cb: Callback<MouseEvent>,
            opt_cb: Option<Callback<MouseEvent>>,
            opt_change: Option<Callback<ChangeEvent>>,
            opt_textarea_change: Option<Callback<TextAreaChangeEvent>>,
            opt_select_change: Option<Callback<SelectChangeEvent>>,
            opt_key: Option<Callback<KeyboardEvent>>,
            opt_jsfn: Option<JsFn<(MouseEvent,), ()>>,
        }

        fn check_into_event_handler(args: HandlerArgs) {
            let _: JsValue = args.opt_cb.into_event_handler();
            let _: JsValue = args.opt_cb.as_ref().into_event_handler();
            let _: JsValue = Some(args.cb).into_event_handler();
            let _: JsValue = None::<Callback<MouseEvent>>.into_event_handler();
            let _: JsValue = None::<&Callback<MouseEvent>>.into_event_handler();
            let _: JsValue = args.opt_textarea_change.into_event_handler();
            let _: JsValue = args.opt_select_change.into_event_handler();
            let _: JsValue = args.opt_jsfn.into_event_handler();
            let _: JsValue = None::<JsFn<(MouseEvent,), ()>>.into_event_handler();
        }

        fn check_rsx_optional_handlers(args: HandlerArgs) -> Element {
            let HandlerArgs {
                cb,
                opt_cb,
                opt_change,
                opt_textarea_change,
                opt_select_change,
                opt_key,
                opt_jsfn,
            } = args;
            rsx! {
                <div>
                    <button on_click={opt_cb}>"Opt"</button>
                    <button on_click={Some(cb)}>"Some"</button>
                    <button on_click={None::<Callback<MouseEvent>>}>"None"</button>
                    <button on_click={opt_cb.as_ref()}>"OptRef"</button>
                    <button on_click={opt_jsfn}>"OptJsFn"</button>
                    <input on_change={opt_change} on_key_down={opt_key} />
                    <textarea on_change={opt_textarea_change} />
                    <select on_change={opt_select_change} />
                </div>
            }
        }

        #[component(export)]
        pub fn TextAreaField(
            on_change: Callback<TextAreaChangeEvent>,
            #[props(html = "textarea")] rest: RestProps,
        ) -> Element {
            rsx! { <textarea on_change={on_change} {...rest} /> }
        }

        #[component(export)]
        pub fn SelectField(
            on_change: Callback<SelectChangeEvent>,
            #[props(html = "select")] rest: RestProps,
        ) -> Element {
            rsx! { <select on_change={on_change} {...rest} /> }
        }

        let _keep_trait: fn(HandlerArgs) = check_into_event_handler;
        let _keep: fn(HandlerArgs) -> Element = check_rsx_optional_handlers;
        let _keep_ta: fn(Callback<TextAreaChangeEvent>, RestProps) -> Element = TextAreaField;
        let _keep_sel: fn(Callback<SelectChangeEvent>, RestProps) -> Element = SelectField;
    }

    #[test]
    fn rest_props_components_mixins_spread_and_exports_typecheck() {
        // Native stub ergonomics for `RestProps`.
        let stub_val = HostHandle::__host_stub(0).as_value();
        let r = RestProps::new()
            .with("aria-label", "Save")
            .with("disabled", true);
        let r_copy = r;
        r_copy.set("id", stub_val);
        let _ = r_copy.get("id");
        assert!(!r_copy.has("id"));
        assert!(!r_copy.delete("id"));
        r_copy.assign(RestProps::default());
        let obj: JsObject = r_copy.into_object();
        let roundtrip = RestProps::from_object(obj);
        let _: JsValue = roundtrip.into();
        let _: JsValue = (&roundtrip).into();
        let _: JsObject = roundtrip.as_object();
        assert_eq!(format!("{roundtrip:?}"), "RestProps(\"..\")");
        let _extracted = crate::__private::extract_rest_props(stub_val, &["variant"]);

        crate::extern_components! {
            module = "@radix-ui/react-slot";

            #[props(html = "button")]
            pub fn ExternalSlotButton(as_child: Option<bool>);
        }

        #[component]
        fn StyledButton(label: String, #[props(html = "button")] rest: RestProps) -> Element {
            rsx! {
                <button class="btn" {...rest}>{label}</button>
            }
        }

        #[component(export)]
        pub fn ExportedButton(
            variant: Option<String>,
            class_name: Option<String>,
            on_click: Option<Callback<MouseEvent>>,
            #[props(html = "button")] rest: RestProps,
        ) -> Element {
            rsx! {
                <button
                    class={classes!("btn", variant, class_name)}
                    on_click={on_click}
                    {...rest}
                />
            }
        }

        #[component(export)]
        pub fn RestOnlyButton(#[props(html = "button")] rest: RestProps) -> Element {
            rsx! { <button class="native" {...rest} /> }
        }

        #[component(export)]
        pub fn UntypedRestBox(title: String, #[prop(rest)] rest: RestProps) -> Element {
            rsx! { <div {...rest}><h2>{title}</h2></div> }
        }

        #[component]
        fn SvgIcon(#[props(svg)] rest: RestProps) -> Element {
            rsx! { <svg {...rest} /> }
        }

        #[component]
        fn GenericPanel<T: Clone + 'static>(value: T, #[props(html)] rest: RestProps) -> Element {
            let _ = value;
            rsx! { <section {...rest} /> }
        }

        struct RestUsageArgs {
            on_click: Callback<MouseEvent>,
            opt_click: Option<Callback<MouseEvent>>,
            dom_ref: NodeRef<Element>,
            extra_obj: JsObject,
            extra_rest: RestProps,
        }

        fn check_usage(args: RestUsageArgs) -> Element {
            let RestUsageArgs {
                on_click,
                opt_click,
                dom_ref,
                extra_obj,
                extra_rest,
            } = args;
            let base = ExportedButtonProps {
                variant: Some(String::from("primary")),
                class_name: None,
                on_click: None,
            };
            rsx! {
                <div>
                    <StyledButton label="Bare" />
                    <StyledButton
                        label="Full"
                        disabled
                        aria_label="Save item"
                        aria-expanded={true}
                        data-testid="save-btn"
                        r#type="submit"
                        r#ref={dom_ref}
                        on_click={on_click}
                        {...extra_rest}
                    />
                    <StyledButton
                        label="RefSpread"
                        rest={extra_rest}
                        {...&extra_rest}
                        {...extra_obj}
                    />
                    <StyledButton label="NoneRest" rest={None} />
                    <ExportedButton
                        variant="ghost"
                        disabled
                        aria_label="Ghost"
                        on_click={opt_click}
                    >
                        "Ghost"
                    </ExportedButton>
                    <ExportedButton {...base} disabled />
                    <RestOnlyButton disabled aria_label="Native" on_click={on_click}>
                        "Native"
                    </RestOnlyButton>
                    <RestOnlyButton />
                    <UntypedRestBox title="Card" data-card="1" aria-label="Card" {...extra_rest} />
                    <SvgIcon view_box="0 0 24 24" stroke="currentColor" width={16} height={16} />
                    <GenericPanel::<u32> value={7_u32} id="panel" class="p-4" {...extra_rest} />
                    <ExternalSlotButton as_child {...extra_rest}>"Slot"</ExternalSlotButton>
                </div>
            }
        }

        let _keep_usage: fn(RestUsageArgs) -> Element = check_usage;
        let _keep_export_btn: fn(Option<ExportedButtonProps>) -> Element =
            __mires_export_ExportedButton;
        let _keep_rest_only: fn(Option<RestProps>) -> Element = __mires_export_RestOnlyButton;
        let _keep_untyped: fn(UntypedRestBoxProps) -> Element = __mires_export_UntypedRestBox;
    }

    #[test]
    fn rest_props_composition_helpers_and_hoisted_edge_cases_compile_and_run() {
        // Composition helpers execute cleanly on native host and never mutate the receiver.
        let base = RestProps::new()
            .with("className", "caller-cls")
            .with("aria-label", "Open");
        let with_cls = base.merge_class("btn primary");
        let with_empty_cls = with_cls.merge_class("");
        let with_style = with_empty_cls.merge_style(Style::new().display("flex").gap("8px"));

        let cb: Callback<MouseEvent> = Callback::new(|ev: MouseEvent| ev.prevent_default());
        let opt_cb: Option<Callback<MouseEvent>> = Some(cb);
        let none_cb: Option<Callback<MouseEvent>> = None;
        let with_closure = with_style.compose_event("onClick", move |ev: MouseEvent| {
            ev.stop_propagation();
        });
        let with_synth = with_closure.compose_event("onKeyDown", move |ev: KeyboardEvent| {
            let _ = ev.key();
        });
        let cb_ref: &Callback<MouseEvent> = &cb;
        let with_cb = with_synth.compose_event("onClick", cb);
        let with_cb_ref = with_cb.compose_event("onClick", cb_ref);
        let with_opt_cb = with_cb_ref.compose_event("onClick", opt_cb);
        let with_none_cb = with_opt_cb.compose_event("onClick", none_cb);
        let _ = (base, with_none_cb);

        // Chaining all three helpers in a RestProps component wrapped by Radix Slot `as_child`,
        // plus generic rest-only with non-Clone T and exported component with non-Clone prop + rest.
        pub struct NonClonePayload {
            _id: u32,
        }

        #[component]
        fn ComposedButton(label: String, #[props(html = "button")] rest: RestProps) -> Element {
            let rest = rest
                .merge_class("btn")
                .merge_style(Style::new().cursor("pointer"))
                .compose_event("onClick", move |ev: MouseEvent| {
                    let _ = ev.button();
                });
            rsx! { <button {...rest}>{label}</button> }
        }

        #[component]
        fn GenericRestOnly<T: 'static>(#[props(html)] rest: RestProps) -> Element {
            let _ = core::marker::PhantomData::<T>;
            rsx! { <div {...rest} /> }
        }

        #[component(export)]
        pub fn NonCloneExportedRest(
            payload: NonClonePayload,
            #[props(html)] rest: RestProps,
        ) -> Element {
            let _ = payload._id;
            rsx! { <div {...rest} /> }
        }

        crate::extern_components! {
            module = "@radix-ui/react-slot";

            #[props(html = "button")]
            pub fn TriggerSlot(as_child: Option<bool>);
        }

        fn check_radix_and_edge_cases(
            dom_ref: NodeRef<Element>,
            on_click: Callback<MouseEvent>,
            js_fn: JsFn<(MouseEvent,), ()>,
            rest: RestProps,
        ) -> Element {
            let _ = rest.compose_event("onClick", js_fn);
            let built_tuple = ComposedButton::__mires_props_builder()
                .label(String::from("SpreadTuple"))
                .disabled(true)
                .build();
            rsx! {
                <div>
                    <TriggerSlot as_child>
                        <ComposedButton
                            label="Open"
                            class="custom"
                            r#ref={dom_ref}
                            on_click={on_click}
                        />
                    </TriggerSlot>
                    <ComposedButton {...built_tuple} />
                    <GenericRestOnly::<NonClonePayload> id="gen-rest" />
                </div>
            }
        }

        type RadixCheckFn = fn(
            NodeRef<Element>,
            Callback<MouseEvent>,
            JsFn<(MouseEvent,), ()>,
            RestProps,
        ) -> Element;
        let _keep_radix: RadixCheckFn = check_radix_and_edge_cases;
        let _keep_non_clone: fn(NonCloneExportedRestProps) -> Element =
            __mires_export_NonCloneExportedRest;
    }

    #[cfg(feature = "ssr")]
    #[test]
    fn ssr_context_refs_and_provider_probe_dispatch_work_at_runtime() {
        use crate::__private::{ssr_with_context, ssr_with_context_probe, SsrHtml};

        // Explicitly non-Clone, non-Copy payload to prove no cloning is required.
        struct NonCloneVal {
            _id: i32,
        }

        let stub = HostHandle::__host_stub(0).as_value();
        let ctx: Context<NonCloneVal> = Context::from_value_unchecked(stub);
        let ctx_ref: &Context<NonCloneVal> = &ctx;
        let mut ctx_mut = ctx;
        let ctx_mut_ref: &mut Context<NonCloneVal> = &mut ctx_mut;

        let js_ctx: JsContext<NonCloneVal> = JsContext::from_raw(stub);
        let js_ctx_ref: &JsContext<NonCloneVal> = &js_ctx;
        let mut js_ctx_mut = js_ctx;
        let js_ctx_mut_ref: &mut JsContext<NonCloneVal> = &mut js_ctx_mut;

        let stub_el = Element::from_value_unchecked(stub);
        let stub_html = <SsrHtml as crate::__private::SsrCarrier>::from_ssr_js(stub);

        // `SsrContext<T>` works for Context, &Context, &mut Context, JsContext, &JsContext, &mut JsContext.
        let ran = Cell::new(0_i32);
        let _ = ssr_with_context(&ctx, NonCloneVal { _id: 1 }, || {
            ran.set(ran.get() + 1);
            stub_el
        });
        let _ = ssr_with_context(&ctx_ref, NonCloneVal { _id: 2 }, || {
            ran.set(ran.get() + 1);
            stub_html
        });
        let _ = ssr_with_context(&ctx_mut_ref, NonCloneVal { _id: 3 }, || {
            ran.set(ran.get() + 1);
            stub_el
        });
        let _ = ssr_with_context(&js_ctx, NonCloneVal { _id: 4 }, || {
            ran.set(ran.get() + 1);
            stub_el
        });
        let _ = ssr_with_context(&js_ctx_ref, NonCloneVal { _id: 5 }, || {
            ran.set(ran.get() + 1);
            stub_html
        });
        let _ = ssr_with_context(&js_ctx_mut_ref, NonCloneVal { _id: 6 }, || {
            ran.set(ran.get() + 1);
            stub_el
        });
        assert_eq!(ran.get(), 6);

        // Probe selects SsrContextCaptured for Context/JsContext and refs, running `body` and
        // skipping `fallback`.
        let body_calls = Cell::new(0_i32);
        let fallback_calls = Cell::new(0_i32);
        let _ = ssr_with_context_probe(&ctx_ref)
            .capture()
            .eval(NonCloneVal { _id: 10 }, || {
                body_calls.set(body_calls.get() + 1);
                stub_el
            })
            .finish(|v, b| {
                fallback_calls.set(fallback_calls.get() + 1);
                ctx_ref.provider(v, b)
            });
        let _ = ssr_with_context_probe(&ctx_mut_ref)
            .capture()
            .eval_html(NonCloneVal { _id: 11 }, || {
                body_calls.set(body_calls.get() + 1);
                stub_html
            })
            .finish_html(|_v, b| {
                fallback_calls.set(fallback_calls.get() + 1);
                b
            });
        let _ = ssr_with_context_probe(&js_ctx_ref)
            .capture()
            .eval(NonCloneVal { _id: 12 }, || {
                body_calls.set(body_calls.get() + 1);
                stub_el
            })
            .finish(|v, b| {
                fallback_calls.set(fallback_calls.get() + 1);
                js_ctx_ref.provider(v, b)
            });
        let _ = ssr_with_context_probe(&js_ctx_mut_ref)
            .capture()
            .eval_html(NonCloneVal { _id: 13 }, || {
                body_calls.set(body_calls.get() + 1);
                stub_html
            })
            .finish_html(|_v, b| {
                fallback_calls.set(fallback_calls.get() + 1);
                b
            });
        assert_eq!(body_calls.get(), 4);
        assert_eq!(fallback_calls.get(), 0);

        // Probe selects SsrNonContext for user types (&self, &mut self, self, Layout) and calls
        // the real `.provider(...)` method with single receiver evaluation and two-phase borrows.
        struct Svc {
            base: i32,
        }
        impl Svc {
            fn provider(&self, a: i32, b: i32) -> i32 {
                self.base + a + b
            }
        }
        struct Mut {
            acc: i32,
        }
        impl Mut {
            fn peek(&self) -> i32 {
                self.acc
            }
            fn provider(&mut self, a: i32, b: i32) -> i32 {
                self.acc += a + b;
                self.acc
            }
        }
        struct Owned {
            base: i32,
        }
        impl Owned {
            fn provider(self, a: i32, b: i32) -> i32 {
                self.base + a + b
            }
        }
        struct Layout;
        impl Layout {
            fn provider(&self, label: &str, body: Element) -> Element {
                assert_eq!(label, "hi");
                body
            }
        }

        let svc = Svc { base: 10 };
        let r1 = {
            let c = ssr_with_context_probe(&svc).capture();
            let res = c.eval(1, || 2);
            res.finish(|v, b| svc.provider(v, b))
        };
        let r2 = {
            let c = ssr_with_context_probe(&svc).capture();
            let res = c.eval(3, || 4);
            res.finish(|v, b| svc.provider(v, b))
        };
        assert_eq!((r1, r2), (13, 17));

        let mut m = Mut { acc: 5 };
        let m1 = {
            let c = ssr_with_context_probe(&m).capture();
            let res = c.eval(m.peek(), || m.peek() + 1);
            res.finish(|v, b| m.provider(v, b))
        };
        let m2 = {
            let c = ssr_with_context_probe(&m).capture();
            let res = c.eval(2, || 3);
            res.finish(|v, b| m.provider(v, b))
        };
        assert_eq!((m1, m2), (16, 21));

        let owned = Owned { base: 100 };
        let o1 = {
            let c = ssr_with_context_probe(&owned).capture();
            let res = c.eval(4, || 6);
            res.finish(|v, b| owned.provider(v, b))
        };
        assert_eq!(o1, 110);

        let layout = Layout;
        let layout_called = Cell::new(false);
        let _ = {
            let c = ssr_with_context_probe(&layout).capture();
            let res = c.eval_html("hi", || stub_html);
            res.finish_html(|v, b| {
                layout_called.set(true);
                let _ = layout.provider(v, crate::__private::ssr_html_element(b));
                b
            })
        };
        assert!(layout_called.get());
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "covers Context/JsContext refs and all user .provider(a, b) receiver modes inside #[component]"
    )]
    fn provider_method_in_components_supports_context_refs_and_user_types() {
        // Explicitly non-Clone, non-Copy context payload.
        struct NonCloneTheme(String);

        std::thread_local! {
            static THEME: Context<NonCloneTheme> = create_context(NonCloneTheme(String::from("light")));
            static JS_THEME: JsContext<String> = create_js_context(String::from("light"));
        }

        #[component]
        fn ThemeChild() -> Element {
            let theme_len = THEME.with(|c| use_context(c).with(|t| t.0.len()));
            let js_theme = JS_THEME.with(use_js_context);
            rsx! { <span>"{theme_len}:{js_theme}"</span> }
        }

        #[component]
        fn ThemeThreadLocalProvider(label: String) -> Element {
            let val = NonCloneTheme(label);
            THEME.with(|c| c.provider(val, rsx! { <ThemeChild /> }))
        }

        #[component]
        fn JsThemeThreadLocalProvider(label: String) -> Element {
            JS_THEME.with(|c| c.provider(label, rsx! { <ThemeChild /> }))
        }

        fn render_child_el() -> Element {
            rsx! { <ThemeChild /> }
        }

        fn ref_of<T>(x: &T) -> &T {
            x
        }

        fn mut_ref_of<T>(x: &mut T) -> &mut T {
            x
        }

        #[component]
        fn ContextVariantsProvider(
            ctx: Context<NonCloneTheme>,
            js_ctx: JsContext<String>,
            label: String,
            extra: ReactNode,
        ) -> Element {
            let ctx_ref: &Context<NonCloneTheme> = &ctx;
            let _el_ref = ctx_ref.provider(NonCloneTheme(label.clone()), rsx! { <ThemeChild /> });
            let mut ctx_mut = ctx;
            let ctx_mut_ref: &mut Context<NonCloneTheme> = &mut ctx_mut;
            let _el_mut =
                ctx_mut_ref.provider(NonCloneTheme(label.clone()), rsx! { <ThemeChild /> });
            let _el_rval_ref =
                ref_of(&ctx).provider(NonCloneTheme(label.clone()), rsx! { <ThemeChild /> });
            let _el_rval_mut = mut_ref_of(&mut ctx_mut)
                .provider(NonCloneTheme(label.clone()), rsx! { <ThemeChild /> });
            let js_ctx_ref: &JsContext<String> = &js_ctx;
            let _el_call = js_ctx_ref.provider(label.clone(), render_child_el());
            let _el_node = ctx.provider(NonCloneTheme(label.clone()), extra);
            ctx.provider(NonCloneTheme(label), rsx! { <ThemeChild /> })
        }

        #[component]
        fn NestedContextProviders(ctx_a: Context<i32>, ctx_b: JsContext<String>) -> Element {
            ctx_a.provider(
                1,
                ctx_b.provider(String::from("dark"), rsx! { <ThemeChild /> }),
            )
        }

        // User types with 2-arg `.provider(...)` covering &self, &mut self, self, borrows,
        // deref coercion, indexing, turbofish, control flow, trait methods, and Element Layout.
        struct Svc {
            base: i32,
        }
        impl Svc {
            fn provider(&self, a: i32, b: i32) -> i32 {
                self.base + a + b
            }
        }

        struct BorrowSvc {
            tag: String,
        }
        impl BorrowSvc {
            fn provider(&self, _a: i32, _b: i32) -> &str {
                self.tag.as_str()
            }
        }

        struct Mut {
            acc: i32,
        }
        impl Mut {
            fn peek(&self) -> i32 {
                self.acc
            }
            fn provider(&mut self, a: i32, b: i32) -> i32 {
                self.acc += a + b;
                self.acc
            }
        }

        struct Owned {
            base: i32,
        }
        impl Owned {
            fn provider(self, a: i32, b: i32) -> i32 {
                self.base + a + b
            }
        }

        struct Holder {
            svc: Svc,
            mut_svc: Mut,
        }

        struct Layout;
        impl Layout {
            fn provider(&self, title: &str, body: Element) -> Element {
                let _ = title;
                body
            }
        }

        struct CustomIntermediate(Element);
        struct InnerCustom;
        impl InnerCustom {
            fn provider(&self, _x: i32, body: Element) -> CustomIntermediate {
                CustomIntermediate(body)
            }
        }
        struct OuterCustom;
        impl OuterCustom {
            fn provider(&self, _x: i32, body: CustomIntermediate) -> Element {
                body.0
            }
        }

        struct GenericMethodSvc;
        impl GenericMethodSvc {
            fn provider<T>(&self, a: T, b: T) -> (T, T) {
                (a, b)
            }
        }

        trait TraitProvider {
            fn provider(&self, a: i32, b: i32) -> i32;
        }
        impl TraitProvider for i32 {
            fn provider(&self, a: i32, b: i32) -> i32 {
                *self + a + b
            }
        }

        #[component]
        fn UserProvidersInStatements(title: String, items: Vec<i32>) -> Element {
            let svc = Svc { base: 10 };
            let a = svc.provider(1, 2);
            let b = svc.provider(3, 4);

            let borrow_svc = BorrowSvc {
                tag: String::from("ok"),
            };
            let borrowed_tag: &str = borrow_svc.provider(1, 2);

            let mut m = Mut { acc: 0 };
            let c = m.provider(5, 6);
            let d = m.provider(m.peek(), m.peek() + 1);

            let owned = Owned { base: 100 };
            let e = owned.provider(2, 3);

            let mut holder = Holder {
                svc: Svc { base: 20 },
                mut_svc: Mut { acc: 1 },
            };
            let holder_ref = &holder;
            let f = holder_ref.svc.provider(1, 2);
            let holder_mut = &mut holder;
            let g = holder_mut.mut_svc.provider(3, 4);

            let make_svc = || Svc { base: 30 };
            let make_mut = || Mut { acc: 2 };
            let make_owned = || Owned { base: 40 };
            let h =
                make_svc().provider(1, 2) + make_mut().provider(3, 4) + make_owned().provider(5, 6);

            let svcs = [Svc { base: 1 }, Svc { base: 2 }];
            let idx = 1_usize;
            let i = svcs[0].provider(1, 2) + svcs[idx].provider(3, 4);

            let (t0, t1) = GenericMethodSvc.provider::<i32>(7, 8);
            let trait_sum = 10_i32.provider(1, 2);

            let mut loop_sum = 0;
            for x in items {
                loop_sum += svc.provider(x, if x < 0 { continue } else { x });
            }

            let layout = Layout;
            let inner_el = layout.provider("hi", rsx! { <p>"ok"</p> });
            let coerced_el = layout.provider(&title, rsx! { <p>"coerced"</p> });
            let total = a + b + c + d + e + f + g + h + i + t0 + t1 + trait_sum + loop_sum;
            rsx! {
                <section data-tag={borrowed_tag}>
                    <span>{total}</span>
                    {inner_el}
                    {coerced_el}
                </section>
            }
        }

        #[component]
        fn UserLayoutTailProvider(title: String) -> Element {
            let layout = Layout;
            layout.provider(&title, rsx! { <p>"ok"</p> })
        }

        #[component]
        fn UserLayoutBlockTailProvider() -> Element {
            let layout = Layout;
            layout.provider("hi", {
                let msg = "ok";
                rsx! { <p>{msg}</p> }
            })
        }

        #[component]
        fn NestedCustomTailProvider() -> Element {
            OuterCustom.provider(1, InnerCustom.provider(2, rsx! { <p>"ok"</p> }))
        }

        #[component]
        fn GenericUserProvider<P: TraitProvider + Clone + 'static>(p: P) -> Element {
            let total = p.provider(1, 2);
            rsx! { <span>{total}</span> }
        }

        #[component]
        fn GenericCtxProvider<T: Clone + 'static>(ctx: Context<T>, val: T) -> Element {
            ctx.provider(val, rsx! { <span /> })
        }

        type Counter = Rc<Cell<i32>>;

        // Runnable component exercising all 4 user `.provider(...)` patterns at runtime.
        #[component]
        fn UserProviderRunnable(el: Element, out: Counter, calls: Counter) -> Element {
            let svc = Svc { base: 10 };
            let a = svc.provider(1, 2);
            let b = svc.provider(3, 4);

            let mut m = Mut { acc: 0 };
            let c = m.provider(5, 6);
            let d = m.provider(m.peek(), 1);

            let o = Owned { base: 100 };
            let e = o.provider(2, 3);

            let make_svc = || {
                calls.set(calls.get() + 1);
                Svc { base: 20 }
            };
            let f = make_svc().provider(4, 5);
            out.set(a + b + c + d + e + f);

            let layout = Layout;
            layout.provider("hi", el)
        }

        let stub_el = Element::from_value_unchecked(HostHandle::__host_stub(0).as_value());
        let out = Rc::new(Cell::new(0_i32));
        let calls = Rc::new(Cell::new(0_i32));
        let _ = UserProviderRunnable(stub_el, Rc::clone(&out), Rc::clone(&calls));
        assert_eq!(out.get(), 13 + 17 + 11 + 23 + 105 + 29);
        assert_eq!(calls.get(), 1);

        let _keep_tl: fn(String) -> Element = ThemeThreadLocalProvider;
        let _keep_js_tl: fn(String) -> Element = JsThemeThreadLocalProvider;
        let _keep_ctx_vars: fn(
            Context<NonCloneTheme>,
            JsContext<String>,
            String,
            ReactNode,
        ) -> Element = ContextVariantsProvider;
        let _keep_nested_ctx: fn(Context<i32>, JsContext<String>) -> Element =
            NestedContextProviders;
        let _keep_stmts: fn(String, Vec<i32>) -> Element = UserProvidersInStatements;
        let _keep_tail: fn(String) -> Element = UserLayoutTailProvider;
        let _keep_block_tail: fn() -> Element = UserLayoutBlockTailProvider;
        let _keep_nested_custom: fn() -> Element = NestedCustomTailProvider;
        let _keep_gen_user: fn(i32) -> Element = GenericUserProvider::<i32>;
        let _keep_gen_ctx: fn(Context<i32>, i32) -> Element = GenericCtxProvider::<i32>;

        #[cfg(feature = "ssr")]
        {
            use crate::__private::SsrHtml;
            let _ssr_tl: fn(String) -> SsrHtml = __mires_ssr_ThemeThreadLocalProvider;
            let _ssr_js_tl: fn(String) -> SsrHtml = __mires_ssr_JsThemeThreadLocalProvider;
            let _ssr_ctx_vars: fn(
                Context<NonCloneTheme>,
                JsContext<String>,
                String,
                ReactNode,
            ) -> SsrHtml = __mires_ssr_ContextVariantsProvider;
            let _ssr_nested_ctx: fn(Context<i32>, JsContext<String>) -> SsrHtml =
                __mires_ssr_NestedContextProviders;
            let _ssr_stmts: fn(String, Vec<i32>) -> SsrHtml = __mires_ssr_UserProvidersInStatements;
            let _ssr_tail: fn(String) -> SsrHtml = __mires_ssr_UserLayoutTailProvider;
            let _ssr_block_tail: fn() -> SsrHtml = __mires_ssr_UserLayoutBlockTailProvider;
            let _ssr_nested_custom: fn() -> SsrHtml = __mires_ssr_NestedCustomTailProvider;
            let _ssr_gen_user: fn(i32) -> SsrHtml = __mires_ssr_GenericUserProvider::<i32>;
            let _ssr_gen_ctx: fn(Context<i32>, i32) -> SsrHtml =
                __mires_ssr_GenericCtxProvider::<i32>;
            let _ssr_runnable: fn(Element, Counter, Counter) -> SsrHtml =
                __mires_ssr_UserProviderRunnable;
        }
    }

    #[test]
    fn extern_js_value_props_string_children_and_validated_rsx_typecheck() {
        #[derive(Clone, Copy)]
        enum ButtonColor {
            Primary,
        }

        impl From<ButtonColor> for JsValue {
            fn from(value: ButtonColor) -> Self {
                match value {
                    ButtonColor::Primary => Self::erase("primary"),
                }
            }
        }

        impl IntoPropValue for ButtonColor {
            fn into_prop_value(self) -> JsValue {
                self.into()
            }
        }

        struct CustomExternProp;

        impl IntoExternJsProp for CustomExternProp {
            fn into_extern_js_prop(self) -> JsValue {
                JsValue::erase("custom")
            }
        }

        #[derive(Clone)]
        struct CustomNode(ReactNode);

        impl From<ReactNode> for CustomNode {
            fn from(node: ReactNode) -> Self {
                Self(node)
            }
        }

        #[derive(Clone)]
        struct IntOnlyChild(i32);

        impl From<i32> for IntOnlyChild {
            fn from(n: i32) -> Self {
                Self(n)
            }
        }

        crate::extern_components! {
            module = "@mui/material";

            pub fn MuiButton(
                variant: Option<JsValue>,
                color: Option<mires::JsValue>,
                sx: Option<mires::prelude::JsValue>,
                payload: JsValue,
                disabled: Option<bool>,
                children: Option<ReactNode>,
            );

            #[js(default, module = "react-markdown")]
            pub fn Markdown(children: Option<String>);

            #[js(module = "react-markdown")]
            pub fn StrictMarkdown(children: String);
        }

        #[component]
        fn TextChildRustComp(children: Option<String>) -> Element {
            rsx! { <p>{children.unwrap_or_default()}</p> }
        }

        #[component]
        fn ReqTextChildRustComp(children: String) -> Element {
            rsx! { <p>{children}</p> }
        }

        #[component]
        fn NodeChildRustComp(children: ReactNode) -> Element {
            rsx! { <div>{children}</div> }
        }

        #[component]
        fn OptNodeChildRustComp(children: Option<ReactNode>) -> Element {
            rsx! { <div>{children}</div> }
        }

        #[component]
        fn CustomIntoChildComp(#[prop(into)] children: CustomNode) -> Element {
            rsx! { <section>{children.0}</section> }
        }

        #[component]
        fn OptCustomIntoChildComp(#[prop(into)] children: Option<CustomNode>) -> Element {
            rsx! { <section>{children.map(|c| c.0)}</section> }
        }

        #[component]
        fn DefCustomIntoChildComp(
            #[prop(into, default = CustomNode(ReactNode::empty()))] children: CustomNode,
        ) -> Element {
            rsx! { <section>{children.0}</section> }
        }

        #[component]
        fn IntOnlyIntoChildComp(#[prop(into)] children: IntOnlyChild) -> Element {
            rsx! { <span>{children.0}</span> }
        }

        struct DocsViewArgs {
            raw: JsValue,
            obj: JsObject,
            arr: JsArray<JsValue>,
            js_str: JsString,
            el: Element,
            node: ReactNode,
            cb: Callback<MouseEvent>,
            synth_cb: Callback<SyntheticEvent>,
            js_fn: JsFn<(MouseEvent,), ()>,
            owned: String,
        }

        // Exercise both VDOM and `--features ssr` companion generation with string children,
        // ergonomic `JsValue` props (including bare `None`), custom `From<ReactNode>` children,
        // SVG snake_case/kebab-case attrs, MathML, and escape hatches.
        #[component]
        fn DocsView(args: DocsViewArgs) -> Element {
            let DocsViewArgs {
                raw,
                obj,
                arr,
                js_str,
                el,
                node,
                cb,
                synth_cb,
                js_fn,
                owned,
            } = args;
            let opt_cb: Option<Callback<MouseEvent>> = Some(cb);
            let none_cb: Option<Callback<MouseEvent>> = None;
            let opt_bool: Option<bool> = Some(false);
            let cls = classes!("a", "b");
            let sty = Style::new().color("red");
            rsx! {
                <article
                    data-testid="docs"
                    aria-label="Docs"
                    attr:hx-get="/api/docs"
                    on:custom_evt={synth_cb}
                >
                    <Markdown>"**From Rust**"</Markdown>
                    <StrictMarkdown>"# Heading"</StrictMarkdown>
                    <TextChildRustComp>"Optional Rust String <child>"</TextChildRustComp>
                    <ReqTextChildRustComp>"Required Rust String & child"</ReqTextChildRustComp>
                    <NodeChildRustComp>"ReactNode <text> & child"</NodeChildRustComp>
                    <OptNodeChildRustComp>"Optional ReactNode \"text\" child"</OptNodeChildRustComp>
                    <CustomIntoChildComp>"Custom From<ReactNode> & text"</CustomIntoChildComp>
                    <OptCustomIntoChildComp>"Opt custom From<ReactNode>"</OptCustomIntoChildComp>
                    <DefCustomIntoChildComp>"Defaulted custom From<ReactNode>"</DefCustomIntoChildComp>
                    <IntOnlyIntoChildComp children={42} />
                    <Suspense fallback={rsx! { <span>"..."</span> }}>"Loaded <text>"</Suspense>
                    <ErrorBoundary fallback={rsx! { <span>"Err"</span> }}>"Safe & text"</ErrorBoundary>

                    <MuiButton variant="contained" color={ButtonColor::Primary} sx={obj} payload={false} disabled>
                        "Click"
                    </MuiButton>
                    <MuiButton variant={false} color={0} sx={1.5} payload={"str"} disabled={Some(true)} />
                    <MuiButton variant={None} color={None} sx={None} payload={raw} />
                    <MuiButton variant={Some(JsValue::from(true))} color={Some(false.into())} sx={Some("x".into())} payload={CustomExternProp} />
                    <MuiButton variant={owned.clone()} color={&owned} sx={js_str} payload={arr} />
                    <MuiButton variant={el} color={node} sx={sty} payload={cls} />
                    <MuiButton variant={cb} color={&cb} sx={&sty} payload={js_fn} />
                    <MuiButton variant={opt_bool.map(JsValue::from)} color={opt_cb.map(JsValue::from)} sx={none_cb.map(JsValue::from)} payload={ButtonColor::Primary} />
                    <MuiButton variant={JsValue::undefined()} color={JsValue::null()} payload="lit" />

                    <svg view_box="0 0 24 24" preserve_aspect_ratio="xMidYMid meet">
                        <path d="M0 0 L10 10" stroke_width="2" stroke_linecap="round" stroke-linejoin="round" />
                        <rect transform_box="fill-box" mix_blend_mode="multiply" isolation="isolate" />
                    </svg>
                    <math display="block">
                        <maction actiontype="toggle">
                            <menclose notation="box">
                                <mfrac linethickness="2">
                                    <mi mathvariant="bold">"x"</mi>
                                    <mn>"2"</mn>
                                </mfrac>
                            </menclose>
                        </maction>
                    </math>
                    <my-widget custom_prop="1" on_custom={synth_cb} />
                </article>
            }
        }

        let _keep: fn(DocsViewArgs) -> Element = DocsView;
    }

    #[test]
    #[expect(
        clippy::boxed_local,
        reason = "exercises #[prop(into)] children: Box<str>"
    )]
    fn prop_into_children_two_tier_probe_supports_str_types_custom_nodes_and_generics() {
        use alloc::borrow::Cow;
        use alloc::sync::Arc;

        #[derive(Clone)]
        struct CustomNode(ReactNode);

        impl From<ReactNode> for CustomNode {
            fn from(node: ReactNode) -> Self {
                Self(node)
            }
        }

        #[derive(Clone)]
        struct BothNode {
            _node: Option<ReactNode>,
        }

        impl From<ReactNode> for BothNode {
            fn from(node: ReactNode) -> Self {
                Self { _node: Some(node) }
            }
        }

        impl From<&'static str> for BothNode {
            fn from(_raw: &'static str) -> Self {
                Self { _node: None }
            }
        }

        #[derive(Clone)]
        struct IntOnlyChild {
            _n: i32,
        }

        impl From<i32> for IntOnlyChild {
            fn from(n: i32) -> Self {
                Self { _n: n }
            }
        }

        #[component]
        fn BadgeCow(#[prop(into)] children: Cow<'static, str>) -> Element {
            rsx! { <span>{children.as_ref()}</span> }
        }

        #[component]
        fn BadgeJsStr(#[prop(into)] children: JsString) -> Element {
            rsx! { <span>{children}</span> }
        }

        #[component]
        fn BadgeBoxStr(#[prop(into)] children: Box<str>) -> Element {
            rsx! { <span>{&*children}</span> }
        }

        #[component]
        fn BadgeArcStr(#[prop(into)] children: Arc<str>) -> Element {
            rsx! { <span>{&*children}</span> }
        }

        #[component]
        fn BadgeOptCow(#[prop(into)] children: Option<Cow<'static, str>>) -> Element {
            let text = children.as_deref().unwrap_or("");
            rsx! { <span>{text}</span> }
        }

        #[component]
        fn BadgeDefCow(
            #[prop(into, default = Cow::Borrowed("default"))] children: Cow<'static, str>,
        ) -> Element {
            rsx! { <span>{children.as_ref()}</span> }
        }

        #[component]
        fn CustomNodeWrap(#[prop(into)] children: CustomNode) -> Element {
            rsx! { <div>{children.0}</div> }
        }

        #[component]
        fn BothNodeWrap(#[prop(into)] children: BothNode) -> Element {
            rsx! { <div>{children._node}</div> }
        }

        #[component]
        fn GenReactWrap<T: From<ReactNode> + 'static>(#[prop(into)] children: T) -> Element {
            let _ = children;
            rsx! { <span /> }
        }

        #[component]
        fn GenStrWrap<T: From<&'static str> + 'static>(#[prop(into)] children: T) -> Element {
            let _ = children;
            rsx! { <span /> }
        }

        #[component]
        fn GenAnyWrap<T: 'static>(#[prop(into)] children: T) -> Element {
            let _ = children;
            rsx! { <span /> }
        }

        #[component]
        fn CallerGenericReact<U: From<ReactNode> + Clone + 'static>() -> Element {
            rsx! { <GenReactWrap::<U>>"Generic & <react>"</GenReactWrap> }
        }

        #[component]
        fn CallerGenericStr<U: From<&'static str> + Clone + 'static>() -> Element {
            rsx! { <GenStrWrap::<U>>"Generic & <str>"</GenStrWrap> }
        }

        #[component]
        fn AllLiteralChildrenView() -> Element {
            rsx! {
                <div>
                    <BadgeCow>"New & <hot>"</BadgeCow>
                    <BadgeCow children="Attr & <cow>" />
                    <BadgeJsStr>"Hot"</BadgeJsStr>
                    <BadgeBoxStr>"Boxed"</BadgeBoxStr>
                    <BadgeArcStr>"Arced"</BadgeArcStr>
                    <BadgeOptCow>"Opt"</BadgeOptCow>
                    <BadgeOptCow />
                    <BadgeDefCow>"Def"</BadgeDefCow>
                    <BadgeDefCow />
                    <CustomNodeWrap>"Custom & <safe>"</CustomNodeWrap>
                    <CustomNodeWrap children="Attr & <safe>" />
                    <BothNodeWrap>"Both & <safe>"</BothNodeWrap>
                    <GenReactWrap::<CustomNode>>"Gen & <node>"</GenReactWrap>
                    <GenReactWrap::<ReactNode>>"Gen & <rn>"</GenReactWrap>
                    <GenStrWrap::<Cow<'static, str>>>"Gen & <cow>"</GenStrWrap>
                    <GenStrWrap::<JsString>>"GenJs"</GenStrWrap>
                    <GenStrWrap::<Box<str>>>"GenBox"</GenStrWrap>
                    <GenStrWrap::<Arc<str>>>"GenArc"</GenStrWrap>
                    <GenStrWrap::<ReactNode>>"Gen & <rn-via-str>"</GenStrWrap>
                    <GenAnyWrap::<CustomNode>>"Any & <node>"</GenAnyWrap>
                    <GenAnyWrap::<Cow<'static, str>>>"Any & <cow>"</GenAnyWrap>
                    <GenAnyWrap::<IntOnlyChild> children={42} />
                </div>
            }
        }

        // Probe types are zero-sized and resolve deterministically to Tier 1 (`From<ReactNode>`)
        // vs Tier 2 (`From<&'static str>`).
        assert_eq!(size_of::<crate::__private::LitChildProbe<CustomNode>>(), 0);
        assert_eq!(
            size_of::<crate::__private::LitChildStrFallback<Cow<'static, str>>>(),
            0
        );

        assert!(!BadgeCow::__mires_props_builder()
            .__mires_lit_children_probe()
            .uses_react_node_tier());
        assert!(!BadgeJsStr::__mires_props_builder()
            .__mires_lit_children_probe()
            .uses_react_node_tier());
        assert!(!BadgeBoxStr::__mires_props_builder()
            .__mires_lit_children_probe()
            .uses_react_node_tier());
        assert!(!BadgeArcStr::__mires_props_builder()
            .__mires_lit_children_probe()
            .uses_react_node_tier());
        assert!(!BadgeOptCow::__mires_props_builder()
            .__mires_lit_children_probe()
            .uses_react_node_tier());
        assert!(!BadgeDefCow::__mires_props_builder()
            .__mires_lit_children_probe()
            .uses_react_node_tier());
        assert!(CustomNodeWrap::__mires_props_builder()
            .__mires_lit_children_probe()
            .uses_react_node_tier());
        assert!(BothNodeWrap::__mires_props_builder()
            .__mires_lit_children_probe()
            .uses_react_node_tier());
        assert!(GenReactWrap::__mires_props_builder::<CustomNode>()
            .__mires_lit_children_probe()
            .uses_react_node_tier());
        assert!(!GenStrWrap::__mires_props_builder::<Cow<'static, str>>()
            .__mires_lit_children_probe()
            .uses_react_node_tier());
        assert!(GenStrWrap::__mires_props_builder::<ReactNode>()
            .__mires_lit_children_probe()
            .uses_react_node_tier());
        assert!(GenAnyWrap::__mires_props_builder::<CustomNode>()
            .__mires_lit_children_probe()
            .uses_react_node_tier());
        assert!(!GenAnyWrap::__mires_props_builder::<Cow<'static, str>>()
            .__mires_lit_children_probe()
            .uses_react_node_tier());

        // Exercise Tier 2 builder conversions directly at runtime.
        let cow_b = BadgeCow::__mires_props_builder();
        let cow_val = cow_b
            .__mires_lit_children_probe()
            .into_lit_child("New & <hot>");
        let cow_props = cow_b.__mires_lit_children(cow_val).build();
        assert!(matches!(cow_props.children, Cow::Borrowed("New & <hot>")));

        let box_b = BadgeBoxStr::__mires_props_builder();
        let box_val = box_b
            .__mires_lit_children_probe()
            .into_lit_child("Boxed & <1>");
        let box_props = box_b.__mires_lit_children(box_val).build();
        assert_eq!(&*box_props.children, "Boxed & <1>");

        let arc_b = BadgeArcStr::__mires_props_builder();
        let arc_val = arc_b
            .__mires_lit_children_probe()
            .into_lit_child("Arced & <2>");
        let arc_props = arc_b.__mires_lit_children(arc_val).build();
        assert_eq!(&*arc_props.children, "Arced & <2>");

        let opt_b = BadgeOptCow::__mires_props_builder();
        let opt_val = opt_b
            .__mires_lit_children_probe()
            .into_lit_child("Opt & <3>");
        let opt_props = opt_b.__mires_lit_children(opt_val).build();
        assert!(matches!(
            opt_props.children,
            Some(Cow::Borrowed("Opt & <3>"))
        ));

        let _keep_all: fn() -> Element = AllLiteralChildrenView;
        let _keep_gen_react: fn() -> Element = CallerGenericReact::<CustomNode>;
        let _keep_gen_str: fn() -> Element = CallerGenericStr::<Cow<'static, str>>;

        #[cfg(feature = "ssr")]
        {
            use crate::__private::SsrHtml;
            let _ssr_all: fn() -> SsrHtml = __mires_ssr_AllLiteralChildrenView;
            let _ssr_gen_react: fn() -> SsrHtml = __mires_ssr_CallerGenericReact::<CustomNode>;
            let _ssr_gen_str: fn() -> SsrHtml = __mires_ssr_CallerGenericStr::<Cow<'static, str>>;
        }
    }

    #[cfg(feature = "ssr")]
    #[test]
    #[expect(
        clippy::boxed_local,
        reason = "exercises #[prop(into)] children: Box<str> in compiled SSR"
    )]
    fn ssr_lit_children_probe_escapes_react_node_tier_and_preserves_raw_str_tier() {
        use alloc::borrow::Cow;
        use alloc::sync::Arc;
        use core::cell::RefCell;

        #[derive(Clone)]
        struct CustomNode {
            ssr_html: String,
        }

        impl From<ReactNode> for CustomNode {
            fn from(_node: ReactNode) -> Self {
                let ssr_html = crate::ssr::last_test_ssr_static_fragment().expect(
                    "Tier 1 SSR conversion must pass escaped HTML through ssr_html_from_str",
                );
                Self { ssr_html }
            }
        }

        #[derive(Clone)]
        struct BothNode {
            via_react_node: bool,
            text: String,
        }

        impl From<ReactNode> for BothNode {
            fn from(_node: ReactNode) -> Self {
                let text = crate::ssr::last_test_ssr_static_fragment().expect(
                    "Tier 1 SSR conversion must pass escaped HTML through ssr_html_from_str",
                );
                Self {
                    via_react_node: true,
                    text,
                }
            }
        }

        impl From<&'static str> for BothNode {
            fn from(raw: &'static str) -> Self {
                Self {
                    via_react_node: false,
                    text: String::from(raw),
                }
            }
        }

        type Log = Rc<RefCell<Vec<String>>>;

        #[component]
        fn CustomNodeWrap(#[prop(into)] children: CustomNode, log: Log) -> Element {
            log.borrow_mut().push(children.ssr_html);
            rsx! { <span /> }
        }

        #[component]
        fn BothNodeWrap(#[prop(into)] children: BothNode, log: Log) -> Element {
            assert!(
                children.via_react_node,
                "Tier 1 (From<ReactNode>) must beat Tier 2 (From<&'static str>) when both exist"
            );
            log.borrow_mut().push(children.text);
            rsx! { <span /> }
        }

        #[component]
        fn BadgeCow(#[prop(into)] children: Cow<'static, str>, log: Log) -> Element {
            assert!(
                matches!(children, Cow::Borrowed(_)),
                "Cow<'static, str> literal child must stay Cow::Borrowed without allocating"
            );
            log.borrow_mut().push(String::from(children.as_ref()));
            rsx! { <span /> }
        }

        #[component]
        fn BadgeBoxStr(#[prop(into)] children: Box<str>, log: Log) -> Element {
            log.borrow_mut().push(String::from(&*children));
            rsx! { <span /> }
        }

        #[component]
        fn BadgeArcStr(#[prop(into)] children: Arc<str>, log: Log) -> Element {
            log.borrow_mut().push(String::from(&*children));
            rsx! { <span /> }
        }

        #[component]
        fn BadgeOptCow(#[prop(into)] children: Option<Cow<'static, str>>, log: Log) -> Element {
            let cow = children.expect("Some literal child");
            assert!(matches!(cow, Cow::Borrowed(_)));
            log.borrow_mut().push(String::from(cow.as_ref()));
            rsx! { <span /> }
        }

        #[component]
        fn GenReactWrap<T: From<ReactNode> + 'static>(
            #[prop(into)] children: T,
            sink: Rc<RefCell<Option<T>>>,
        ) -> Element {
            *sink.borrow_mut() = Some(children);
            rsx! { <span /> }
        }

        #[component]
        fn GenStrWrap<T: From<&'static str> + 'static>(
            #[prop(into)] children: T,
            sink: Rc<RefCell<Option<T>>>,
        ) -> Element {
            *sink.borrow_mut() = Some(children);
            rsx! { <span /> }
        }

        #[component]
        fn SsrCustomPage(log: Log) -> Element {
            rsx! { <CustomNodeWrap log={log}>"Custom & <safe>"</CustomNodeWrap> }
        }

        #[component]
        fn SsrCustomAttrPage(log: Log) -> Element {
            rsx! { <CustomNodeWrap log={log} children="Attr & <safe>" /> }
        }

        #[component]
        fn SsrBothPage(log: Log) -> Element {
            rsx! { <BothNodeWrap log={log}>"Both & <safe>"</BothNodeWrap> }
        }

        #[component]
        fn SsrCowPage(log: Log) -> Element {
            rsx! { <BadgeCow log={log}>"New & <hot>"</BadgeCow> }
        }

        #[component]
        fn SsrCowAttrPage(log: Log) -> Element {
            rsx! { <BadgeCow log={log} children="Attr & <hot>" /> }
        }

        #[component]
        fn SsrBoxPage(log: Log) -> Element {
            rsx! { <BadgeBoxStr log={log}>"Box & <1>"</BadgeBoxStr> }
        }

        #[component]
        fn SsrArcPage(log: Log) -> Element {
            rsx! { <BadgeArcStr log={log}>"Arc & <2>"</BadgeArcStr> }
        }

        #[component]
        fn SsrOptCowPage(log: Log) -> Element {
            rsx! { <BadgeOptCow log={log}>"Opt & <3>"</BadgeOptCow> }
        }

        #[component]
        fn SsrGenReactPage(sink: Rc<RefCell<Option<CustomNode>>>) -> Element {
            rsx! { <GenReactWrap::<CustomNode> sink={sink}>"Gen & <node>"</GenReactWrap> }
        }

        #[component]
        fn SsrGenStrCowPage(sink: Rc<RefCell<Option<Cow<'static, str>>>>) -> Element {
            rsx! { <GenStrWrap::<Cow<'static, str>> sink={sink}>"Gen & <cow>"</GenStrWrap> }
        }

        #[component]
        fn SsrGenStrBothPage(sink: Rc<RefCell<Option<BothNode>>>) -> Element {
            rsx! { <GenStrWrap::<BothNode> sink={sink}>"Gen & <both>"</GenStrWrap> }
        }

        // 1. CustomNode (From<ReactNode> only) receives compile-time escaped HTML.
        let _ = crate::ssr::take_test_ssr_static_fragments();
        let log = Rc::new(RefCell::new(Vec::new()));
        let _ = __mires_ssr_SsrCustomPage(Rc::clone(&log));
        assert_eq!(*log.borrow(), vec!["Custom &amp; &lt;safe&gt;"]);
        let frags = crate::ssr::take_test_ssr_static_fragments();
        assert_eq!(frags, vec!["Custom &amp; &lt;safe&gt;", "<span></span>"]);

        // 1b. Attribute form `children="..."` also receives compile-time escaped HTML.
        let log = Rc::new(RefCell::new(Vec::new()));
        let _ = __mires_ssr_SsrCustomAttrPage(Rc::clone(&log));
        assert_eq!(*log.borrow(), vec!["Attr &amp; &lt;safe&gt;"]);
        let _ = crate::ssr::take_test_ssr_static_fragments();

        // 2. BothNode (From<ReactNode> + From<&'static str>) picks Tier 1 compile-time escaping.
        let log = Rc::new(RefCell::new(Vec::new()));
        let _ = __mires_ssr_SsrBothPage(Rc::clone(&log));
        assert_eq!(*log.borrow(), vec!["Both &amp; &lt;safe&gt;"]);
        let _ = crate::ssr::take_test_ssr_static_fragments();

        // 3. BadgeCow (From<&'static str>) receives raw unescaped text and never routes the
        //    escaped string through ssr_html_from_str.
        let log = Rc::new(RefCell::new(Vec::new()));
        let _ = __mires_ssr_SsrCowPage(Rc::clone(&log));
        assert_eq!(*log.borrow(), vec!["New & <hot>"]);
        assert_eq!(
            crate::ssr::take_test_ssr_static_fragments(),
            vec!["<span></span>"]
        );

        let log = Rc::new(RefCell::new(Vec::new()));
        let _ = __mires_ssr_SsrCowAttrPage(Rc::clone(&log));
        assert_eq!(*log.borrow(), vec!["Attr & <hot>"]);
        let _ = crate::ssr::take_test_ssr_static_fragments();

        // 4. Box<str>, Arc<str>, Option<Cow<'static, str>> all receive raw unescaped text.
        let log = Rc::new(RefCell::new(Vec::new()));
        let _ = __mires_ssr_SsrBoxPage(Rc::clone(&log));
        let _ = __mires_ssr_SsrArcPage(Rc::clone(&log));
        let _ = __mires_ssr_SsrOptCowPage(Rc::clone(&log));
        assert_eq!(*log.borrow(), vec!["Box & <1>", "Arc & <2>", "Opt & <3>"]);
        let _ = crate::ssr::take_test_ssr_static_fragments();

        // 5. Generic components resolve Tier 1 vs Tier 2 cleanly at the call site.
        let custom_sink = Rc::new(RefCell::new(None));
        let _ = __mires_ssr_SsrGenReactPage(Rc::clone(&custom_sink));
        assert_eq!(
            custom_sink.borrow().as_ref().expect("captured").ssr_html,
            "Gen &amp; &lt;node&gt;"
        );
        let _ = crate::ssr::take_test_ssr_static_fragments();

        let cow_sink = Rc::new(RefCell::new(None));
        let _ = __mires_ssr_SsrGenStrCowPage(Rc::clone(&cow_sink));
        assert!(matches!(
            cow_sink.borrow().as_ref(),
            Some(Cow::Borrowed("Gen & <cow>"))
        ));
        assert_eq!(
            crate::ssr::take_test_ssr_static_fragments(),
            vec!["<span></span>"]
        );

        let both_sink = Rc::new(RefCell::new(None));
        let _ = __mires_ssr_SsrGenStrBothPage(Rc::clone(&both_sink));
        let both_val = both_sink.borrow();
        let both_val = both_val.as_ref().expect("captured");
        assert!(both_val.via_react_node);
        assert_eq!(both_val.text, "Gen &amp; &lt;both&gt;");
        let _ = crate::ssr::take_test_ssr_static_fragments();

        let _keep_fns = (
            SsrCustomPage as fn(Log) -> Element,
            SsrCustomAttrPage as fn(Log) -> Element,
            SsrBothPage as fn(Log) -> Element,
            SsrCowPage as fn(Log) -> Element,
            SsrCowAttrPage as fn(Log) -> Element,
            SsrBoxPage as fn(Log) -> Element,
            SsrArcPage as fn(Log) -> Element,
            SsrOptCowPage as fn(Log) -> Element,
            SsrGenReactPage as fn(Rc<RefCell<Option<CustomNode>>>) -> Element,
            SsrGenStrCowPage as fn(Rc<RefCell<Option<Cow<'static, str>>>>) -> Element,
            SsrGenStrBothPage as fn(Rc<RefCell<Option<BothNode>>>) -> Element,
        );
    }

    #[test]
    fn rest_props_identity_dep_value_slot_event_composition_and_js_interface_ext_typecheck() {
        fn assert_dep<T: DepValue>() {}
        assert_dep::<RestProps>();
        assert_dep::<&RestProps>();

        let stub = HostHandle::__host_stub(0).as_value();
        let _empty = crate::__private::empty_rest_props();
        let _e0 = crate::__private::extract_rest_props(stub, &[]);
        let _ep = crate::__private::extract_rest_props(stub, &["__p"]);
        let _e1 = crate::__private::extract_rest_props(stub, &["variant"]);
        let _e2 = crate::__private::extract_rest_props(stub, &["variant", "size"]);
        let _keys = _empty.keys();
        _empty.set("id", "mutated");
        let _ = _empty.delete("id");
        _empty.assign(stub);
        let cloned = RestProps::new().with("id", "btn").without("id");
        let _ = cloned;

        crate::extern_components! {
            module = "@radix-ui/react-slot";

            #[props(html = "button")]
            pub fn RadixSlot(as_child: Option<bool>);
        }

        #[component]
        fn ButtonSpreadLastOneWins(
            loading: bool,
            pay: Callback<MouseEvent>,
            #[props(html = "button")] rest: RestProps,
        ) -> Element {
            let rest_ref: &RestProps = &rest;
            use_effect(|| {}, rest);
            use_effect(|| {}, rest_ref);
            let composed = rest.compose_event("onClick", move |ev: MouseEvent| {
                ev.prevent_default();
            });
            let _ = composed;
            rsx! {
                <button {...rest} on_click={if loading { None } else { Some(pay) }}>
                    "Pay"
                </button>
            }
        }

        #[component]
        fn ButtonEventFirst(
            on_click: Option<Callback<MouseEvent>>,
            #[props(html = "button")] rest: RestProps,
        ) -> Element {
            rsx! { <button on_click={on_click} {...rest}>"EventFirst"</button> }
        }

        fn check_slot_composition(
            slot_click: Callback<MouseEvent>,
            btn_click: Callback<MouseEvent>,
        ) -> Element {
            rsx! {
                <>
                    <RadixSlot as_child on_click={slot_click}>
                        <ButtonSpreadLastOneWins loading={false} pay={btn_click} />
                    </RadixSlot>
                    <RadixSlot as_child on_click={slot_click}>
                        <ButtonEventFirst on_click={btn_click} />
                    </RadixSlot>
                </>
            }
        }
        let _keep_slot: fn(Callback<MouseEvent>, Callback<MouseEvent>) -> Element =
            check_slot_composition;

        // `mires_react::prelude::*` re-exports `JsInterfaceExt` for `#[js_interface]` views.
        #[mires::js_interface]
        struct ReactJsCfg {
            pub label: JsString,
        }

        #[derive(Default)]
        struct RustCfg {
            _label: String,
        }

        fn check_ext(cfg: ReactJsCfg, rust_cfg: &RustCfg) {
            let _: Result<RustCfg, mires::JsDecodeError> = cfg.decode::<RustCfg>();
            let _: RustCfg = cfg.decode_or_default::<RustCfg>();
            let _: ReactJsCfg = ReactJsCfg::from_rust(rust_cfg);
        }
        let _keep_ext: fn(ReactJsCfg, &RustCfg) = check_ext;
    }

    #[test]
    fn component_callback_props_accept_inferred_closures_unit_arities_options_into_and_generics() {
        use core::cell::RefCell;

        #[component]
        fn Counter(on_change: Callback<i32>) -> Element {
            let _ = on_change;
            rsx! { <div /> }
        }

        #[component]
        fn UnitButton(on_click: Callback<()>, on_bare: crate::Callback) -> Element {
            let _ = (on_click, on_bare);
            rsx! { <button /> }
        }

        #[component]
        fn DefaultedCallbacks(
            #[prop(default = Callback::noop())] on_change: Callback<i32>,
            #[prop(default)] on_click: Callback<()>,
            #[prop(default = Some(Callback::noop()))] on_opt_def: Option<Callback<i32>>,
        ) -> Element {
            let _ = (on_change, on_click, on_opt_def);
            rsx! { <div /> }
        }

        #[component]
        fn OptCounter(on_change: Option<Callback<i32>>, on_click: Option<Callback<()>>) -> Element {
            let _ = (on_change, on_click);
            rsx! { <div /> }
        }

        #[component]
        fn IntoCallbacks(
            #[prop(into)] on_change: Callback<i32>,
            #[prop(into, default)] on_click: Callback<()>,
            #[prop(into)] on_opt: Option<Callback<String>>,
            #[prop(into, default = None)] on_opt_def: Option<Callback<()>>,
        ) -> Element {
            let _ = (on_change, on_click, on_opt, on_opt_def);
            rsx! { <div /> }
        }

        #[component]
        fn Picker<T: Clone + 'static>(
            items: Vec<T>,
            on_select: Callback<T>,
            on_hover: Option<Callback<T>>,
            on_clear: Callback<()>,
        ) -> Element {
            let _ = (items, on_select, on_hover, on_clear);
            rsx! { <div /> }
        }

        #[component]
        fn UnboundedPicker<T: Clone>(on_select: Option<Callback<T>>) -> Element {
            let _ = on_select;
            rsx! { <div /> }
        }

        crate::extern_components! {
            module = "ui";

            #[props(html = "button")]
            pub fn ExtAction(
                on_submit: Callback<i32>,
                on_close: Callback<()>,
                on_hover: Option<Callback<String>>,
            );
        }

        #[component]
        fn AllCallbackCallers(
            set_val: StateSetter<i32>,
            count: StateSetter<i32>,
            existing_i32: Callback<i32>,
            existing_unit: Callback<()>,
            existing_str: Callback<String>,
            existing_err: Callback<JsValue>,
        ) -> Element {
            rsx! {
                <div>
                    // Required Callback<i32>: zero-annotation inferred closure + Callback::new + existing
                    <Counter on_change={move |n| { let _ = n.abs(); set_val.set(n + 1); }} />
                    <Counter on_change={Callback::new(|n| { let _ = n + 1; })} />
                    <Counter on_change={existing_i32} />

                    // Required Callback<()> and bare Callback: both 0-arg `||` and 1-arg `|_|`
                    <UnitButton on_click={move || count.set(1)} on_bare={move || count.set(2)} />
                    <UnitButton on_click={move |_| count.set(1)} on_bare={move |_| count.set(2)} />
                    <UnitButton on_click={existing_unit} on_bare={Callback::new(|()| {})} />

                    // Defaulted callbacks: omitted, closures (0-arg and 1-arg), Some, None, Callback
                    <DefaultedCallbacks />
                    <DefaultedCallbacks
                        on_change={move |n| { let _ = n.abs(); set_val.set(n); }}
                        on_click={move || count.set(0)}
                        on_opt_def={move |n| { let _ = n.abs(); set_val.set(n); }}
                    />
                    <DefaultedCallbacks
                        on_change={existing_i32}
                        on_click={move |_| count.set(0)}
                        on_opt_def={None}
                    />
                    <DefaultedCallbacks on_opt_def={Some(existing_i32)} />

                    // Optional Option<Callback<T>>: bare inferred closure, 0-arg, 1-arg, Callback, Some, None
                    <OptCounter />
                    <OptCounter
                        on_change={move |n| { let _ = n.abs(); set_val.set(n); }}
                        on_click={move || count.set(3)}
                    />
                    <OptCounter on_change={existing_i32} on_click={move |_| count.set(4)} />
                    <OptCounter on_change={Some(existing_i32)} on_click={Some(existing_unit)} />
                    <OptCounter on_change={None} on_click={None} />

                    // Explicit `#[prop(into)]` continues compiling with zero conflict
                    <IntoCallbacks
                        on_change={move |n| { let _ = n.abs(); set_val.set(n); }}
                        on_click={move || count.set(5)}
                        on_opt={move |s| { let _ = s.len(); }}
                        on_opt_def={move || count.set(6)}
                    />
                    <IntoCallbacks
                        on_change={existing_i32}
                        on_click={move |_| count.set(5)}
                        on_opt={Some(existing_str)}
                        on_opt_def={None}
                    />
                    <IntoCallbacks on_change={existing_i32} on_opt={None} />

                    // Generic components: inferred T and explicit turbofish
                    <Picker
                        items={vec![1_i32, 2, 3]}
                        on_select={move |n| { let _ = n.abs(); set_val.set(n); }}
                        on_hover={move |n| { let _ = n.abs(); }}
                        on_clear={move || count.set(0)}
                    />
                    <Picker::<String>
                        items={vec![String::from("a")]}
                        on_select={move |s| { let _ = s.len(); }}
                        on_hover={None}
                        on_clear={move |_| count.set(0)}
                    />
                    <UnboundedPicker::<i32> on_select={move |n| { let _ = n.abs(); }} />
                    <UnboundedPicker::<i32> on_select={None} />
                    <UnboundedPicker::<i32> on_select={Some(existing_i32)} />

                    // Built-in ErrorBoundary & Suspense: closures + string-literal fallback/reset_key
                    <ErrorBoundary
                        fallback={move |err| { let _ = err.is_null(); rsx! { <p>"Err"</p> } }}
                        on_error={move |err| { let _ = err.is_null(); }}
                        reset_key="reset-1"
                    >
                        <Suspense fallback="Loading...">
                            <span />
                        </Suspense>
                    </ErrorBoundary>
                    <ErrorBoundary on_error={existing_err} />
                    <ErrorBoundary on_error={Some(existing_err)} />
                    <ErrorBoundary on_error={None} />

                    // External components: inferred closures + 0-arg Callback<()> + mixin events
                    <ExtAction
                        on_submit={move |n| { let _ = n.abs(); set_val.set(n); }}
                        on_close={move || count.set(0)}
                        on_hover={move |s| { let _ = s.len(); }}
                        on_click={move |ev| ev.prevent_default()}
                    />
                    <ExtAction
                        on_submit={existing_i32}
                        on_close={move |_| count.set(0)}
                        on_hover={None}
                    />
                </div>
            }
        }

        // Runtime execution check: closures lowered through builder views actually invoke and
        // preserve arguments/unit semantics.
        let log = Rc::new(RefCell::new(Vec::<i32>::new()));
        let log_req = Rc::clone(&log);
        let counter_props =
            crate::__private::into_closure_builder(Counter::__mires_props_builder())
                .on_change(move |n| log_req.borrow_mut().push(n * 10))
                .build();
        counter_props.on_change.emit(4);

        let log_unit0 = Rc::clone(&log);
        let log_unit1 = Rc::clone(&log);
        let unit_props = crate::__private::into_closure_builder(
            crate::__private::into_closure0_builder(UnitButton::__mires_props_builder())
                .on_click(move || log_unit0.borrow_mut().push(100)),
        )
        .on_bare(move |_| log_unit1.borrow_mut().push(200))
        .build();
        unit_props.on_click.emit(());
        unit_props.on_bare.emit(());

        let log_opt = Rc::clone(&log);
        let log_opt_unit = Rc::clone(&log);
        let opt_props = crate::__private::into_closure0_builder(
            crate::__private::into_closure_builder(OptCounter::__mires_props_builder())
                .on_change(move |n| log_opt.borrow_mut().push(n + 1)),
        )
        .on_click(move || log_opt_unit.borrow_mut().push(300))
        .build();
        opt_props.on_change.expect("some on_change").emit(7);
        opt_props.on_click.expect("some on_click").emit(());

        let opt_none_props = OptCounter::__mires_props_builder()
            .on_change(None)
            .on_click(None)
            .build();
        assert!(opt_none_props.on_change.is_none());
        assert!(opt_none_props.on_click.is_none());

        let log_def = Rc::clone(&log);
        let def_props =
            crate::__private::into_closure_builder(DefaultedCallbacks::__mires_props_builder())
                .on_change(move |n| log_def.borrow_mut().push(n))
                .on_opt_def(None)
                .build();
        def_props.on_change.emit(99);
        assert!(def_props.on_opt_def.is_none());

        assert_eq!(&*log.borrow(), &[40, 100, 200, 8, 300, 99]);

        // Zero-overhead representation check: LitBuilder and ClosureBuilders are transparent.
        assert_eq!(
            size_of::<__MiresLitBuilder_Counter<__MiresBuilder_Counter<__MiresMissing_Counter>>>(),
            size_of::<__MiresBuilder_Counter<__MiresMissing_Counter>>()
        );
        assert_eq!(
            size_of::<__MiresClosureBuilder_Counter<__MiresBuilder_Counter<__MiresMissing_Counter>>>(
            ),
            size_of::<__MiresBuilder_Counter<__MiresMissing_Counter>>()
        );
        assert_eq!(
            size_of::<__MiresClosure0Builder_Counter<__MiresBuilder_Counter<__MiresMissing_Counter>>>(
            ),
            size_of::<__MiresBuilder_Counter<__MiresMissing_Counter>>()
        );

        type CallersFn<R> = fn(
            StateSetter<i32>,
            StateSetter<i32>,
            Callback<i32>,
            Callback<()>,
            Callback<String>,
            Callback<JsValue>,
        ) -> R;
        let _keep: CallersFn<Element> = AllCallbackCallers;

        #[cfg(feature = "ssr")]
        {
            use crate::__private::SsrHtml;
            let _ssr: CallersFn<SsrHtml> = __mires_ssr_AllCallbackCallers;
        }
    }

    #[test]
    fn user_non_generic_callback_struct_is_not_hijacked_by_component_macro() {
        #[derive(Clone, Debug, PartialEq, Eq)]
        struct Callback(i32);

        #[component]
        fn UserCallbackComp(cb: Callback, opt: Option<Callback>) -> Element {
            let total = cb.0 + opt.map_or(0, |c| c.0);
            rsx! { <span>{total}</span> }
        }

        #[component(export)]
        fn UserExportBareCallbackComp(cb: Callback, opt: Option<Callback>) -> Element {
            let total = cb.0 + opt.map_or(0, |c| c.0);
            rsx! { <span>{total}</span> }
        }

        let props = UserCallbackComp::__mires_props_builder()
            .cb(Callback(40))
            .opt(Callback(2))
            .build();
        assert_eq!(props.cb, Callback(40));
        assert_eq!(props.opt, Some(Callback(2)));

        let export_props = UserExportBareCallbackCompProps {
            cb: Callback(10),
            opt: Some(Callback(5)),
        };
        let converted: __MiresProps_UserExportBareCallbackComp = export_props.into();
        assert_eq!(converted.cb, Callback(10));
        assert_eq!(converted.opt, Some(Callback(5)));

        fn render_user_cb() -> Element {
            rsx! { <UserCallbackComp cb={Callback(7)} opt={Callback(3)} /> }
        }
        let _keep: fn() -> Element = render_user_cb;
        let _keep_export: fn(UserExportBareCallbackCompProps) -> Element =
            __mires_export_UserExportBareCallbackComp;
    }

    #[test]
    fn type_based_callback_resolution_supports_bare_aliases_fn_ptrs_and_user_generic_callbacks() {
        use core::cell::RefCell;

        // 1. User-defined generic `struct Callback<T>` and `enum Callback` work in both
        //    `#[component]` and `#[component(export)]` without E0277 or Callback hijacking.
        mod user_generic {
            use crate::prelude::{component, rsx, Element};

            #[derive(Clone, Debug, PartialEq, Eq)]
            pub struct Callback<T>(pub T);

            #[component]
            pub fn UserGenericComp(
                cb: Callback<i32>,
                opt: Option<Callback<alloc::string::String>>,
                #[prop(default = Callback(9))] def: Callback<i32>,
            ) -> Element {
                let _ = (cb, opt, def);
                rsx! { <div /> }
            }

            #[component(export)]
            pub fn ExportUserGenericComp(
                cb: Callback<i32>,
                opt: Option<Callback<alloc::string::String>>,
            ) -> Element {
                let _ = (cb, opt);
                rsx! { <div /> }
            }

            pub fn render_user_generic() -> Element {
                rsx! {
                    <>
                        <UserGenericComp
                            cb={Callback(42)}
                            opt={Callback(alloc::string::String::from("ok"))}
                        />
                        <UserGenericComp cb={Callback(1)} opt={None} def={Callback(2)} />
                    </>
                }
            }
        }

        mod user_enum {
            use crate::prelude::{component, rsx, Element};

            #[derive(Clone, Copy, Debug, PartialEq, Eq)]
            pub enum Callback {
                Alpha,
                Beta,
            }

            #[component]
            pub fn UserEnumComp(cb: Callback, opt: Option<Callback>) -> Element {
                let _ = (cb, opt);
                rsx! { <div /> }
            }

            #[component(export)]
            pub fn ExportUserEnumComp(cb: Callback, opt: Option<Callback>) -> Element {
                let _ = (cb, opt);
                rsx! { <div /> }
            }

            pub fn render_user_enum() -> Element {
                rsx! { <UserEnumComp cb={Callback::Alpha} opt={Some(Callback::Beta)} /> }
            }
        }

        let user_gen_props = user_generic::UserGenericComp::__mires_props_builder()
            .cb(user_generic::Callback(11))
            .opt(user_generic::Callback(String::from("hi")))
            .build();
        assert_eq!(user_gen_props.cb, user_generic::Callback(11));
        assert_eq!(
            user_gen_props.opt,
            Some(user_generic::Callback(String::from("hi")))
        );
        assert_eq!(user_gen_props.def, user_generic::Callback(9));
        let _keep_ug: fn() -> Element = user_generic::render_user_generic;
        let _keep_ug_exp: fn(user_generic::ExportUserGenericCompProps) -> Element =
            user_generic::__mires_export_ExportUserGenericComp;
        let _keep_ue: fn() -> Element = user_enum::render_user_enum;
        let _keep_ue_exp: fn(user_enum::ExportUserEnumCompProps) -> Element =
            user_enum::__mires_export_ExportUserEnumComp;

        // 2. Bare `Callback`, `Option<Callback>`, type aliases, and `fn(i32) -> i32` in
        //    `#[component]`, `#[component(export)]`, and `extern_components!`.
        type OnClose = Callback;
        type OnChange = Callback<i32>;

        #[component]
        fn BareDialog(on_close: Callback, opt_close: Option<Callback>) -> Element {
            let _ = (on_close, opt_close);
            rsx! { <div /> }
        }

        #[component]
        fn AliasComp(
            cb: OnChange,
            on_close: OnClose,
            opt_cb: Option<OnChange>,
            opt_close: Option<OnClose>,
        ) -> Element {
            let _ = (cb, on_close, opt_cb, opt_close);
            rsx! { <div /> }
        }

        #[component]
        fn FnPropComp(f: fn(i32) -> i32, opt_f: Option<fn(i32) -> i32>) -> Element {
            let _ = (f, opt_f);
            rsx! { <div /> }
        }

        #[component(export)]
        pub fn ExportDialog(
            on_close: Callback,
            opt_close: Option<Callback>,
            on_alias_close: OnClose,
            on_alias_change: OnChange,
        ) -> Element {
            let _ = (on_close, opt_close, on_alias_close, on_alias_change);
            rsx! { <div /> }
        }

        #[component(export)]
        pub fn ExportRangeDialog(
            #[prop(arg = "next")] on_named: Callback<i32>,
            #[prop(args("min", "max"))] on_range: Option<Callback<(i32, i32)>>,
            on_tuple: Callback<(i32, i32)>,
            #[prop(args())] on_reset: Callback<()>,
        ) -> Element {
            let _ = (on_named, on_range, on_tuple, on_reset);
            rsx! { <div /> }
        }

        crate::extern_components! {
            module = "ui";
            pub fn ExtBareDialog(on_close: Callback, opt_close: Option<Callback>, on_alias: OnClose);
        }

        fn add_one(x: i32) -> i32 {
            x + 1
        }

        fn check_all_call_sites(set_count: StateSetter<i32>) -> Element {
            let close = Callback::noop();
            rsx! {
                <div>
                    <BareDialog on_close={move || close.emit(())} opt_close={move || close.emit(())} />
                    <BareDialog on_close={move |_| close.emit(())} opt_close={move |_| close.emit(())} />
                    <BareDialog on_close={close} opt_close={None} />
                    <AliasComp
                        cb={move |n| { let _ = n.abs(); set_count.set(n); }}
                        on_close={move || close.emit(())}
                        opt_cb={move |n| { let _ = n.abs(); set_count.set(n); }}
                        opt_close={move || close.emit(())}
                    />
                    <AliasComp
                        cb={move |n| set_count.set(n + 1)}
                        on_close={move |_| close.emit(())}
                        opt_cb={None}
                        opt_close={move |_| close.emit(())}
                    />
                    <FnPropComp f={|x| x + 1} opt_f={|x| x * 2} />
                    <FnPropComp f={add_one} opt_f={None} />
                    <ExtBareDialog
                        on_close={move || close.emit(())}
                        opt_close={move || close.emit(())}
                        on_alias={move || close.emit(())}
                    />
                    <ExtBareDialog
                        on_close={move |_| close.emit(())}
                        opt_close={None}
                        on_alias={move |_| close.emit(())}
                    />
                </div>
            }
        }

        // Runtime execution check for bare Callback, type alias, and fn-pointer builders.
        let log = Rc::new(RefCell::new(Vec::<i32>::new()));
        let l1 = Rc::clone(&log);
        let l2 = Rc::clone(&log);
        let dlg_props = crate::__private::into_closure0_builder(
            crate::__private::into_closure0_builder(BareDialog::__mires_props_builder())
                .on_close(move || l1.borrow_mut().push(1)),
        )
        .opt_close(move || l2.borrow_mut().push(2))
        .build();
        dlg_props.on_close.emit(());
        dlg_props.opt_close.expect("some opt_close").emit(());

        let l3 = Rc::clone(&log);
        let l4 = Rc::clone(&log);
        let alias_props = crate::__private::into_closure0_builder(
            crate::__private::into_closure_builder(AliasComp::__mires_props_builder())
                .cb(move |n| l3.borrow_mut().push(n)),
        )
        .on_close(move || l4.borrow_mut().push(4))
        .build();
        alias_props.cb.emit(3);
        alias_props.on_close.emit(());

        let fn_props = crate::__private::into_closure_builder(FnPropComp::__mires_props_builder())
            .f(|x| x + 10)
            .build();
        log.borrow_mut().push((fn_props.f)(5));

        assert_eq!(&*log.borrow(), &[1, 2, 3, 4, 15]);

        // Host ExportDialogProps / ExportRangeDialogProps forward Callback directly without JsCallback rewriting.
        let export_props = ExportDialogProps {
            on_close: Callback::noop(),
            opt_close: Some(Callback::noop()),
            on_alias_close: Callback::noop(),
            on_alias_change: Callback::noop(),
        };
        let _: __MiresProps_ExportDialog = export_props.into();
        let range_props = ExportRangeDialogProps {
            on_named: Callback::noop(),
            on_range: Some(Callback::noop()),
            on_tuple: Callback::noop(),
            on_reset: Callback::noop(),
        };
        let _: __MiresProps_ExportRangeDialog = range_props.into();
        let _keep_callers: fn(StateSetter<i32>) -> Element = check_all_call_sites;
        let _keep_export_dlg: fn(ExportDialogProps) -> Element = __mires_export_ExportDialog;
        let _keep_export_rng: fn(ExportRangeDialogProps) -> Element =
            __mires_export_ExportRangeDialog;
    }

    #[test]
    fn js_fn_handlers_with_js_value_and_promise_return_work_on_html_and_extern_forms() {
        fn assert_into_event<E, H: IntoEventHandler<E>>() {}

        assert_into_event::<FormEvent, JsFn<(JsValue,), mires::Promise>>();
        assert_into_event::<FormEvent, Option<JsFn<(JsValue,), mires::Promise>>>();
        assert_into_event::<FormEvent, JsFn<(JsValue,), mires::TypedPromise<()>>>();
        assert_into_event::<FormEvent, JsFn<(FormEvent,), mires::Promise>>();
        assert_into_event::<FormEvent, JsFn<(), mires::Promise>>();
        assert_into_event::<MouseEvent, JsFn<(JsValue,), mires::Promise>>();
        assert_into_event::<MouseEvent, JsFn<(MouseEvent,), mires::Promise>>();
        assert_into_event::<MouseEvent, Option<JsFn<(MouseEvent,), mires::Promise>>>();
        assert_into_event::<JsValue, JsFn<(JsValue,), mires::Promise>>();

        crate::extern_components! {
            module = "ui";

            #[props(html = "form")]
            pub fn ExternForm();

            pub fn ExplicitForm(on_submit: Option<crate::Callback<FormEvent>>);
        }

        #[component]
        fn WrapForm(#[props(html = "form")] rest: RestProps) -> Element {
            rsx! { <form {...rest} /> }
        }

        struct FormHandlers {
            submit_fn: JsFn<(JsValue,), mires::Promise>,
            typed_submit_fn: JsFn<(JsValue,), mires::TypedPromise<()>>,
            unit_submit_fn: JsFn<(), ()>,
            click_fn: JsFn<(JsValue,), mires::Promise>,
            typed_click_fn: JsFn<(MouseEvent,), mires::Promise>,
            opt_submit_fn: Option<JsFn<(JsValue,), mires::Promise>>,
            rest: RestProps,
        }

        fn check_handlers(h: FormHandlers) -> Element {
            let _composed = h
                .rest
                .compose_event::<FormEvent, _>("onSubmit", h.submit_fn);
            rsx! {
                <div>
                    <form on_submit={h.submit_fn} />
                    <form on_submit={h.typed_submit_fn} />
                    <form on_submit={h.unit_submit_fn} />
                    <form on_submit={h.opt_submit_fn} />
                    <button on_click={h.click_fn} />
                    <button on_click={h.typed_click_fn} />
                    <ExternForm on_submit={h.submit_fn} />
                    <ExternForm on_submit={h.typed_submit_fn} />
                    <ExternForm on_submit={h.unit_submit_fn} />
                    <ExternForm on_submit={None} />
                    <ExplicitForm on_submit={h.submit_fn} />
                    <ExplicitForm on_submit={None} />
                    <WrapForm on_submit={h.submit_fn} />
                </div>
            }
        }

        let _keep: fn(FormHandlers) -> Element = check_handlers;
    }

    #[test]
    fn expected_type_inference_preserved_for_component_default_option_and_extern_props() {
        #[derive(Clone, Default)]
        struct Config {
            retries: u32,
        }

        #[derive(Clone)]
        struct RawItem {
            id: u32,
        }

        #[derive(Clone)]
        struct DisplayItem {
            id: u32,
        }

        impl From<RawItem> for DisplayItem {
            fn from(item: RawItem) -> Self {
                Self { id: item.id }
            }
        }

        #[component]
        fn ReqProps(
            title: String,
            s: i32,
            v: Vec<i32>,
            c: Config,
            r: Rc<dyn Fn(i32) -> i32>,
            item: DisplayItem,
        ) -> Element {
            let _ = (title, s, v, c.retries, r(1), item.id);
            rsx! { <div /> }
        }

        #[component]
        fn DefProps(
            #[prop(default)] title: String,
            #[prop(default)] s: i32,
            #[prop(default)] v: Vec<i32>,
            #[prop(default)] c: Config,
            #[prop(default = Rc::new(|n| n))] r: Rc<dyn Fn(i32) -> i32>,
            #[prop(default = DisplayItem { id: 0 })] item: DisplayItem,
        ) -> Element {
            let _ = (title, s, v, c.retries, r(1), item.id);
            rsx! { <div /> }
        }

        #[component]
        fn OptProps(
            title: Option<String>,
            s: Option<i32>,
            v: Option<Vec<i32>>,
            c: Option<Config>,
            item: Option<DisplayItem>,
        ) -> Element {
            let _ = (title, s, v, c, item);
            rsx! { <div /> }
        }

        #[component]
        fn List(v: Vec<i32>) -> Element {
            let _ = v;
            rsx! { <ul /> }
        }

        type OnUser = Callback<i32>;

        crate::extern_components! {
            module = "ui-inference";

            pub fn ExtReq(
                title: String,
                s: i32,
                items: Vec<i32>,
                cfg: Config,
                render: Rc<dyn Fn(i32) -> i32>,
                item: DisplayItem,
                raw: JsValue,
                on_close: Callback,
                on_user: OnUser,
            );

            pub fn ExtOpt(
                items: Option<Vec<i32>>,
                cfg: Option<Config>,
                item: Option<DisplayItem>,
                raw: Option<JsValue>,
                on_close: Option<Callback>,
                on_user: Option<OnUser>,
            );
        }

        fn check_all_inference_sites(raw_num: &str) -> Element {
            let v_req = [1_i32, 2, 3].into_iter().collect();
            let v_def = [4_i32, 5].into_iter().collect();
            let v_opt = [6_i32, 7].into_iter().collect();
            let v_ext = [8_i32, 9].into_iter().collect();
            let v_ext_opt = [10_i32, 11].into_iter().collect();
            rsx! {
                <div>
                    <ReqProps
                        title={"x".into()}
                        s={raw_num.parse().unwrap()}
                        v={[1_i32, 2].into_iter().collect()}
                        c={Default::default()}
                        r={Rc::new(|n| n + 1)}
                        item={RawItem { id: 1 }.into()}
                    />
                    <List v={v_req} />

                    <DefProps
                        title={"x".into()}
                        s={raw_num.parse().unwrap()}
                        v={[1_i32, 2].into_iter().collect()}
                        c={Default::default()}
                        r={Rc::new(|n| n + 1)}
                        item={RawItem { id: 2 }.into()}
                    />
                    <DefProps v={v_def} />

                    <OptProps
                        title={Some("x".into())}
                        s={Some(raw_num.parse().unwrap())}
                        v={Some([1_i32, 2].into_iter().collect())}
                        c={Some(Default::default())}
                        item={Some(RawItem { id: 3 }.into())}
                    />
                    <OptProps v={Some(v_opt)} />
                    <OptProps title={String::from("bare")} c={Config::default()} />
                    <OptProps title={None} s={None} v={None} c={None} item={None} />

                    <ExtReq
                        title={"x".into()}
                        s={raw_num.parse().unwrap()}
                        items={[1_i32, 2].into_iter().collect()}
                        cfg={Default::default()}
                        render={Rc::new(|n| n + 1)}
                        item={RawItem { id: 4 }.into()}
                        raw="ergonomic-js-val"
                        on_close={move || {}}
                        on_user={move |n| { let _ = n.abs(); }}
                    />
                    <ExtReq
                        title="lit"
                        s={1}
                        items={v_ext}
                        cfg={Config::default()}
                        render={Rc::new(|n| n * 2)}
                        item={DisplayItem { id: 5 }}
                        raw={42_i32}
                        on_close={move |_| {}}
                        on_user={Callback::new(|_n: i32| {})}
                    />
                    <ExtOpt
                        items={Some([1_i32, 2].into_iter().collect())}
                        cfg={Some(Default::default())}
                        item={Some(RawItem { id: 6 }.into())}
                        raw="opt-js"
                        on_close={move || {}}
                        on_user={move |n| { let _ = n.abs(); }}
                    />
                    <ExtOpt
                        items={Some(v_ext_opt)}
                        cfg={None}
                        item={None}
                        raw={None}
                        on_close={None}
                        on_user={None}
                    />
                </div>
            }
        }

        let _keep: fn(&str) -> Element = check_all_inference_sites;
    }
}
