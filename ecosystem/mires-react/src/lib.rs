//! Ergonomic, zero-`unsafe` React 19 bindings, hooks, events, client DOM mounting, SSR,
//! `rsx!`, and `#[component]` runtime support for `mires`.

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
pub mod server;
mod ssr;
pub mod style;

#[doc(hidden)]
#[path = "private.rs"]
pub mod __private;

pub use mires_react_macro::{component, extern_components, rsx};

pub use dom::{create_portal, create_portal_keyed, create_root, hydrate_root, Root};
pub use element::{
    create_element, create_element_keyed, create_element_raw, create_element_raw_keyed, Component,
    Element, IntoKey, IntoPropValue, IntoReactNode, NumOrStr, ReactNode,
};
pub use events::{
    Callback, ChangeEvent, FocusEvent, FormEvent, IntoEventHandler, KeyboardEvent, MouseEvent,
    SyntheticEvent,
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
pub use server::{render_to_static_markup, render_to_string, SsrHtml};
pub use style::{IntoStyle, Style};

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
        assert_eq!(size_of::<FormEvent>(), size_of::<HostHandle>());
        assert_eq!(size_of::<KeyboardEvent>(), size_of::<HostHandle>());
        assert_eq!(size_of::<FocusEvent>(), size_of::<HostHandle>());
        assert_eq!(size_of::<NodeRef>(), size_of::<HostHandle>());
        assert_eq!(size_of::<NodeRef<Element>>(), size_of::<HostHandle>());
        assert_eq!(size_of::<Context<String>>(), size_of::<HostHandle>());
        assert_eq!(size_of::<Root>(), size_of::<HostHandle>());
        assert_eq!(size_of::<SsrHtml>(), size_of::<JsValue>());
        assert_eq!(size_of::<crate::__private::DepSlot>(), size_of::<u32>());
        assert_eq!(
            size_of::<crate::__private::ValueSlot<Element>>(),
            size_of::<u32>()
        );
        assert_eq!(size_of::<crate::__private::KeyedSlot>(), size_of::<u32>());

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
        assert_into_event::<MouseEvent, JsFn<(MouseEvent,), ()>>();
        assert_into_event::<ChangeEvent, Callback<ChangeEvent>>();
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

            let _html: String = render_to_string(el);
            let _static_html: String = render_to_static_markup(el);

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
            let _ = crate::__private::unpack_rust_props::<i32, i32>(packed.as_value(), |v| *v);
            let f: JsFn<(JsValue,), Element> = JsFn::new(move |_raw: JsValue| el);
            let _reg: Component<i32> =
                crate::__private::register_component(f, "Demo", "demo::Demo");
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

        fn check_ergonomics(on_toggle: Callback<MouseEvent>) -> Element {
            rsx! {
                <>
                    <DemoCard title="No Subtitle">
                        <input on_change={move |e| { let _ = e.target_value(); }} />
                        <button on_click={on_toggle}>"Toggle"</button>
                    </DemoCard>
                    <DemoCard title="Lit Subtitle" subtitle="Direct string literal">
                        <form on_submit={move |e| e.prevent_default()}>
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

        let _keep: fn(Callback<MouseEvent>) -> Element = check_ergonomics;
    }

    #[test]
    fn memo_dep_and_memo_slot_autoref_dispatch_work_for_known_and_custom_types() {
        use crate::__private::{
            memo_eval_probe, MemoCache, MemoDep, MemoDepFallback as _, MemoDepProbe, MemoSlot,
            MemoSlotBoxed as _, MemoSlotProbe,
        };

        #[derive(Clone)]
        struct CustomStruct {
            _id: u32,
        }

        // Verify all documented `MemoDep` impls exist.
        fn assert_memo_dep<T: MemoDep + ?Sized>() {}
        assert_memo_dep::<bool>();
        assert_memo_dep::<i8>();
        assert_memo_dep::<i16>();
        assert_memo_dep::<i32>();
        assert_memo_dep::<i64>();
        assert_memo_dep::<isize>();
        assert_memo_dep::<u8>();
        assert_memo_dep::<u16>();
        assert_memo_dep::<u32>();
        assert_memo_dep::<u64>();
        assert_memo_dep::<usize>();
        assert_memo_dep::<f32>();
        assert_memo_dep::<f64>();
        assert_memo_dep::<char>();
        assert_memo_dep::<str>();
        assert_memo_dep::<&str>();
        assert_memo_dep::<String>();
        assert_memo_dep::<&String>();
        assert_memo_dep::<JsString>();
        assert_memo_dep::<JsValue>();
        assert_memo_dep::<JsObject>();
        assert_memo_dep::<mires::JsArray<JsValue>>();
        assert_memo_dep::<mires::JsArray<i32>>();
        assert_memo_dep::<()>();
        assert_memo_dep::<Element>();
        assert_memo_dep::<ReactNode>();
        assert_memo_dep::<NodeRef>();
        assert_memo_dep::<HostHandle>();
        assert_memo_dep::<State<CustomStruct>>();
        assert_memo_dep::<Memo<CustomStruct>>();
        assert_memo_dep::<Ref<CustomStruct>>();
        assert_memo_dep::<StateSetter<CustomStruct>>();
        assert_memo_dep::<Context<CustomStruct>>();
        assert_memo_dep::<Component<CustomStruct>>();
        assert_memo_dep::<Callback<CustomStruct>>();
        assert_memo_dep::<Option<i32>>();
        assert_memo_dep::<Option<String>>();

        // Priority-1 inherent dispatch returns `Some`; Priority-2 fallback returns `None`.
        assert!(MemoDepProbe(&42_i32).__mires_dep_key().is_some());
        assert!(MemoDepProbe("hello").__mires_dep_key().is_some());
        let owned = String::from("owned");
        assert!(MemoDepProbe(&owned).__mires_dep_key().is_some());
        let state = State::from_box(HostBox::new(CustomStruct { _id: 1 }));
        assert!(MemoDepProbe(&state).__mires_dep_key().is_some());
        let cb: Callback<i32> = Callback::noop();
        assert!(MemoDepProbe(&cb).__mires_dep_key().is_some());
        let opt_some: Option<u32> = Some(7);
        let opt_none: Option<u32> = None;
        assert!(MemoDepProbe(&opt_some).__mires_dep_key().is_some());
        assert!(MemoDepProbe(&opt_none).__mires_dep_key().is_some());

        let custom = CustomStruct { _id: 99 };
        assert!(MemoDepProbe(&custom).__mires_dep_key().is_none());
        let custom_vec = vec![1_i32, 2, 3];
        assert!(MemoDepProbe(&custom_vec).__mires_dep_key().is_none());

        #[expect(
            clippy::needless_borrow,
            reason = "verifies double-reference autoref dispatch syntax directly"
        )]
        {
            assert!((&&MemoDepProbe(&42_i32)).__mires_dep_key().is_some());
            assert!((&&MemoDepProbe(&custom)).__mires_dep_key().is_none());
        }

        // Verify all documented `MemoSlot` direct JS-value impls exist.
        fn assert_memo_slot<T: MemoSlot>() {}
        assert_memo_slot::<Element>();
        assert_memo_slot::<ReactNode>();
        assert_memo_slot::<JsValue>();
        assert_memo_slot::<JsString>();
        assert_memo_slot::<JsObject>();
        assert_memo_slot::<HostHandle>();
        assert_memo_slot::<mires::JsArray<JsValue>>();
        assert_memo_slot::<mires::JsArray<i32>>();
        assert_memo_slot::<bool>();
        assert_memo_slot::<i8>();
        assert_memo_slot::<i16>();
        assert_memo_slot::<i32>();
        assert_memo_slot::<i64>();
        assert_memo_slot::<u8>();
        assert_memo_slot::<u16>();
        assert_memo_slot::<u32>();
        assert_memo_slot::<u64>();
        assert_memo_slot::<isize>();
        assert_memo_slot::<usize>();
        assert_memo_slot::<f32>();
        assert_memo_slot::<f64>();
        assert_memo_slot::<char>();
        assert_memo_slot::<&'static str>();
        assert_memo_slot::<String>();
        assert_memo_slot::<Option<Element>>();
        assert_memo_slot::<Option<ReactNode>>();
        assert_memo_slot::<Callback<i32>>();
        assert_memo_slot::<(i32, Element)>();
        assert_memo_slot::<(i32, Element, Element)>();
        assert_memo_slot::<(i32, Element, Element, Element)>();
        assert_memo_slot::<(i32, i32, i32, Element, bool)>();

        // Autoref dispatch for `MemoSlotProbe`: direct JS values hit priority-1 (`true`),
        // arbitrary `Clone + 'static` structs/vecs hit `MemoSlotBoxed` fallback (`false`).
        assert!(MemoSlotProbe::<Element>::new().is_direct_slot());
        assert!(MemoSlotProbe::for_val(&42_i32).is_direct_slot());
        assert!(MemoSlotProbe::for_val(&owned).is_direct_slot());
        assert!(MemoSlotProbe::for_val(&cb).is_direct_slot());
        assert!(!MemoSlotProbe::for_val(&custom).is_direct_slot());
        assert!(!MemoSlotProbe::for_val(&custom_vec).is_direct_slot());

        // Autoref dispatch for `MemoEvalProbe` with inferred closure return types.
        assert!(memo_eval_probe(|| 42_i32).is_direct_eval());
        assert!(memo_eval_probe(|| String::from("ok")).is_direct_eval());
        assert!(!memo_eval_probe(|| CustomStruct { _id: 1 }).is_direct_eval());
        assert!(!memo_eval_probe(|| vec![1_i32, 2]).is_direct_eval());

        // Type-check full runtime helper surface for Phase B codegen.
        fn check_phase_b_helpers(el: Element, node: ReactNode, comp: Component<i32>) {
            use crate::__private::{DepSlot, KeyedSlot, ValueSlot};

            let cache = MemoCache::new(8);
            let dep0 = DepSlot::new(0);
            let k = MemoDepProbe(&42_i32).__mires_dep_key().unwrap();
            let dirty = cache.is_dep_sentinel(dep0) || cache.dep_changed(dep0, k);
            if dirty {
                cache.set_dep(dep0, k);
            }
            let el_slot = ValueSlot::<Element>::new(1);
            let _ = cache.is_sentinel(el_slot);
            cache.set_element(el_slot, el);
            let _: Element = cache.get_element(el_slot);
            let cb = Callback::new(|_n: i32| {});
            let cb_slot = ValueSlot::<Callback<i32>>::new(2);
            cache.set_callback(cb_slot, &cb);
            let _: Callback<i32> = cache.get_callback(cb_slot);

            let p_el = MemoSlotProbe::for_val(&el);
            let p_el_slot = ValueSlot::<Element>::new(3);
            p_el.store_slot(cache, p_el_slot, &el);
            let _: Element = MemoSlotProbe::<Element>::new().load_slot(cache, p_el_slot);

            let custom_val = CustomStruct { _id: 7 };
            let p_custom = MemoSlotProbe::for_val(&custom_val);
            let p_custom_slot = ValueSlot::<CustomStruct>::new(4);
            p_custom.store_slot(cache, p_custom_slot, &custom_val);
            let _: CustomStruct =
                MemoSlotProbe::<CustomStruct>::new().load_slot(cache, p_custom_slot);

            let _: Element = memo_eval_probe(|| el).eval_slot(cache, ValueSlot::new(5), dirty);
            let _: CustomStruct = memo_eval_probe(|| CustomStruct { _id: 8 }).eval_slot(
                cache,
                ValueSlot::new(6),
                dirty,
            );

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

            // Breakthroughs #1-#4 runtime contracts: KeyedCache RAII guard, scalar-array MemoDep, SsrHtml.
            let arr_dep = [1_i32, 2, 3, 4];
            assert!(MemoDepProbe(&arr_dep).__mires_dep_key().is_some());
            let kc = crate::__private::KeyedCache::from_slot(cache, KeyedSlot::new(7));
            {
                let active = kc.begin_list();
                let prev = active.get_prev(key);
                let _sub = crate::__private::KeyedCache::entry_child_cache(prev, 0);
                let _inner = crate::__private::KeyedCache::entry_inner_cache(prev, 1, 4);
                active.touch_hit(key);
                active.put_next(key, crate::__private::arr1(el.as_value()));
            }
            let _ = crate::__private::set_fresh_element_key(el, key);
            let _ = crate::__private::clone_element_with_key(el, key);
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
        let _keep: fn(Element, ReactNode, Component<i32>) = check_phase_b_helpers;
    }

    #[test]
    fn deref_chain_memo_eq_eval_and_export_probes_dispatch_cleanly() {
        use crate::__private::{
            export_decode_probe, extern_prop_probe, memo_eq_probe, memo_eval_probe, DepSlot,
            MemoCache, RawExportProps, ValueSlot,
        };

        #[derive(Clone)]
        struct CustomStruct {
            _id: u32,
        }
        #[derive(Clone, PartialEq)]
        struct EqStruct {
            id: u32,
        }
        struct NonCloneStruct {
            _id: u32,
        }

        let owned = String::from("owned");
        let custom = CustomStruct { _id: 99 };
        let custom_vec = vec![1_i32, 2, 3];
        let eq_val = EqStruct { id: 42 };
        let non_clone = NonCloneStruct { _id: 5 };
        let eq_ref: &EqStruct = &eq_val;
        let eq_double_ref: &&EqStruct = &eq_ref;
        let slice_ref: &[i32] = custom_vec.as_slice();
        let non_eq_ref: &CustomStruct = &custom;
        let opt_ref: Option<&EqStruct> = Some(&eq_val);
        let vec_refs: Vec<&EqStruct> = vec![&eq_val];
        let empty_els: Vec<Element> = Vec::new();
        let empty_nodes: Vec<ReactNode> = Vec::new();

        // Borrowck-safe bypass for non-`'static` references and `!Clone` values in `MemoEvalProbe`.
        assert!(!memo_eval_probe(|| NonCloneStruct { _id: 3 }).is_direct_eval());
        {
            let local_str = String::from("local");
            let local_item = EqStruct { id: 7 };
            let local_ref: &str = local_str.as_str();
            let local_opt: Option<&EqStruct> = Some(&local_item);
            let local_vec: Vec<&EqStruct> = vec![&local_item];
            assert!(!memo_eval_probe(|| local_ref).is_direct_eval());
            assert!(!memo_eval_probe(|| &local_item).is_direct_eval());
            assert!(!memo_eval_probe(|| local_opt).is_direct_eval());
            assert!(!memo_eval_probe(|| local_vec).is_direct_eval());
        }

        // 8-tier `MemoEqProbe` dispatch verification (zero `&&`, zero borrowck failures).
        assert_eq!(memo_eq_probe(&42_i32).eq_tier(), 1);
        assert_eq!(memo_eq_probe(&owned).eq_tier(), 1);
        assert_eq!(memo_eq_probe(&empty_els).eq_tier(), 2);
        assert_eq!(memo_eq_probe(&empty_nodes).eq_tier(), 2);
        assert_eq!(memo_eq_probe(&eq_double_ref).eq_tier(), 3);
        assert_eq!(memo_eq_probe(&eq_ref).eq_tier(), 4);
        assert_eq!(memo_eq_probe(&slice_ref).eq_tier(), 5);
        assert_eq!(memo_eq_probe(&non_eq_ref).eq_tier(), 5);
        assert_eq!(memo_eq_probe(&opt_ref).eq_tier(), 6);
        assert_eq!(memo_eq_probe(&vec_refs).eq_tier(), 6);
        assert_eq!(memo_eq_probe(&custom_vec).eq_tier(), 7);
        assert_eq!(memo_eq_probe(&eq_val).eq_tier(), 7);
        assert_eq!(memo_eq_probe(&custom).eq_tier(), 8);
        assert_eq!(memo_eq_probe(&non_clone).eq_tier(), 8);

        assert!(export_decode_probe::<Vec<i32>>().is_cached());
        assert!(!export_decode_probe::<NonCloneStruct>().is_cached());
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

        fn check_new_probe_helpers(key: JsValue, dirty: bool) {
            let cache = MemoCache::new(8);
            let dep0 = DepSlot::new(0);
            let _slot_raw = cache.get_slot_raw(0);
            let _cb1 =
                cache.eval_callback(ValueSlot::<Callback<i32>>::new(2), dirty, || |_n: i32| {});
            let _cb2 = cache
                .eval_event_callback(ValueSlot::<Callback<i32>>::new(2), dirty, || |_n: i32| {});
            let _eq_chk = memo_eq_probe(&42_i32).check_dep(cache, dep0);
            memo_eq_probe(&42_i32).store_dep(cache, dep0, _eq_chk);
            let _raw_type_check: Option<RawExportProps<CustomStruct>> = None;
            crate::__private::assert_props_object(key);
            let _: CustomStruct = export_decode_probe::<CustomStruct>().decode_cached(
                cache,
                dep0,
                ValueSlot::new(4),
                key,
            );
            let _: NonCloneStruct = export_decode_probe::<NonCloneStruct>().decode_cached(
                cache,
                dep0,
                ValueSlot::new(4),
                key,
            );
            let v = 42_i32;
            let _ = extern_prop_probe(&v).into_extern_prop(v);
            let cv = CustomStruct { _id: 1 };
            let _ = extern_prop_probe(&cv).into_extern_prop(cv);
        }
        let _keep: fn(JsValue, bool) = check_new_probe_helpers;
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
}
