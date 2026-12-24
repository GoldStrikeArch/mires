//! `useVirtualizer` of @tanstack/react-virtual. Direct DOM updates are off, as by default.

use std::rc::Rc;

use mires::{js_bindings, JsFn};
use mires_react::prelude::*;

use crate::options::Config;
use crate::virtualizer::Virtualizer;

js_bindings! {
    module = "react-dom";

    #[js(call = "flushSync")]
    fn react_flush_sync(callback: JsFn<(), ()>);
}

pub fn flush_sync(callback: impl Fn() + 'static) {
    react_flush_sync(JsFn::new(callback));
}

pub struct HookOptions {
    pub use_flush_sync: bool,
    pub direct_dom_updates: bool,
}

fn apply_direct_styles(direct: Ref<bool>) {
    assert!(!direct.get(), "direct DOM updates are outside this port");
}

pub fn use_virtualizer(config: Config, hook: HookOptions) -> Rc<Virtualizer> {
    let HookOptions {
        use_flush_sync,
        direct_dom_updates,
    } = hook;
    let (_, dispatch) = use_reducer(|renders: &u32, (): &()| renders + 1, || 0);
    let rerender = use_ref(move || dispatch).get();
    let direct = use_ref(move || direct_dom_updates);
    direct.set(direct_dom_updates);
    let measuring_from_ref = use_ref(|| false);
    let on_change = config.on_change.clone();
    let resolved = Config {
        on_change: Some(Rc::new(move |instance, sync| {
            apply_direct_styles(direct);
            if use_flush_sync && sync && !measuring_from_ref.get() {
                flush_sync(move || rerender.dispatch(()));
            } else {
                rerender.dispatch(());
            }
            if let Some(on_change) = &on_change {
                on_change(instance, sync);
            }
        })),
        ..config
    };
    let initial = resolved.clone();
    let (state, _) = use_state(move || Rc::new(Virtualizer::new(&initial)));
    let instance = state.get();
    instance.set_options(&resolved);
    let mounted = Rc::clone(&instance);
    use_layout_effect_with_cleanup(
        move || {
            let instance = Rc::clone(&mounted);
            Some(Box::new(move || instance.cleanup()))
        },
        (),
    );
    let updated = Rc::clone(&instance);
    use_layout_effect(
        move || {
            apply_direct_styles(direct);
            updated.will_update();
        },
        EveryRender,
    );
    use_layout_effect(move || apply_direct_styles(direct), EveryRender);
    instance
}
