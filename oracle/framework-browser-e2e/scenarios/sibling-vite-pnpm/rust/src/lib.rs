#![forbid(unsafe_code)]

mod bindings {
    pub mod lucide;
}

use mires::prelude::*;
use mires_react::prelude::*;

use crate::bindings::lucide::Sparkles;

// Compile-time regression guard: a user-defined generic `struct Callback<T>` must not collide
// with `mires_react::Callback<T>` inside `#[component]` props, and standard Rust expressions
// (`.into()`, `.collect()`, `Default::default()`, `Rc::new(|n| ...)`, and inferred `let v`) must
// infer their type directly from the declared prop type.
mod user_callback_shadow {
    use std::rc::Rc;

    use mires_react::prelude::{component, rsx, Element};

    #[derive(Clone)]
    pub struct Callback<T>(pub T);

    #[derive(Clone, Default)]
    pub struct BadgeCfg {
        pub prefix: String,
    }

    #[component]
    pub fn InferredPropsBadge(
        title: String,
        items: Vec<i32>,
        cfg: BadgeCfg,
        render: Rc<dyn Fn(i32) -> i32>,
    ) -> Element {
        let total: i32 = items.iter().copied().map(|n| render(n)).sum();
        let text = format!("{}{title}:{total}", cfg.prefix);
        rsx! { <span data-testid="inferred-props">{text}</span> }
    }

    #[component]
    pub fn ShadowedCallbackBadge(cb: Callback<i32>) -> Element {
        let label = format!("shadow-{}", cb.0);
        let nums = [1_i32, 2].into_iter().collect();
        rsx! {
            <span>
                <span data-testid="shadow-cb">{label}</span>
                <InferredPropsBadge
                    title={"ok".into()}
                    items={nums}
                    cfg={Default::default()}
                    render={Rc::new(|n| n + 1)}
                />
            </span>
        }
    }
}

extern_components! {
    module = "./bridge.tsx";

    pub fn LocalBridgeBadge(label: String);

    #[props(html)]
    pub fn SlotTrigger(as_child: Option<bool>, children: ReactNode);
}

#[component]
fn SlotActionButton(
    label: String,
    on_local_click: Callback<()>,
    #[props(html = "button")] rest: RestProps,
) -> Element {
    let merged =
        rest.merge_class("rust-slot-btn")
            .compose_event("onClick", move |_ev: MouseEvent| {
                on_local_click.emit(());
            });
    rsx! {
        <button {...merged} type="button">
            {label}
        </button>
    }
}

// Regression guard: mutating `rest` inside a component must NOT leak across re-renders or
// StrictMode passes.
#[component]
fn RestMutatingBadge(render_tick: i32, #[props(html = "div")] rest: RestProps) -> Element {
    let once_val = rest.get("data-once");
    let seen_once = if once_val.is_string() {
        once_val.read::<JsString>().to_rust_string()
    } else {
        "missing".to_owned()
    };
    rest.delete("data-once");
    let cls_val = rest.get("className");
    let prev_cls = if cls_val.is_string() {
        cls_val.read::<JsString>().to_rust_string()
    } else {
        String::new()
    };
    rest.set("className", JsString::new(&format!("{prev_cls} appended")));
    let summary = format!("tick={render_tick};once={seen_once}");
    rsx! {
        <div {...rest} data-testid="rest-mut-badge">
            {summary}
        </div>
    }
}

// Regression guard: exported component with bare `Callback` and `Option<Callback>` must emit
// `() => void` / `(() => void) | undefined` in `.d.mts` and invoke cleanly at runtime.
#[component(export)]
pub fn PingButton(on_ping: Callback, on_opt_ping: Option<Callback>) -> Element {
    rsx! {
        <button
            type="button"
            data-testid="bare-callback-btn"
            on_click={move |_| {
                on_ping.emit(());
                if let Some(opt) = on_opt_ping {
                    opt.emit(());
                }
            }}
        >
            "Ping"
        </button>
    }
}

#[component(export)]
pub fn SiblingDashboard(heading: String) -> Element {
    let (count, set_count) = use_state(|| 0_i32);
    let (slot_clicks, set_slot_clicks) = use_state(|| 0_i32);
    let count_label = format!("Clicks: {}", count.get());
    let slot_count_text = format!("{}", slot_clicks.get());
    let tick = count.get();

    rsx! {
        <section data-testid="sibling-dashboard">
            <h1 data-testid="dashboard-heading">{heading}</h1>
            <user_callback_shadow::ShadowedCallbackBadge cb={user_callback_shadow::Callback(7)} />
            <div data-testid="lucide-wrapper">
                <Sparkles size={18} data-testid="rust-lucide-icon" />
            </div>
            <LocalBridgeBadge label={"From out-of-root bridge.tsx".to_string()} />
            <div>
                <button
                    type="button"
                    data-testid="counter-btn"
                    on_click={move |_| set_count.update(|n| *n + 1)}
                >
                    {count_label}
                </button>
            </div>
            <RestMutatingBadge
                render_tick={tick}
                class="base"
                data-once="preserved"
            />
            <div>
                <SlotTrigger as_child={true} class="slot-outer">
                    <SlotActionButton
                        label={"Toggle Slot".to_string()}
                        on_local_click={Callback::new(move |()| set_slot_clicks.update(|n| *n + 1))}
                        class="caller-slot"
                        data-testid="slot-aschild-btn"
                    />
                </SlotTrigger>
                <span data-testid="slot-click-count">{slot_count_text}</span>
            </div>
        </section>
    }
}
