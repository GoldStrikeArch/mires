#![forbid(unsafe_code)]

mod bindings {
    pub mod lucide;
}

use mires_react::prelude::*;

use crate::bindings::lucide::Sparkles;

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

#[component(export)]
pub fn SiblingDashboard(heading: String) -> Element {
    let (count, set_count) = use_state(|| 0_i32);
    let (slot_clicks, set_slot_clicks) = use_state(|| 0_i32);
    let count_label = format!("Clicks: {}", count.get());
    let slot_count_text = format!("{}", slot_clicks.get());

    rsx! {
        <section data-testid="sibling-dashboard">
            <h1 data-testid="dashboard-heading">{heading}</h1>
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
