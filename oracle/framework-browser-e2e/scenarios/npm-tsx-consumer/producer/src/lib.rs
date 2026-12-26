#![forbid(unsafe_code)]

use mires_react::prelude::*;

extern_components! {
    module = "./button.tsx";

    #[props(html = "button")]
    pub fn ShadcnButton(variant: Option<String>, children: ReactNode);
}

#[component(export)]
pub fn TailwindCounterCard(title: String) -> Element {
    let (count, set_count) = use_state(|| 0_i32);
    let label = format!("Pressed {} times", count.get());

    rsx! {
        <section
            data-testid="tw-card"
            class="bg-indigo-600 text-white p-6 rounded-xl shadow-md"
        >
            <h2 data-testid="tw-title" class="text-xl font-bold">{title}</h2>
            <ShadcnButton
                variant="primary"
                data-testid="tw-btn"
                on_click={move |_| set_count.update(|n| *n + 1)}
            >
                {label}
            </ShadcnButton>
        </section>
    }
}
