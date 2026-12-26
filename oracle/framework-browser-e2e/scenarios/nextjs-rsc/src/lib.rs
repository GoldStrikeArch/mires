#![forbid(unsafe_code)]

use mires::prelude::*;
use mires_react::prelude::*;

// Plain Rust export stays server-callable without any manual `chunk = "..."` annotation.
#[js_export(name = "formatServerGreeting")]
pub fn format_server_greeting(name: &str) -> String {
    format!("Hello from Rust RSC, {name}!")
}

// Interactive React component automatically splits into a `"use client"` boundary module.
#[component(export)]
pub fn Counter(initial: i32) -> Element {
    let (count, set_count) = use_state(move || initial);
    let count_text = format!("{}", count.get());

    rsx! {
        <section data-testid="rsc-counter">
            <span data-testid="rsc-count">{count_text}</span>
            <button
                type="button"
                data-testid="rsc-inc"
                on_click={move |_| set_count.update(|n| *n + 1)}
            >
                "Increment"
            </button>
        </section>
    }
}
