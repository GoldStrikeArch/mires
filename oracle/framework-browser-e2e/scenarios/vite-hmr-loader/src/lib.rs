#![forbid(unsafe_code)]

use mires::prelude::*;
use mires_react::prelude::*;

#[js_export(name = "loader")]
pub fn loader() -> String {
    "loader-v1".to_owned()
}

#[component(export)]
pub fn RoutePanel(loader_data: String) -> Element {
    let (count, set_count) = use_state(|| 0_i32);
    let heading = "Heading V1";
    let count_text = format!("{}", count.get());

    rsx! {
        <section data-testid="hmr-panel">
            <h1 data-testid="hmr-heading">{heading}</h1>
            <p data-testid="hmr-loader-data">{loader_data}</p>
            <span data-testid="hmr-count">{count_text}</span>
            <button
                type="button"
                data-testid="hmr-inc"
                on_click={move |_| set_count.update(|n| *n + 1)}
            >
                "Increment"
            </button>
        </section>
    }
}
