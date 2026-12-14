use mires::prelude::*;
use mires_react::prelude::*;

#[js_export]
#[derive(Clone)]
pub struct SectionSpec {
    pub id: i32,
    pub count: i32,
    pub minimum: i32,
}

#[component]
fn Field(id: i32, minimum: i32) -> Element {
    let (text, set_text) = use_state(|| String::from("item"));
    let value = text.get();
    let valid = value.len() as i32 >= minimum;
    let class = if valid { "valid" } else { "invalid" };
    let message = if valid { "" } else { "Too short" };
    rsx! {
        <label class={class}>
            {id}
            <input value={value} on_change={move |event: ChangeEvent| set_text.set(event.target_value())} />
            <small>{message}</small>
        </label>
    }
}

#[component]
fn Section(id: i32, count: i32, minimum: i32) -> Element {
    let fields: Vec<Element> = (0..count)
        .map(|i| {
            let field = id * 100 + i;
            let limit = minimum + i % 3;
            rsx! { <Field key={field} id={field} minimum={limit} /> }
        })
        .collect();
    rsx! { <fieldset><legend>{id}</legend>{fields}</fieldset> }
}

#[component(export)]
pub fn Form(schema: Vec<SectionSpec>, cross: bool, extended: bool, status: i32) -> Element {
    let (account, set_account) = use_state(|| String::from("acme"));
    let value = account.get();
    let extra = if cross { value.len() as i32 % 4 } else { 0 };
    let sections: Vec<Element> = schema
        .into_iter()
        .filter(|spec| extended || spec.id < 10)
        .map(|spec| {
            let minimum = spec.minimum + extra;
            rsx! { <Section key={spec.id} id={spec.id} count={spec.count} minimum={minimum} /> }
        })
        .collect();
    let validation = match status {
        1 => "Checking",
        2 => "Available",
        3 => "Taken",
        _ if value.len() < 4 => "Too short",
        _ => "",
    };
    rsx! {
        <form>
            <label>"Account"<input value={value} on_change={move |event: ChangeEvent| set_account.set(event.target_value())} /></label>
            <output>{validation}</output>
            {sections}
        </form>
    }
}
