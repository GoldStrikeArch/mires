use mires::prelude::*;
use mires_react::prelude::*;

mires_react::extern_components! {
    module = "@bench/widgets";

    pub fn Grid(data: JsValue, selected: i32, pick: Callback<i32>);
    pub fn Details(selected: i32, options: JsValue);
    pub fn Trend(data: JsValue, options: JsValue);
    pub fn Switcher(selected: i32, pick: Callback<i32>);
}

#[component(export)]
pub fn Interop(data: JsValue, options: JsValue, tick: i32) -> Element {
    let (selected, set_selected) = use_state(|| 0_i32);
    let pick = Callback::new(move |id: i32| set_selected.set(id));
    let active = selected.get();
    rsx! {
        <section>
            <output>{tick}</output>
            <Switcher selected={active} pick={pick}/>
            <Details selected={active} options={options}/>
            <Grid data={data} selected={active} pick={pick}/>
            <Trend data={data} options={options}/>
        </section>
    }
}
