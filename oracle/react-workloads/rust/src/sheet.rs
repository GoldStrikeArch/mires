use mires::prelude::*;
use mires_react::prelude::*;

fn calculate(inputs: JsArray<JsValue>, rate: i32) -> Vec<i32> {
    let mut cells: Vec<i32> = (0..50).map(|i| inputs.get(i).read()).collect();
    let mut total = 0;
    for i in 1..50 {
        let parent = if i == 1 { 0 } else { cells[49 + i / 2] };
        let value = parent + cells[i] * rate;
        cells.push(value);
        total += value;
    }
    cells.push(total);
    cells
}

#[component]
fn SheetRow(inputs: JsArray<JsValue>, rate: i32, left: i32) -> Element {
    let values = calculate(inputs, rate);
    let cells: Vec<Element> = values
        .into_iter()
        .enumerate()
        .map(|(i, value)| {
            let selected = left <= i as i32 && (i as i32) < left + 12;
            let class = if selected { "selected" } else { "normal" };
            rsx! { <td key={i} class={class}>{value}</td> }
        })
        .collect();
    rsx! { <tr>{cells}</tr> }
}

#[component(export)]
pub fn Sheet(data: Vec<JsArray<JsValue>>, rate: i32, top: i32, left: i32) -> Element {
    let rows: Vec<Element> = data
        .into_iter()
        .enumerate()
        .map(|(i, inputs)| {
            let selected = top <= i as i32 && (i as i32) < top + 8;
            let start = if selected { left } else { -12 };
            rsx! { <SheetRow key={i} inputs={inputs} rate={rate} left={start} /> }
        })
        .collect();
    rsx! { <table><tbody>{rows}</tbody></table> }
}
