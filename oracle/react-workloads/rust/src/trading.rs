use mires::prelude::*;
use mires_react::prelude::*;

#[js_interface]
pub struct Instrument {
    pub id: i32,
    pub sector: i32,
    pub price: i32,
    pub open: i32,
    pub spread: i32,
    pub low: i32,
    pub high: i32,
    pub volume: i32,
}

#[component]
fn InstrumentRow(quote: JsObject, selected: bool, pinned: bool) -> Element {
    let q = Instrument::from_value_unchecked(quote.as_value());
    let price = q.price();
    let class = if pinned {
        "pinned"
    } else if selected {
        "selected"
    } else {
        "normal"
    };
    rsx! {
        <tr class={class}>
            <td>{q.id()}</td><td>{price}</td><td>{price - q.open()}</td>
            <td>{price - q.spread()}</td><td>{price + q.spread()}</td>
            <td>{q.open()}</td><td>{q.low()}</td><td>{q.high()}</td>
            <td>{q.volume()}</td><td>{price * q.volume()}</td>
        </tr>
    }
}

fn order(data: JsArray<Instrument>, sectors: i32, sorted: bool, pinned: i32) -> Vec<Instrument> {
    let mut quotes: Vec<_> = (0..data.len())
        .map(|i| data.get(i))
        .filter(|q| q.sector() < sectors)
        .collect();
    if sorted || pinned >= 0 {
        quotes.sort_unstable_by(|a, b| {
            (b.id() == pinned)
                .cmp(&(a.id() == pinned))
                .then_with(|| {
                    if sorted {
                        b.price().cmp(&a.price())
                    } else {
                        std::cmp::Ordering::Equal
                    }
                })
                .then_with(|| a.id().cmp(&b.id()))
        });
    }
    quotes
}

const CSS: &str = ".quotes{height:576px;overflow:auto;overflow-anchor:none}.quotes>div{position:relative}.quotes table{position:absolute;border-spacing:0;width:100%}.quotes tr{height:24px}.quotes .selected{background:#def}.quotes .pinned{position:sticky;top:0;background:#ffc}";

#[component(export)]
pub fn Trading(
    data: JsArray<Instrument>,
    sectors: i32,
    sorted: bool,
    selected: i32,
    pinned: i32,
    start: usize,
    count: usize,
) -> Element {
    let quotes = order(data, sectors, sorted, pinned);
    let height = quotes.len() * 24;
    let rows: Vec<Element> = quotes.iter().skip(start).take(count).map(|q| {
        let id = q.id();
        rsx! { <InstrumentRow key={id} quote={q.as_object()} selected={id == selected} pinned={id == pinned}/> }
    }).collect();
    rsx! {
        <section>
            <style>{CSS}</style>
            <div class="quotes">
                <div style={Style::new().height(height)}>
                    <table style={Style::new().top(start * 24)}><tbody>{rows}</tbody></table>
                </div>
            </div>
        </section>
    }
}
