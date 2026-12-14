use mires::prelude::*;
use mires_react::prelude::*;

#[js_interface]
pub struct Sale {
    pub day: i32,
    pub market: i32,
    pub product: i32,
    pub price: i32,
    pub quantity: i32,
}

#[derive(Clone)]
struct Bin {
    id: usize,
    orders: i32,
    units: i32,
    revenue: i32,
}

impl Bin {
    fn add(&mut self, quantity: i32, revenue: i32) {
        self.orders += 1;
        self.units += quantity;
        self.revenue += revenue;
    }

    fn value(&self, units: bool) -> i32 {
        if units {
            self.units
        } else {
            self.revenue
        }
    }
}

fn bins(count: usize) -> Vec<Bin> {
    (0..count)
        .map(|id| Bin {
            id,
            orders: 0,
            units: 0,
            revenue: 0,
        })
        .collect()
}

fn aggregate(
    data: JsArray<Sale>,
    byproduct: bool,
    market: i32,
    start: i32,
    end: i32,
) -> (Vec<Bin>, Vec<Bin>) {
    let mut groups = bins(32);
    let mut months = bins(12);
    for i in 0..data.len() {
        let sale = data.get(i);
        let day = sale.day();
        if day < start || day >= end || (market >= 0 && market != sale.market()) {
            continue;
        }
        let group = if byproduct {
            sale.product()
        } else {
            sale.market()
        };
        let quantity = sale.quantity();
        let revenue = sale.price() * quantity;
        groups[group as usize].add(quantity, revenue);
        months[(day / 30) as usize].add(quantity, revenue);
    }
    (groups, months)
}

fn ranked(groups: &[Bin], descending: bool) -> Vec<Bin> {
    let mut rows = groups.to_vec();
    rows.sort_unstable_by(|a, b| {
        if a.revenue == b.revenue {
            a.id.cmp(&b.id)
        } else if descending {
            b.revenue.cmp(&a.revenue)
        } else {
            a.revenue.cmp(&b.revenue)
        }
    });
    rows
}

#[component]
fn BarChart(bins: Vec<Bin>, units: bool) -> Element {
    let peak = bins
        .iter()
        .map(|bin| bin.value(units))
        .max()
        .unwrap_or(1)
        .max(1);
    let bars: Vec<Element> = bins.iter().map(|bin| {
        let height = bin.value(units) * 160 / peak;
        rsx! { <rect key={bin.id} x={bin.id * 18} y={160 - height} width={16} height={height}/> }
    }).collect();
    rsx! { <svg width={bins.len() * 18} height={160}>{bars}</svg> }
}

#[component]
fn Breakdown(bins: Vec<Bin>) -> Element {
    let rows: Vec<Element> = bins
        .iter()
        .map(|bin| {
            rsx! { <tr key={bin.id}>
                <td>{bin.id}</td><td>{bin.orders}</td><td>{bin.units}</td><td>{bin.revenue}</td>
            </tr> }
        })
        .collect();
    rsx! { <table><tbody>{rows}</tbody></table> }
}

#[component(export)]
pub fn Analytics(
    data: JsArray<Sale>,
    byproduct: bool,
    market: i32,
    start: i32,
    end: i32,
    descending: bool,
    units: bool,
) -> Element {
    let (groups, months) = aggregate(data, byproduct, market, start, end);
    let ordered = ranked(&groups, descending);
    rsx! {
        <section>
            <BarChart bins={groups} units={units}/>
            <BarChart bins={months.clone()} units={false}/>
            <Breakdown bins={ordered}/>
            <Breakdown bins={months}/>
        </section>
    }
}
