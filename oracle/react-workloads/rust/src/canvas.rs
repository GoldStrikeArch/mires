use mires::prelude::*;
use mires_react::prelude::*;

fn rect(x: i32, y: i32, width: i32, height: i32) -> JsString {
    JsString::from(x)
        .concat_str(",")
        .concat(y.into())
        .concat_str(",")
        .concat(width.into())
        .concat_str(",")
        .concat(height.into())
}

#[component]
#[expect(
    clippy::too_many_arguments,
    reason = "Keep the same scalar React props in all benchmark variants"
)]
fn Group(
    index: i32,
    x: i32,
    y: i32,
    width: i32,
    sx: i32,
    sy: i32,
    sw: i32,
    fill: JsString,
) -> Element {
    let shapes: Vec<Element> = (0..20)
        .map(|id| {
            let col = id % 10;
            let left = col * width / 10;
            let w = (col + 1) * width / 10 - left - 2;
            let px = if index == 0 { sx } else { x } + left;
            let py = if index == 0 { sy } else { y } + id / 10 * 10;
            let hit = sw > 0 && px < sx + sw && px + w > sx && py < sy + 18 && py + 8 > sy;
            let kind = if index == 0 {
                fill
            } else if hit {
                "hit".into()
            } else {
                "normal".into()
            };
            rsx! { <i key={id} title={rect(px, py, w, 8)} class={kind} /> }
        })
        .collect();
    rsx! { <div>{shapes}</div> }
}

#[component]
fn Frame(index: i32, width: i32, sx: i32, sy: i32, sw: i32, fill: JsString) -> Element {
    let groups: Vec<Element> = (0..5)
        .map(|j| {
            let x = index % 10 * 120;
            let y = index / 10 * 120 + j * 20;
            rsx! { <Group key={j} index={index * 5 + j} x={x} y={y} width={width}
            sx={sx} sy={sy} sw={sw} fill={fill} /> }
        })
        .collect();
    rsx! { <section>{groups}</section> }
}

fn snap(n: i32) -> i32 {
    let nearest = (n + 5) / 10 * 10;
    if (nearest - n).abs() <= 2 {
        nearest
    } else {
        n
    }
}

#[derive(Clone)]
struct History {
    positions: Vec<i32>,
    cursor: usize,
}

impl History {
    fn nudge(&self) -> Self {
        let mut positions = self.positions[..=self.cursor].to_vec();
        positions.push(self.positions[self.cursor] + 17);
        Self {
            positions,
            cursor: self.cursor + 1,
        }
    }

    fn undo(&self) -> Self {
        Self {
            positions: self.positions.clone(),
            cursor: self.cursor.saturating_sub(1),
        }
    }

    fn redo(&self) -> Self {
        Self {
            positions: self.positions.clone(),
            cursor: (self.cursor + 1).min(self.positions.len() - 1),
        }
    }
}

#[component(export)]
pub fn Canvas(dx: i32, dy: i32, resize: i32, fill: JsString, zoom: i32, pan: i32) -> Element {
    let (history, set_history) = use_state(|| History {
        positions: vec![0],
        cursor: 0,
    });
    let shift = history.with(|h| h.positions[h.cursor]);
    let sx = snap(dx + shift);
    let sy = snap(dy);
    let sw = 98 + resize;
    let frames: Vec<Element> = (0..50)
        .map(|index| {
            let x = index % 10 * 120;
            let y = index / 10 * 120;
            let active = index == 0 || (x < sx + sw && x + 98 > sx && y < sy + 18 && y + 98 > sy);
            let color: JsString = if index == 0 { fill } else { "normal".into() };
            rsx! { <Frame key={index} index={index} width={if index == 0 {sw+2} else {100}}
            sx={if active {sx} else {0}} sy={if active {sy} else {0}}
            sw={if active {sw} else {0}} fill={color} /> }
        })
        .collect();
    let inspector = rect(sx, sy, sw, 18).concat_str(",").concat(fill);
    let view = JsString::from(zoom)
        .concat_str(",")
        .concat(pan.into())
        .concat_str(",")
        .concat((pan * 2).into());
    rsx! {
        <main>
            <aside>
                <output>{inspector}</output>
                <button on_click={move |_| set_history.update(History::nudge)}>"Nudge"</button>
                <button on_click={move |_| set_history.update(History::undo)}>"Undo"</button>
                <button on_click={move |_| set_history.update(History::redo)}>"Redo"</button>
            </aside>
            <canvas width={1200} height={600} title={view}>{frames}</canvas>
        </main>
    }
}
