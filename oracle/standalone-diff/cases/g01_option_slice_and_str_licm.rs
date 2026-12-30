#[derive(Clone, Copy)]
pub struct Group<'a> {
    name: &'a str,
    items: &'a [u32],
}

#[inline(never)]
pub fn weigh(groups: &[Group]) -> usize {
    let mut prev: Option<Group> = None;
    let mut sum = 0;
    for g in groups {
        for i in 0..2 {
            if let Some(p) = prev {
                if i < p.items.len() {
                    sum += p.items[i] as usize * p.name.len();
                }
            }
        }
        prev = if g.items.is_empty() { None } else { Some(*g) };
    }
    sum
}

pub fn show() {
    let (a, b) = (vec![1, 2, 3], vec![4, 5]);
    println!(
        "{}",
        weigh(&[
            Group {
                name: "one",
                items: &a
            },
            Group {
                name: "none",
                items: &[]
            },
            Group {
                name: "three",
                items: &b
            },
            Group {
                name: "x",
                items: &a
            },
        ])
    );
}
