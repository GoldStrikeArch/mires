#[inline(never)]
pub fn generations(n: u32) -> Vec<Vec<u32>> {
    let mut current = Box::new(vec![0]);
    let mut all = Vec::new();
    for i in 1..=n {
        let old = *current;
        *current = vec![i, i * 10];
        all.push(old);
    }
    all.push(*current);
    all
}

pub fn show() {
    println!("{:?}", generations(3));
}
