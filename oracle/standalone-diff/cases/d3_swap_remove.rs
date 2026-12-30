struct Job {
    id: u32,
    cost: f64,
}
fn take_cheapest(jobs: &mut Vec<Job>) -> (u32, f64, usize) {
    let mut best = 0;
    for i in 0..jobs.len() {
        if jobs[i].cost < jobs[best].cost {
            best = i;
        }
    }
    let j = jobs.swap_remove(best);
    let rest = std::mem::replace(jobs, Vec::new());
    (j.id, j.cost, rest.len())
}
pub fn show() {
    let mut v = vec![
        Job { id: 1, cost: 4.5 },
        Job { id: 2, cost: 1.5 },
        Job { id: 3, cost: 3.0 },
    ];
    println!("{:?}", take_cheapest(&mut v));
}
