use std::collections::VecDeque;
fn drain(mut q: VecDeque<u32>) -> (Vec<String>, Option<u32>) {
    let mut last: Option<u32> = None;
    let mut log = vec![];
    while let Some(job) = q.pop_front() {
        match last {
            None => log.push(format!("first {job}")),
            Some(p) => log.push(format!("{job} after {p}")),
        }
        last = Some(job);
    }
    (log, last)
}
pub fn show() {
    println!("{:?}", drain(VecDeque::from(vec![7, 8, 9])));
}
