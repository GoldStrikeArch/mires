#[inline(never)]
pub fn walk(steps: &[(i32, i32)]) -> Vec<[i32; 2]> {
    let mut path = vec![[0, 0]];
    for &(dx, dy) in steps {
        let [x, y] = path[path.len() - 1];
        path.push([x + dx, y + dy]);
    }
    path
}

pub fn show() {
    println!("{:?}", walk(&[(1, 0), (0, 1), (2, 2)]));
}
