pub struct Mesh {
    points: Vec<[f32; 3]>,
}

pub fn show() {
    let mut m = Mesh {
        points: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    };
    m.points.push([0.5, 0.5, 1.0]);
    m.points.insert(1, [2.0, 2.0, 2.0]);
    println!("{} {:?}", m.points.len(), m.points);
}
