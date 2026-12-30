struct Todo {
    id: u32,
    done: bool,
}
pub fn show() {
    let mut todos = Vec::new();
    for id in 1..6 {
        todos.push(Todo {
            id,
            done: id % 2 == 0,
        });
    }
    todos.retain(|t| !t.done);
    println!(
        "{} left, ids {:?}",
        todos.len(),
        todos.iter().map(|t| t.id).collect::<Vec<_>>()
    );
}
