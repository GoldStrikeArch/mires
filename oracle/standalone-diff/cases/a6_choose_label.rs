fn label(name: Option<&str>, nick: Option<&str>, formal: bool) -> String {
    let shown = if formal { name } else { nick };
    match nick {
        None => format!("{} (no nickname)", shown.unwrap_or("?")),
        Some(n) => format!("{} aka {n}", shown.unwrap_or("?")),
    }
}
pub fn show() {
    println!(
        "{}; {}",
        label(Some("Ann"), None, true),
        label(Some("Bob"), Some("bobby"), true)
    );
}
