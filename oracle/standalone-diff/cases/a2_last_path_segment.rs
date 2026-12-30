fn page(path: &str) -> String {
    match path.split('/').last() {
        Some(s) if !s.is_empty() => s.to_string(),
        _ => "index".to_string(),
    }
}
pub fn show() {
    println!("{} {}", page("/docs/intro"), page("/docs/"));
}
