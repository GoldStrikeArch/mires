fn ext(name: &str) -> &str {
    name.split('.').last().unwrap_or("none")
}
pub fn show() {
    println!("{} {}", ext("photo.jpeg"), ext("a.tar.gz"));
}
