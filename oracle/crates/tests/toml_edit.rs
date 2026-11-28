use toml_edit::{value, DocumentMut};

#[test]
fn toml_edit_preserve_and_mutate() {
    let src = "# header comment\n[package]\nname = \"demo\"\nversion = \"0.1.0\"\n";
    let mut doc = src.parse::<DocumentMut>().unwrap();
    assert_eq!(doc["package"]["name"].as_str(), Some("demo"));
    doc["package"]["version"] = value("0.2.0");
    let rendered = doc.to_string();
    assert!(rendered.starts_with("# header comment\n"));
    assert!(rendered.contains("version = \"0.2.0\""));
}
