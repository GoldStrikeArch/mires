use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, PartialEq, Serialize, Deserialize)]
struct Package {
    name: String,
    version: String,
    edition: String,
    authors: Vec<String>,
    publish: bool,
}

#[derive(Debug, PartialEq, Serialize, Deserialize)]
struct DepSpec {
    version: String,
    #[serde(default)]
    features: Vec<String>,
    #[serde(default)]
    optional: bool,
}

#[derive(Debug, PartialEq, Serialize, Deserialize)]
struct BinTarget {
    name: String,
    path: String,
}

#[derive(Debug, PartialEq, Serialize, Deserialize)]
struct Manifest {
    package: Package,
    #[serde(default)]
    dependencies: BTreeMap<String, DepSpec>,
    #[serde(default)]
    bin: Vec<BinTarget>,
    metadata: Metadata,
}

#[derive(Debug, PartialEq, Serialize, Deserialize)]
struct Metadata {
    port: u16,
    ratio: f64,
    notes: String,
    raw_path: String,
    nested: Nested,
}

#[derive(Debug, PartialEq, Serialize, Deserialize)]
struct Nested {
    flag: bool,
    tag: String,
}

const SAMPLE_TOML: &str = r#"
# Sample Cargo-like TOML document
[package]
name = "mires-demo"
version = "0.4.2"
edition = "2024"
authors = ["Alice <a@example.com>", "Bob <b@example.com>"]
publish = false

[dependencies]
serde = { version = "1.0", features = ["derive", "alloc"] }
toml = { version = "1.2", optional = true }

[[bin]]
name = "app"
path = "src/main.rs"

[[bin]]
name = "cli"
path = "src/cli.rs"

[metadata]
port = 8_080
ratio = 0.75
notes = """
line one: café \u00e9
line two: \U0001F980"""
raw_path = 'C:\Users\demo\file.toml'
nested.flag = true
nested.tag = "dotted-key"
"#;

#[test]
fn toml_parse_and_roundtrip_struct() {
    let manifest: Manifest = toml::from_str(SAMPLE_TOML).expect("valid TOML");
    assert_eq!(manifest.package.name, "mires-demo");
    assert_eq!(manifest.package.version, "0.4.2");
    assert_eq!(manifest.package.authors.len(), 2);
    assert!(!manifest.package.publish);

    assert_eq!(manifest.dependencies["serde"].version, "1.0");
    assert_eq!(
        manifest.dependencies["serde"].features,
        vec!["derive".to_string(), "alloc".to_string()]
    );
    assert!(!manifest.dependencies["serde"].optional);
    assert!(manifest.dependencies["toml"].optional);

    assert_eq!(manifest.bin.len(), 2);
    assert_eq!(manifest.bin[0].name, "app");
    assert_eq!(manifest.bin[1].path, "src/cli.rs");

    assert_eq!(manifest.metadata.port, 8080);
    assert!((manifest.metadata.ratio - 0.75).abs() < 1e-12);
    assert_eq!(manifest.metadata.notes, "line one: café é\nline two: 🦀");
    assert_eq!(manifest.metadata.raw_path, r"C:\Users\demo\file.toml");
    assert!(manifest.metadata.nested.flag);
    assert_eq!(manifest.metadata.nested.tag, "dotted-key");

    let encoded = toml::to_string(&manifest).expect("serialize TOML");
    let decoded: Manifest = toml::from_str(&encoded).expect("re-parse serialized TOML");
    assert_eq!(decoded, manifest);
}

#[test]
fn toml_value_types_and_quoted_keys() {
    let doc = r#"
"a.b" = "quoted"
hex = 0xdead_beef
oct = 0o755
bin = 0b1010_0101
neg = -42
multiline_lit = '''
no \escapes here
second line'''
matrix = [[1, 2], [3, 4]]
date = 2026-11-29T07:30:00Z
"#;
    let table: toml::Table = doc.parse().expect("parse Table");
    assert_eq!(table["a.b"].as_str(), Some("quoted"));
    assert_eq!(table["hex"].as_integer(), Some(0xdead_beef));
    assert_eq!(table["oct"].as_integer(), Some(0o755));
    assert_eq!(table["bin"].as_integer(), Some(0b1010_0101));
    assert_eq!(table["neg"].as_integer(), Some(-42));
    assert_eq!(
        table["multiline_lit"].as_str(),
        Some("no \\escapes here\nsecond line")
    );
    let matrix = table["matrix"].as_array().expect("matrix array");
    assert_eq!(matrix.len(), 2);
    assert_eq!(matrix[1].as_array().unwrap()[0].as_integer(), Some(3));
    let dt = table["date"].as_datetime().expect("datetime");
    assert_eq!(dt.to_string(), "2026-11-29T07:30:00Z");
}

#[test]
fn toml_error_span_and_message() {
    let bad = "[package]\nname = \"ok\"\nport = [1, 2,\n";
    let err = bad.parse::<toml::Table>().expect_err("expected parse error");
    let span = err.span().expect("error should carry source span");
    assert!(span.start <= bad.len());
    assert!(span.end <= bad.len());
    let rendered = err.to_string();
    assert!(rendered.contains("TOML parse error"), "got: {rendered}");
    assert!(rendered.contains("line 4") || rendered.contains("line 3"), "got: {rendered}");

    let dup_key = "a = 1\na = 2\n";
    let err2 = dup_key.parse::<toml::Table>().expect_err("duplicate key");
    assert!(err2.span().is_some());
    assert!(err2.message().contains("duplicate"), "got: {}", err2.message());
}
