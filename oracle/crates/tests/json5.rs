use serde::Deserialize;

#[derive(Debug, PartialEq, Deserialize)]
struct Config {
    name: String,
    ports: Vec<u16>,
    hex: u32,
}

#[test]
fn json5_parse_comments_and_trailing_commas() {
    let input = r#"{
        // single-line comment
        name: 'mires',
        ports: [80, 443,],
        /* block comment */
        hex: 0x2a,
    }"#;
    let cfg: Config = json5::from_str(input).unwrap();
    assert_eq!(cfg, Config { name: "mires".into(), ports: vec![80, 443], hex: 42 });
}
