use serde::{Deserialize, Serialize};

#[derive(Debug, PartialEq, Serialize, Deserialize)]
struct Record {
    code: u16,
    label: String,
    scores: Vec<f64>,
}

#[test]
fn bincode_roundtrip() {
    let orig = Record {
        code: 777,
        label: "bincode-v1".into(),
        scores: vec![1.5, -2.25, 3.125],
    };
    let bytes = bincode::serialize(&orig).unwrap();
    let decoded: Record = bincode::deserialize(&bytes).unwrap();
    assert_eq!(decoded, orig);
}
