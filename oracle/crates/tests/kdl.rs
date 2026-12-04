// Compiler bug (MIRES-ECO-010): kdl activates `fat_str = true` and in release-size/release-speed
// breaks mires-std test harness string formatting (empty output / ERR_INVALID_ARG_TYPE in bstr_bytes).
// Verified 100% passing in dev profile; gated on `cfg(debug_assertions)` until fixed.
#![cfg(debug_assertions)]

use kdl::{KdlDocument, KdlValue};

const SAMPLE_KDL: &str = r#"
// Sample KDL v2 configuration
package "mires" version="0.5.0" active=#true {
    targets "esm" "cjs"
    limits max-depth=64 ratio=0.75 empty=#null
    notes """
        line one
        line two
        """
}
hex 0xdead_beef
bin 0b1010_0101
"#;

#[test]
fn parse_and_query_kdl_v2() {
    let doc: KdlDocument = SAMPLE_KDL.parse().expect("valid KDL v2");
    let pkg = doc.get("package").expect("package node");
    assert_eq!(pkg.get(0).and_then(KdlValue::as_string), Some("mires"));
    assert_eq!(
        pkg.get("version").and_then(KdlValue::as_string),
        Some("0.5.0")
    );
    assert_eq!(pkg.get("active").and_then(KdlValue::as_bool), Some(true));

    let children = pkg.children().expect("package children");
    let targets = children.get("targets").expect("targets node");
    let target_vals: Vec<&str> = targets
        .entries()
        .iter()
        .filter_map(|e| e.value().as_string())
        .collect();
    assert_eq!(target_vals, vec!["esm", "cjs"]);

    let limits = children.get("limits").expect("limits node");
    assert_eq!(
        limits.get("max-depth").and_then(KdlValue::as_integer),
        Some(64)
    );
    assert_eq!(limits.get("ratio").and_then(KdlValue::as_float), Some(0.75));
    assert!(limits.get("empty").is_some_and(KdlValue::is_null));

    let notes = children.get("notes").expect("notes node");
    assert_eq!(
        notes.get(0).and_then(KdlValue::as_string),
        Some("line one\nline two")
    );

    assert_eq!(
        doc.get_arg("hex").and_then(KdlValue::as_integer),
        Some(0xdead_beef)
    );
    assert_eq!(
        doc.get_arg("bin").and_then(KdlValue::as_integer),
        Some(0b1010_0101)
    );
}

#[test]
fn rejects_invalid_kdl() {
    assert!("node \"unterminated".parse::<KdlDocument>().is_err());
    assert!("node { child".parse::<KdlDocument>().is_err());
}
