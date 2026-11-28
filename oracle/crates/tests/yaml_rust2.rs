use yaml_rust2::{YamlEmitter, YamlLoader};

#[test]
fn yaml_parse_and_emit() {
    let s = "
foo:
  - list1
  - list2
bar:
  - 1
  - 2.0
";
    let docs = YamlLoader::load_from_str(s).unwrap();
    let doc = &docs[0];
    assert_eq!(doc["foo"][0].as_str(), Some("list1"));
    assert_eq!(doc["bar"][0].as_i64(), Some(1));
    let mut out = String::new();
    let mut emitter = YamlEmitter::new(&mut out);
    emitter.dump(doc).unwrap();
    assert!(out.contains("list1"));
}
