#[test]
fn parse_xml_attributes_namespaces_and_text() {
    let xml = r#"<catalog xmlns:bk="urn:books"><bk:book id="1"><title>Rust &amp; JS</title><price>42</price></bk:book></catalog>"#;
    let doc = roxmltree::Document::parse(xml).unwrap();
    let root = doc.root_element();
    assert_eq!(root.tag_name().name(), "catalog");
    let book = root.first_element_child().unwrap();
    assert_eq!(book.tag_name().name(), "book");
    assert_eq!(book.tag_name().namespace(), Some("urn:books"));
    assert_eq!(book.attribute("id"), Some("1"));
    let title = book.children().find(|n| n.has_tag_name("title")).unwrap();
    assert_eq!(title.text(), Some("Rust & JS"));
}
