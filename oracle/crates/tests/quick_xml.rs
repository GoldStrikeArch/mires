use quick_xml::events::Event;
use quick_xml::reader::Reader;

#[test]
fn streaming_xml_reader() {
    let xml = r#"<items><item k="a">one</item><item k="b">two</item></items>"#;
    let mut reader = Reader::from_str(xml);
    let mut attrs = Vec::new();
    let mut texts = Vec::new();
    loop {
        match reader.read_event().unwrap() {
            Event::Start(e) if e.name().as_ref() == b"item" => {
                for a in e.attributes() {
                    let a = a.unwrap();
                    attrs.push(String::from_utf8(a.value.into_owned()).unwrap());
                }
            }
            Event::Text(t) => texts.push(t.unescape().unwrap().into_owned()),
            Event::Eof => break,
            _ => {}
        }
    }
    assert_eq!(attrs, vec!["a", "b"]);
    assert_eq!(texts, vec!["one", "two"]);
}
