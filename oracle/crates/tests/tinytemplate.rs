use serde::Serialize;
use tinytemplate::TinyTemplate;

#[derive(Serialize)]
struct Context {
    name: String,
    items: Vec<u32>,
}

#[test]
fn tinytemplate_render() {
    let mut tt = TinyTemplate::new();
    tt.add_template("t", "Hi {name}: {{ for v in items }}{v};{{ endfor }}").unwrap();
    let ctx = Context { name: "World".into(), items: vec![1, 2, 3] };
    let out = tt.render("t", &ctx).unwrap();
    assert_eq!(out, "Hi World: 1;2;3;");
}
