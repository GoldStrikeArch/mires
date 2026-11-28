use handlebars::Handlebars;
use serde::Serialize;

#[derive(Serialize)]
struct Data {
    user: String,
    nums: Vec<i32>,
}

#[test]
fn handlebars_render_each() {
    let mut reg = Handlebars::new();
    reg.register_template_string("tpl", "Hello {{user}}:[{{#each nums}}{{this}}{{#unless @last}},{{/unless}}{{/each}}]").unwrap();
    let out = reg.render("tpl", &Data { user: "Mires".into(), nums: vec![10, 20, 30] }).unwrap();
    assert_eq!(out, "Hello Mires:[10,20,30]");
}
