use minijinja::{context, Environment};

#[test]
fn minijinja_render_template() {
    let mut env = Environment::new();
    env.add_template("hello", "Hello {{ name }}! Items: {% for x in items %}{{ x }}{% if not loop.last %}, {% endif %}{% endfor %}").unwrap();
    let tmpl = env.get_template("hello").unwrap();
    let out = tmpl.render(context!(name => "Mires", items => vec![1, 2, 3])).unwrap();
    assert_eq!(out, "Hello Mires! Items: 1, 2, 3");
}
