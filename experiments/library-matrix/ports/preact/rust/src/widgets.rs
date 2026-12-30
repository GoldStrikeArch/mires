//! The stateful tree, the form and the error boundaries.

use std::rc::Rc;

use mires::js_bindings;
use mires_web::Node;

use crate::component::{Class, Create, Function, This};
use crate::context::Context;
use crate::hooks::{
    use_context, use_effect, use_layout_effect, use_memo, use_node_ref, use_reducer, use_state,
};
use crate::journal::record;
use crate::vnode::{
    class, fragment, h, on, prop, Attribute, Child, Cleanup, Done, Error, Handler, Key, Ref,
    Render, Text, Value,
};

js_bindings! {
    #[js(set = "title")]
    fn set_title(node: Node, title: &str);
}

pub static THEME: Context<&'static str> = Context {
    id: "theme",
    default: "light",
};

fn style<const N: usize>(styles: [(&'static str, Option<Text>); N]) -> Value {
    Value::Style(Rc::new(styles))
}

fn on_cleanup(entry: String) -> Option<Cleanup> {
    Some(Box::new(move || {
        record(entry);
        Ok(())
    }))
}

pub struct BranchProps {
    pub path: Text,
    pub depth: i32,
    pub breadth: u32,
}

pub static BRANCH: Function<BranchProps> = Function(render_branch);

fn render_branch(
    BranchProps {
        path,
        depth,
        breadth,
    }: &BranchProps,
) -> Render {
    let (depth, breadth) = (*depth, *breadth);
    let theme = use_context(&THEME);
    let (open, set_open) = use_state(depth > 1);
    let (count, add) = use_reducer(|count: &i32, step: i32| count + step, 0);
    let button = use_node_ref();
    let label: Text = use_memo(
        || format!("{}/{count}", &**path).into(),
        [path.into(), count.into()],
    );
    let bump: Handler = use_memo(
        || {
            Rc::new(move |_| {
                add(1);
                add(depth);
            })
        },
        [depth.into()],
    );
    use_layout_effect(
        {
            let path = path.clone();
            move || {
                record(format!("{} {}", if open { "open" } else { "shut" }, &*path));
                Ok(on_cleanup(format!("toggle {}", &*path)))
            }
        },
        [path.into(), open.into()],
    );
    use_effect(
        {
            let (label, button) = (label.clone(), button.clone());
            move || {
                if let Some(button) = button.get() {
                    set_title(button.0, &label);
                }
                record(format!("count {}", &*label));
                Ok(on_cleanup(format!("leave {}", &*label)))
            }
        },
        [(&label).into()],
    );
    let children: Vec<_> = if open && depth > 0 {
        let child = |index| BranchProps {
            path: format!("{}.{index}", &**path).into(),
            depth: depth - 1,
            breadth,
        };
        (0..breadth)
            .map(|index| BRANCH.keyed(Key::Id(index), child(index)))
            .collect()
    } else {
        Vec::new()
    };
    let styles = style([
        ("paddingLeft", Some(format!("{}px", depth * 8).into())),
        ("--level", Some(depth.to_string().into())),
        ("color", open.then(|| "green".into())),
    ]);
    Ok(h(
        "li",
        [class(theme), prop("style", styles)],
        [
            h(
                "button",
                [
                    prop("type", "button"),
                    class("bump"),
                    Attribute::Ref(Ref::Object(button)),
                    prop("onClick", Value::Handler(bump)),
                ],
                label,
            ),
            h(
                "a",
                [
                    class("toggle"),
                    prop("aria-expanded", open),
                    on("onClick", move |_| set_open.update(|open| !open)),
                ],
                if open { "-" } else { "+" },
            ),
            if children.is_empty() {
                Child::Empty
            } else {
                h("ul", [], children)
            },
        ],
    ))
}

#[derive(Clone)]
pub struct FormState {
    text: Text,
    checked: bool,
    edits: i32,
}

pub struct FormProps {
    pub hint: Text,
}

pub static FORM: Class<FormProps, FormState> = Class {
    did_mount: Some(|| record("form mounted")),
    did_update: Some(|(old_props, old), (props, state)| {
        record(format!(
            "form {} {} > {} {}",
            &*old_props.hint, old.edits, &*props.hint, state.edits
        ));
    }),
    will_unmount: Some(|| record("form unmounted")),
    ..Class::new(
        |_| FormState {
            text: "".into(),
            checked: false,
            edits: 0,
        },
        render_form,
    )
};

fn render_form(this: &This<FormProps, FormState>, props: &FormProps, state: &FormState) -> Render {
    let FormState {
        text,
        checked,
        edits,
    } = state.clone();
    let input = this.clone();
    let check = this.clone();
    let label = this.clone();
    let force = (!checked).then(|| -> Value {
        Value::Handler(Rc::new(move |_| label.force_update(|| record("forced"))))
    });
    let label_style = if checked {
        "color: red".into()
    } else {
        style([
            ("color", Some("blue".into())),
            ("fontWeight", Some("bold".into())),
        ])
    };
    Ok(fragment(
        None,
        [
            h(
                "input",
                [
                    prop("id", "text"),
                    prop("type", "text"),
                    prop("placeholder", props.hint.clone()),
                    prop("value", text.clone()),
                    on("onInput", move |event| {
                        let text = format!("{}!", event.target_value());
                        input.set_state(|state| FormState {
                            text: text.into(),
                            ..state.clone()
                        });
                        input.set_state(|state| FormState {
                            edits: state.edits + 1,
                            ..state.clone()
                        });
                    }),
                ],
                (),
            ),
            h(
                "input",
                [
                    prop("id", "check"),
                    prop("type", "checkbox"),
                    prop("checked", checked),
                    on("onChange", move |_| {
                        let toggle = |state: &FormState| FormState {
                            checked: !state.checked,
                            ..state.clone()
                        };
                        check.set_state_then(toggle, || record("checked"));
                    }),
                ],
                (),
            ),
            h(
                "label",
                [
                    prop("id", "force"),
                    prop("tabIndex", edits),
                    prop("style", label_style),
                    prop("onClick", force),
                ],
                text,
            ),
            if checked {
                h(
                    "svg",
                    [class("mark"), prop("viewBox", "0 0 8 8")],
                    h("path", [prop("d", "M1 4l2 2 4-4")], ()),
                )
            } else {
                Child::Empty
            },
        ],
    ))
}

pub static BOUNDARY: Class<Child, Option<Error>> = Class {
    state_from_error: Some(|_, error| Some(error.clone())),
    did_catch: Some(|error| record(format!("caught {}", error.0))),
    ..Class::new(
        |_| None,
        |this, children, error| {
            let Some(error) = error else {
                return Ok(children.clone());
            };
            let this = this.clone();
            let retry = on("onClick", move |_| this.set_state(|_| None));
            Ok(h(
                "p",
                [prop("role", "alert")],
                [
                    Child::from(Text::Shared(error.0.clone())),
                    h(
                        "button",
                        [prop("type", "button"), class("retry"), retry],
                        "retry",
                    ),
                ],
            ))
        },
    )
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Fuse {
    Render,
    Layout,
    Effect,
}

impl Fuse {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Render => "render",
            Self::Layout => "layout",
            Self::Effect => "effect",
        }
    }

    fn blow(self, at: Self, heat: i32) -> Done {
        if at == self && heat == 2 {
            return Err(Error(format!("{} fuse", self.name()).into()));
        }
        Ok(())
    }
}

pub static FUSE: Function<Fuse> = Function(|&kind| {
    let (heat, set_heat) = use_state(0);
    kind.blow(Fuse::Render, heat)?;
    use_layout_effect(
        move || kind.blow(Fuse::Layout, heat).map(|()| None),
        [heat.into()],
    );
    use_effect(
        move || kind.blow(Fuse::Effect, heat).map(|()| None),
        [heat.into()],
    );
    Ok(h(
        "button",
        [
            prop("type", "button"),
            class("fuse"),
            on("onClick", move |_| set_heat.update(|heat| heat + 1)),
        ],
        format!("{} {heat}", kind.name()),
    ))
});
