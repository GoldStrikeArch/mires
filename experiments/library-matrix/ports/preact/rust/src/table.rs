//! The table's components.

use std::rc::Rc;

use crate::component::{Class, Create, Function};
use crate::hooks::{use_state, Dispatch};
use crate::journal::record;
use crate::shared::Shared;
use crate::store::{sample, Action, Row};
use crate::vnode::{class, fragment, h, on, prop, Attribute, Child, Cleanup, Key, Ref, Render};

pub struct ButtonProps {
    id: &'static str,
    press: Rc<dyn Fn()>,
}

static BUTTON: Function<ButtonProps> = Function(|ButtonProps { id, press }| {
    let press = press.clone();
    Ok(h(
        "button",
        [
            prop("type", "button"),
            class("btn"),
            prop("id", *id),
            on("onClick", move |_| press()),
        ],
        *id,
    ))
});

pub struct ToolbarProps {
    pub size: usize,
    pub dispatch: Dispatch<Action>,
    pub toggle_theme: Rc<dyn Fn()>,
}

pub static TOOLBAR: Function<ToolbarProps> = Function(
    |ToolbarProps {
         size,
         dispatch,
         toggle_theme,
     }| {
        let commands = [
            ("create", Action::Create(*size)),
            ("append", Action::Append(*size)),
            ("update", Action::Update),
            ("edit", Action::Edit),
            ("shuffle", Action::Shuffle),
            ("swap", Action::Swap),
            ("insert", Action::Insert),
            ("drop", Action::Drop),
            ("reverse", Action::Reverse),
            ("clear", Action::Clear),
        ];
        let button = |(id, action)| {
            let dispatch = dispatch.clone();
            BUTTON.keyed(
                Key::Name(id),
                ButtonProps {
                    id,
                    press: Rc::new(move || dispatch(action)),
                },
            )
        };
        Ok(h(
            "div",
            [class("toolbar")],
            [
                commands.map(button).into(),
                BUTTON.with(ButtonProps {
                    id: "theme",
                    press: toggle_theme.clone(),
                }),
            ],
        ))
    },
);

pub struct RowProps {
    pub item: Shared<Row>,
    pub selected: bool,
    pub dispatch: Dispatch<Action>,
}

pub static ROW: Class<RowProps, ()> = Class {
    should_update: Some(|(current, ()), (next, ())| {
        next.item != current.item || next.selected != current.selected
    }),
    ..Class::new(
        |_| (),
        |_,
         RowProps {
             item,
             selected,
             dispatch,
         },
         ()| {
            let id = item.id;
            let click = |action| {
                let dispatch = dispatch.clone();
                on("onClick", move |_| dispatch(action))
            };
            Ok(h(
                "tr",
                [class(if *selected { "danger" } else { "" })],
                [
                    h("td", [class("col-md-1")], id.to_string()),
                    h(
                        "td",
                        [class("col-md-4")],
                        h("a", [click(Action::Select(id))], item.label.clone()),
                    ),
                    h(
                        "td",
                        [class("col-md-1")],
                        h(
                            "a",
                            [click(Action::Remove(id))],
                            h(
                                "span",
                                [
                                    class("glyphicon glyphicon-remove"),
                                    prop("aria-hidden", "true"),
                                ],
                                (),
                            ),
                        ),
                    ),
                    h("td", [class("col-md-6")], ()),
                ],
            ))
        },
    )
};

pub struct StatsProps {
    pub count: usize,
    pub selected: u32,
}

/// An array with keys, text, holes and an unkeyed nested list whose element types change.
pub static STATS: Function<StatsProps> = Function(|&StatsProps { count, selected }| {
    let title = (selected % 2 == 0).then_some("even");
    let digits = (count + selected as usize).to_string();
    let digit = |digit: char| {
        let tag = if digit.to_digit(10).is_some_and(|digit| digit % 2 == 0) {
            "u"
        } else {
            "s"
        };
        h(tag, [], digit.to_string())
    };
    Ok([
        h("b", [Attribute::Key(Key::Name("count"))], count.to_string()),
        " rows".into(),
        if selected == 0 {
            Child::Empty
        } else {
            h(
                "i",
                [Attribute::Key(Key::Name("selected")), prop("title", title)],
                ["row ".into(), selected.to_string().into()],
            )
        },
        Child::Empty,
        digits.chars().map(digit).collect::<Vec<_>>().into(),
    ]
    .into())
});

const ALL_GROUPS: [u32; 7] = [0, 1, 2, 3, 4, 5, 6];

static GHOST: Function<()> = Function(|()| Ok(Child::Empty));

thread_local! {
    static TRACE: Ref = Ref::Callback(Rc::new(|list| {
        record(if list.is_some() { "list attached" } else { "list detached" });
        None
    }));
}

/// Keyed fragments of zero to three nodes, sampled and reordered by a click.
pub static GROUPS: Function<()> = Function(|()| {
    let (order, set_order) = use_state(Shared::new(ALL_GROUPS.to_vec()));
    let length = order.len();
    let rule = Ref::Callback(Rc::new(move |_| {
        record(format!("rule after {length}"));
        Some(Box::new(move || {
            record(format!("no rule after {length}"));
            Ok(())
        }) as Cleanup)
    }));
    let mix = move |_| set_order.update(|_| Shared::new(sample(&ALL_GROUPS, 2)));
    let group = |group: &u32| {
        fragment(
            Some(Key::Id(*group)),
            [
                if group % 4 == 1 {
                    GHOST.with(())
                } else {
                    h("dt", [], format!("term {group}"))
                },
                if group % 3 == 0 {
                    Child::Empty
                } else {
                    h("dd", [], format!("text {group}"))
                },
                if group % 2 == 0 {
                    format!("({group})").into()
                } else {
                    Child::Empty
                },
            ],
        )
    };
    render_list(rule, mix, order.iter().map(group).collect())
});

fn render_list(rule: Ref, mix: impl Fn(mires_web::Event) + 'static, groups: Vec<Child>) -> Render {
    Ok(h(
        "dl",
        [Attribute::Ref(TRACE.with(Clone::clone))],
        [
            h(
                "button",
                [
                    prop("type", "button"),
                    prop("id", "mix"),
                    on("onClick", mix),
                ],
                "mix",
            ),
            groups.into(),
            h("hr", [Attribute::Ref(rule)], ()),
        ],
    ))
}
