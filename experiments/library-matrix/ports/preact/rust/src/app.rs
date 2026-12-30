use std::rc::Rc;

use crate::component::{Create, Function};
use crate::hooks::{use_memo, use_reducer, use_state};
use crate::shared::Shared;
use crate::store::{reduce, Row, Table};
use crate::table::{RowProps, StatsProps, ToolbarProps, GROUPS, ROW, STATS, TOOLBAR};
use crate::vnode::{class, h, Child, Key, Text};
use crate::widgets::{BranchProps, FormProps, Fuse, BOUNDARY, BRANCH, FORM, FUSE, THEME};

pub struct AppProps {
    pub size: usize,
    pub depth: i32,
    pub breadth: u32,
    pub hint: Text,
}

pub static APP: Function<AppProps> = Function(
    |AppProps {
         size,
         depth,
         breadth,
         hint,
     }| {
        let (theme, set_theme) = use_state("light");
        let (table, dispatch) = use_reducer(reduce, Shared::new(Table::default()));
        let Table { rows, selected } = &*table;
        let toggle_theme: Rc<dyn Fn()> = use_memo(
            || {
                Rc::new(move || {
                    set_theme.update(|theme| if *theme == "light" { "dark" } else { "light" })
                })
            },
            [],
        );
        let toolbar = use_memo(
            || {
                TOOLBAR.with(ToolbarProps {
                    size: *size,
                    dispatch: dispatch.clone(),
                    toggle_theme,
                })
            },
            [(*size as i32).into()],
        );
        let row = |item: &Shared<Row>| {
            let props = RowProps {
                item: item.clone(),
                selected: item.id == *selected,
                dispatch: dispatch.clone(),
            };
            ROW.keyed(Key::Id(item.id), props)
        };
        let fuses = [Fuse::Render, Fuse::Layout, Fuse::Effect];
        Ok(THEME.provider(
            theme,
            [h(
                "div",
                [class("container")],
                [
                    toolbar,
                    h(
                        "p",
                        [],
                        STATS.with(StatsProps {
                            count: rows.len(),
                            selected: *selected,
                        }),
                    ),
                    h(
                        "table",
                        [class("table table-hover table-striped test-data")],
                        h("tbody", [], rows.iter().map(row).collect::<Vec<Child>>()),
                    ),
                    h(
                        "ul",
                        [class("tree")],
                        BRANCH.with(BranchProps {
                            path: "0".into(),
                            depth: *depth,
                            breadth: *breadth,
                        }),
                    ),
                    FORM.with(FormProps { hint: hint.clone() }),
                    GROUPS.with(()),
                    fuses
                        .map(|kind| BOUNDARY.keyed(Key::Name(kind.name()), FUSE.with(kind)))
                        .into(),
                ],
            )],
        ))
    },
);
