use crate::model::{AttributeSpec, Json, MarkSpec, NodeSpec};

fn number(name: &'static str, default: Option<i32>) -> AttributeSpec {
    AttributeSpec {
        name,
        default: default.map(Json::Number),
        validate: Some("number"),
    }
}

fn required_string(name: &'static str) -> AttributeSpec {
    AttributeSpec {
        name,
        default: None,
        validate: Some("string"),
    }
}

fn optional_string(name: &'static str) -> AttributeSpec {
    AttributeSpec {
        name,
        default: Some(Json::Null),
        validate: Some("string|null"),
    }
}

/// A type of node in the group `block`.
fn block(name: &'static str, content: &'static str) -> NodeSpec {
    NodeSpec {
        name,
        content,
        group: "block",
        ..NodeSpec::default()
    }
}

fn inline(name: &'static str) -> NodeSpec {
    NodeSpec {
        name,
        inline: true,
        group: "inline",
        ..NodeSpec::default()
    }
}

pub fn nodes() -> Vec<NodeSpec> {
    vec![
        NodeSpec {
            name: "doc",
            content: "block+",
            attrs: vec![number("version", Some(0))],
            ..NodeSpec::default()
        },
        block("paragraph", "inline*"),
        NodeSpec {
            defining: true,
            ..block("blockquote", "block+")
        },
        block("horizontal_rule", ""),
        NodeSpec {
            attrs: vec![number("level", Some(1))],
            defining: true,
            ..block("heading", "(text | image)*")
        },
        NodeSpec {
            marks: Some(""),
            code: true,
            defining: true,
            ..block("code_block", "text*")
        },
        NodeSpec {
            name: "text",
            group: "inline",
            ..NodeSpec::default()
        },
        NodeSpec {
            attrs: vec![required_string("src"), optional_string("alt")],
            ..inline("image")
        },
        NodeSpec {
            linebreak_replacement: true,
            ..inline("hard_break")
        },
        NodeSpec {
            attrs: vec![number("order", Some(1))],
            ..block("ordered_list", "list_item+")
        },
        block("bullet_list", "list_item+"),
        NodeSpec {
            name: "list_item",
            content: "paragraph block*",
            defining: true,
            ..NodeSpec::default()
        },
        NodeSpec {
            isolating: true,
            ..block("table", "table_row+")
        },
        NodeSpec {
            name: "table_row",
            content: "table_cell{2,3}",
            ..NodeSpec::default()
        },
        NodeSpec {
            name: "table_cell",
            content: "block+",
            isolating: true,
            ..NodeSpec::default()
        },
    ]
}

pub fn marks() -> Vec<MarkSpec> {
    let format = |name| MarkSpec {
        name,
        group: "format",
        ..MarkSpec::default()
    };
    vec![
        MarkSpec {
            name: "link",
            attrs: vec![required_string("href"), optional_string("title")],
            non_inclusive: true,
            ..MarkSpec::default()
        },
        format("em"),
        format("strong"),
        MarkSpec {
            name: "code",
            excludes: Some("code format"),
            ..MarkSpec::default()
        },
        MarkSpec {
            name: "comment",
            attrs: vec![number("id", None)],
            excludes: Some(""),
            non_inclusive: true,
            ..MarkSpec::default()
        },
    ]
}
