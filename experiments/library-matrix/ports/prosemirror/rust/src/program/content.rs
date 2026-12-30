use std::rc::Rc;

use super::random::Mulberry32;
use crate::model::{attrs, Attrs, Fragment, Json, Mark, Node, NodeTypeId, Result, Schema};

const LETTERS: [char; 30] = [
    'e', 't', 'a', 'o', 'i', 'n', 's', 'h', 'r', 'd', 'l', 'u', 'c', 'm', 'f', 'w', 'y', 'p', 'v',
    'b', 'g', 'k', 'j', 'q', 'x', 'z', 'é', 'ß', 'я', '語',
];
const ASTRAL: [char; 4] = ['😀', '🎉', '𝒳', '🦀'];

/// The node types that the program uses.
pub struct Types {
    pub paragraph: NodeTypeId,
    pub blockquote: NodeTypeId,
    pub horizontal_rule: NodeTypeId,
    pub heading: NodeTypeId,
    pub code_block: NodeTypeId,
    pub image: NodeTypeId,
    pub hard_break: NodeTypeId,
    pub ordered_list: NodeTypeId,
    pub bullet_list: NodeTypeId,
    pub list_item: NodeTypeId,
    pub table: NodeTypeId,
    pub table_row: NodeTypeId,
    pub table_cell: NodeTypeId,
}

impl Types {
    fn new(schema: &Schema) -> Result<Self> {
        Ok(Types {
            paragraph: schema.type_named("paragraph")?,
            blockquote: schema.type_named("blockquote")?,
            horizontal_rule: schema.type_named("horizontal_rule")?,
            heading: schema.type_named("heading")?,
            code_block: schema.type_named("code_block")?,
            image: schema.type_named("image")?,
            hard_break: schema.type_named("hard_break")?,
            ordered_list: schema.type_named("ordered_list")?,
            bullet_list: schema.type_named("bullet_list")?,
            list_item: schema.type_named("list_item")?,
            table: schema.type_named("table")?,
            table_row: schema.type_named("table_row")?,
            table_cell: schema.type_named("table_cell")?,
        })
    }
}

/// Makes the random content of the program: `random` shapes it and `letters` fills in the text.
pub struct Content {
    pub schema: Rc<Schema>,
    pub types: Types,
    pub random: Mulberry32,
    letters: Mulberry32,
}

pub fn level(level: u32) -> Attrs {
    attrs([("level", Json::Number(level as i32))])
}

pub fn order(order: u32) -> Attrs {
    attrs([("order", Json::Number(order as i32))])
}

impl Content {
    pub fn new(schema: Rc<Schema>, seed: i32, salt: i32) -> Result<Self> {
        Ok(Content {
            types: Types::new(&schema)?,
            schema,
            random: Mulberry32(seed as u32),
            letters: Mulberry32(seed.wrapping_add(salt) as u32),
        })
    }

    pub fn write(&mut self, count: u32, lines: bool) -> String {
        let mut text = String::new();
        for i in 0..count {
            text.push(if i % 6 == 5 {
                if lines && i % 4 == 1 {
                    '\n'
                } else {
                    ' '
                }
            } else if (i + count) % 17 == 3 {
                ASTRAL[self.letters.below(ASTRAL.len() as u32) as usize]
            } else {
                LETTERS[self.letters.below(LETTERS.len() as u32) as usize]
            });
        }
        text
    }

    /// The mark of a type, with the given attributes.
    pub fn mark(&self, name: &str, attrs: Option<&Attrs>) -> Result<Mark> {
        let ty = self
            .schema
            .mark_type(name)
            .expect("the type is in the schema");
        ty.create(attrs)
    }

    pub fn link(&self, n: u32) -> Result<Mark> {
        let href = Json::string(&format!("/{}", n % 7));
        self.mark("link", Some(&attrs([("href", href)])))
    }

    pub fn comment(&self, n: u32) -> Result<Mark> {
        let id = Json::Number((n % 5) as i32);
        self.mark("comment", Some(&attrs([("id", id)])))
    }

    fn some_marks(&self, n: u32) -> Result<Vec<Mark>> {
        Ok(match n {
            0 => vec![self.mark("em", None)?],
            1 => vec![self.mark("strong", None)?],
            2 => vec![self.mark("strong", None)?, self.link(n)?],
            3 => vec![self.link(n)?],
            4 => vec![self.mark("code", None)?],
            5 => vec![self.comment(1)?, self.comment(2)?],
            _ => Vec::new(),
        })
    }

    /// A node without content or marks.
    pub fn leaf(&self, ty: NodeTypeId, attrs: Option<&Attrs>) -> Result<Node> {
        self.schema.create(ty, attrs, Fragment::default(), &[])
    }

    pub fn random_image(&mut self) -> Result<Node> {
        let src = Json::string(&format!("/{}", self.random.below(9)));
        let alt = if self.random.below(2) == 1 {
            Json::string(&self.write(4, false))
        } else {
            Json::Null
        };
        self.leaf(self.types.image, Some(&attrs([("src", src), ("alt", alt)])))
    }

    fn random_inline(&mut self) -> Result<Node> {
        match self.random.below(12) {
            0 => self.random_image(),
            1 => self.leaf(self.types.hard_break, None),
            _ => {
                let length = 2 + self.random.below(24);
                let text = self.write(length, false);
                let marks = self.random.below(16);
                self.schema.text(text, &self.some_marks(marks)?)
            }
        }
    }

    fn random_paragraph(&mut self) -> Result<Node> {
        let count = 1 + self.random.below(4);
        let content = self.list(count, Self::random_inline)?;
        self.schema.node(self.types.paragraph, None, content)
    }

    fn random_list_item(&mut self, depth: u32) -> Result<Node> {
        let mut content = vec![self.random_paragraph()?];
        if self.random.below(4) == 0 {
            content.push(self.random_block(depth + 1)?);
        }
        self.schema.node(self.types.list_item, None, content)
    }

    fn random_table_row(&mut self) -> Result<Node> {
        let cells = self.list(2, |content| {
            let paragraph = content.random_paragraph()?;
            content
                .schema
                .node(content.types.table_cell, None, vec![paragraph])
        })?;
        self.schema.node(self.types.table_row, None, cells)
    }

    fn random_block(&mut self, depth: u32) -> Result<Node> {
        let types = &self.types;
        match self.random.below(if depth < 2 { 12 } else { 6 }) {
            0..=3 => self.random_paragraph(),
            4 => {
                let ty = types.heading;
                let attrs = level(1 + self.random.below(3));
                let length = 3 + self.random.below(12);
                let text = self.write(length, false);
                self.schema
                    .node(ty, Some(&attrs), vec![self.schema.text(text, &[])?])
            }
            5 => {
                let ty = types.code_block;
                let length = 8 + self.random.below(30);
                let text = self.write(length, true);
                self.schema
                    .node(ty, None, vec![self.schema.text(text, &[])?])
            }
            6 => self.schema.node(types.horizontal_rule, None, Vec::new()),
            7 => {
                let ty = types.blockquote;
                let count = 1 + self.random.below(2);
                let blocks = self.list(count, |content| content.random_block(depth + 1))?;
                self.schema.node(ty, None, blocks)
            }
            8 | 9 => {
                let ty = types.bullet_list;
                let count = 1 + self.random.below(4);
                let items = self.list(count, |content| content.random_list_item(depth))?;
                self.schema.node(ty, None, items)
            }
            10 => {
                let ty = types.ordered_list;
                let attrs = order(1 + self.random.below(9));
                let count = 1 + self.random.below(4);
                let items = self.list(count, |content| content.random_list_item(depth))?;
                self.schema.node(ty, Some(&attrs), items)
            }
            _ => {
                let ty = types.table;
                let count = 1 + self.random.below(2);
                let rows = self.list(count, Self::random_table_row)?;
                self.schema.node(ty, None, rows)
            }
        }
    }

    fn list(
        &mut self,
        count: u32,
        mut make: impl FnMut(&mut Self) -> Result<Node>,
    ) -> Result<Vec<Node>> {
        (0..count).map(|_| make(self)).collect()
    }

    pub fn document(&mut self, blocks: u32) -> Result<Node> {
        let ty = self.schema.top_type();
        if blocks == 0 {
            let filled = self.schema.create_and_fill(ty, None, Fragment::default())?;
            return Ok(filled.expect("the document can be filled"));
        }
        let blocks = self.list(blocks, |content| content.random_block(0))?;
        self.schema.node(ty, None, blocks)
    }
}
