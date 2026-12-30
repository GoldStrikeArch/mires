//! SGR.

use super::handler::InputHandler;
use crate::buffer::attributes::{bg, color, fg, Attributes, UnderlineStyle};
use crate::parser::params::Params;

const DEFAULT_MASK: u32 = !(color::MODE_MASK | color::RGB_MASK);
const PALETTE_KEEP: u32 = !(color::MODE_MASK | color::PALETTE_MASK);

fn palette16(word: u32, index: i32) -> u32 {
    (word & PALETTE_KEEP) | color::MODE_P16 | index as u32
}

/// `mode` is 2 for truecolor and 5 for the palette; anything else leaves the colour alone.
fn update_color(word: u32, mode: i32, [c1, c2, c3]: [i32; 3]) -> u32 {
    let byte = |value: i32| value as u32 & 0xff;
    match mode {
        2 => {
            ((word | color::MODE_RGB) & !color::RGB_MASK)
                | byte(c1) << 16
                | byte(c2) << 8
                | byte(c3)
        }
        5 => (word & PALETTE_KEEP) | color::MODE_P256 | byte(c1),
        _ => word,
    }
}

/// Reads a colour from `38`, `48` or `58` on, in semicolon or colon form, and returns how many
/// further parameters it took. The colours sit at 3 to 5; position 2 is the colour space, which
/// only the colon form can have.
fn extract_color(params: &Params, position: usize, attributes: &mut Attributes) -> usize {
    const LENGTH: usize = 6;
    // One longer, since a sub-parameter can land just past the end.
    let mut accu = [0, 0, -1, 0, 0, 0, 0];
    let mut color_space = 0;
    let mut advance = 0;
    loop {
        accu[advance + color_space] = params.get(position + advance);
        let sub_params = params.sub_params(position + advance);
        if !sub_params.is_empty() {
            for (i, &value) in sub_params.iter().enumerate() {
                if i > 0 && i + advance + 1 + color_space >= LENGTH {
                    break;
                }
                if accu[1] == 5 {
                    color_space = 1;
                }
                accu[advance + i + 1 + color_space] = value;
            }
            break;
        }
        if (accu[1] == 5 && advance + color_space >= 2)
            || (accu[1] == 2 && advance + color_space >= 5)
        {
            break;
        }
        if accu[1] != 0 {
            color_space = 1;
        }
        advance += 1;
        if advance + position >= params.len() || advance + color_space >= LENGTH {
            break;
        }
    }
    let channels = [accu[3], accu[4], accu[5]].map(|value| if value == -1 { 0 } else { value });
    match accu[0] {
        38 => attributes.fg = update_color(attributes.fg, accu[1], channels),
        48 => attributes.bg = update_color(attributes.bg, accu[1], channels),
        58 => {
            let color = update_color(attributes.extended.underline_color(), accu[1], channels);
            attributes.extended.set_underline_color(color);
        }
        _ => {}
    }
    advance
}

fn underline(style: UnderlineStyle, attributes: &mut Attributes) {
    attributes.extended.set_underline_style(style);
    if style == UnderlineStyle::None {
        attributes.fg &= !fg::UNDERLINE;
    } else {
        attributes.fg |= fg::UNDERLINE;
    }
    attributes.update_extended();
}

fn reset(attributes: &mut Attributes) {
    attributes.fg = 0;
    attributes.bg = 0;
    attributes
        .extended
        .set_underline_style(UnderlineStyle::None);
    attributes.extended.set_underline_color(0);
    attributes.update_extended();
}

fn style_of(sub_param: Option<&i32>) -> UnderlineStyle {
    match sub_param {
        Some(0) => UnderlineStyle::None,
        Some(2) => UnderlineStyle::Double,
        Some(3) => UnderlineStyle::Curly,
        Some(4) => UnderlineStyle::Dotted,
        Some(5) => UnderlineStyle::Dashed,
        _ => UnderlineStyle::Single,
    }
}

impl InputHandler {
    pub fn char_attributes(&mut self, params: &Params) -> bool {
        let attributes = &mut self.attributes;
        if params.len() == 1 && params.get(0) == 0 {
            reset(attributes);
            return true;
        }
        let mut i = 0;
        while i < params.len() {
            match params.get(i) {
                p @ 30..=37 => attributes.fg = palette16(attributes.fg, p - 30),
                p @ 40..=47 => attributes.bg = palette16(attributes.bg, p - 40),
                p @ 90..=97 => attributes.fg = palette16(attributes.fg, (p - 90) | 8),
                p @ 100..=107 => attributes.bg = palette16(attributes.bg, (p - 100) | 8),
                0 => reset(attributes),
                1 => attributes.fg |= fg::BOLD,
                2 => attributes.bg |= bg::DIM,
                3 => attributes.bg |= bg::ITALIC,
                4 => underline(style_of(params.sub_params(i).first()), attributes),
                5 => attributes.fg |= fg::BLINK,
                7 => attributes.fg |= fg::INVERSE,
                8 => attributes.fg |= fg::INVISIBLE,
                9 => attributes.fg |= fg::STRIKETHROUGH,
                21 => underline(UnderlineStyle::Double, attributes),
                22 => {
                    attributes.fg &= !fg::BOLD;
                    attributes.bg &= !bg::DIM;
                }
                23 => attributes.bg &= !bg::ITALIC,
                24 => underline(UnderlineStyle::None, attributes),
                25 => attributes.fg &= !fg::BLINK,
                27 => attributes.fg &= !fg::INVERSE,
                28 => attributes.fg &= !fg::INVISIBLE,
                29 => attributes.fg &= !fg::STRIKETHROUGH,
                39 => attributes.fg &= DEFAULT_MASK,
                49 => attributes.bg &= DEFAULT_MASK,
                38 | 48 | 58 => i += extract_color(params, i, attributes),
                53 => attributes.bg |= bg::OVERLINE,
                55 => attributes.bg &= !bg::OVERLINE,
                59 => {
                    attributes.extended.set_underline_color(u32::MAX);
                    attributes.update_extended();
                }
                _ => {}
            }
            i += 1;
        }
        true
    }
}
