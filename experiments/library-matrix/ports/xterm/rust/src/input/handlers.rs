//! Which sequence runs which handler.

use super::charsets::Charset;
use super::handler::InputHandler;
use crate::parser::escape::EscapeSequenceParser;

/// Final bytes of the known character sets.
const CHARSET_FINALS: &str = "0AB4C5RQKYE6ZH7=";

/// Intermediates that designate a character set, with the slot they designate it to.
const CHARSET_SLOTS: [(char, usize); 6] =
    [('(', 0), (')', 1), ('*', 2), ('+', 3), ('-', 1), ('.', 2)];

pub fn register(parser: &mut EscapeSequenceParser) {
    register_csi(parser);
    register_execute(parser);
    register_esc(parser);

    parser.on_osc(0, |terminal, data| {
        terminal.set_title(data) && terminal.set_icon_name(data)
    });
    parser.on_osc(1, InputHandler::set_icon_name);
    parser.on_osc(2, InputHandler::set_title);
    parser.on_osc(8, InputHandler::set_hyperlink);
    parser.on_dcs("$q", |terminal, data, _| {
        terminal.request_status_string(data)
    });
}

fn register_csi(parser: &mut EscapeSequenceParser) {
    parser.on_csi("@", InputHandler::insert_chars);
    parser.on_csi(" @", InputHandler::scroll_left);
    parser.on_csi("A", InputHandler::cursor_up);
    parser.on_csi(" A", InputHandler::scroll_right);
    parser.on_csi("B", InputHandler::cursor_down);
    parser.on_csi("C", InputHandler::cursor_forward);
    parser.on_csi("D", InputHandler::cursor_backward);
    parser.on_csi("E", InputHandler::cursor_next_line);
    parser.on_csi("F", InputHandler::cursor_preceding_line);
    parser.on_csi("G", InputHandler::cursor_char_absolute);
    parser.on_csi("H", InputHandler::cursor_position);
    parser.on_csi("I", InputHandler::cursor_forward_tab);
    parser.on_csi("J", |terminal, params| {
        terminal.erase_in_display(params, false)
    });
    parser.on_csi("?J", |terminal, params| {
        terminal.erase_in_display(params, true)
    });
    parser.on_csi("K", |terminal, params| {
        terminal.erase_in_line(params, false)
    });
    parser.on_csi("?K", |terminal, params| {
        terminal.erase_in_line(params, true)
    });
    parser.on_csi("L", InputHandler::insert_lines);
    parser.on_csi("M", InputHandler::delete_lines);
    parser.on_csi("P", InputHandler::delete_chars);
    parser.on_csi("S", InputHandler::scroll_up);
    parser.on_csi("T", InputHandler::scroll_down);
    parser.on_csi("X", InputHandler::erase_chars);
    parser.on_csi("Z", InputHandler::cursor_backward_tab);
    parser.on_csi("`", InputHandler::cursor_char_absolute);
    parser.on_csi("a", InputHandler::cursor_forward);
    parser.on_csi("b", InputHandler::repeat_preceding_character);
    parser.on_csi("c", InputHandler::device_attributes_primary);
    parser.on_csi(">c", InputHandler::device_attributes_secondary);
    parser.on_csi("d", InputHandler::line_position_absolute);
    parser.on_csi("e", InputHandler::vertical_position_relative);
    parser.on_csi("f", InputHandler::cursor_position);
    parser.on_csi("g", InputHandler::tab_clear);
    parser.on_csi("h", |terminal, params| terminal.change_mode(params, true));
    parser.on_csi("?h", |terminal, params| {
        terminal.change_mode_private(params, true)
    });
    parser.on_csi("l", |terminal, params| terminal.change_mode(params, false));
    parser.on_csi("?l", |terminal, params| {
        terminal.change_mode_private(params, false)
    });
    parser.on_csi("m", InputHandler::char_attributes);
    parser.on_csi("n", InputHandler::device_status);
    parser.on_csi("?n", InputHandler::device_status_private);
    parser.on_csi("!p", |terminal, _| terminal.soft_reset());
    parser.on_csi(" q", InputHandler::set_cursor_style);
    parser.on_csi("r", InputHandler::set_scroll_region);
    parser.on_csi("s", |terminal, _| {
        terminal.save_cursor();
        true
    });
    parser.on_csi("u", |terminal, _| {
        terminal.restore_cursor();
        true
    });
    parser.on_csi("'}", InputHandler::insert_columns);
    parser.on_csi("'~", InputHandler::delete_columns);
    parser.on_csi("\"q", InputHandler::select_protected);
    parser.on_csi("$p", InputHandler::request_mode);
    parser.on_csi("?$p", InputHandler::request_mode_private);
}

fn register_execute(parser: &mut EscapeSequenceParser) {
    for line_feed in [b'\n', 0x0b, 0x0c] {
        parser.on_execute(line_feed, InputHandler::line_feed);
    }
    parser.on_execute(b'\r', InputHandler::carriage_return);
    parser.on_execute(0x08, InputHandler::backspace);
    parser.on_execute(b'\t', InputHandler::tab);
    parser.on_execute(0x0e, |terminal| terminal.charsets.set_level(1));
    parser.on_execute(0x0f, |terminal| terminal.charsets.set_level(0));
    parser.on_execute(0x84, InputHandler::index);
    parser.on_execute(0x85, InputHandler::next_line);
    parser.on_execute(0x88, InputHandler::tab_set);
}

fn register_esc(parser: &mut EscapeSequenceParser) {
    parser.on_esc("7", InputHandler::save_cursor);
    parser.on_esc("8", InputHandler::restore_cursor);
    parser.on_esc("D", InputHandler::index);
    parser.on_esc("E", InputHandler::next_line);
    parser.on_esc("H", InputHandler::tab_set);
    parser.on_esc("M", InputHandler::reverse_index);
    parser.on_esc("=", |terminal| terminal.modes.application_keypad = true);
    parser.on_esc(">", |terminal| terminal.modes.application_keypad = false);
    parser.on_full_reset("c");
    for (id, level) in [("n", 2), ("o", 3), ("|", 3), ("}", 2), ("~", 1)] {
        parser.on_esc(id, move |terminal| terminal.charsets.set_level(level));
    }
    for id in ["%@", "%G"] {
        parser.on_esc(id, |terminal| {
            terminal.charsets.set_level(0);
            terminal.charsets.designate(0, None);
        });
    }
    for charset_final in CHARSET_FINALS.chars() {
        let charset = Charset::designated_by(charset_final);
        for (intermediate, slot) in CHARSET_SLOTS {
            parser.on_esc(&format!("{intermediate}{charset_final}"), move |terminal| {
                terminal.charsets.designate(slot, charset);
            });
        }
    }
    parser.on_esc("#8", InputHandler::screen_alignment_pattern);
}
