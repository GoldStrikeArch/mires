//! Byte-level JavaScript/TypeScript lexer and object-literal scanner for config files.

/// Locates the RHS start of a unique, never-reassigned top-level `const|let|var <target> = <rhs>`
/// declaration. Returns `None` if missing, declared more than once, or reassigned.
pub(super) fn find_unique_top_level_binding_rhs(b: &[u8], target: &[u8]) -> Option<usize> {
    let len = b.len();
    let mut i = skip_bom(b);
    let mut depth = 0usize;
    let mut decl_rhs: Vec<usize> = Vec::new();
    let mut decl_ident_positions: Vec<usize> = Vec::new();
    let mut prev_sig: u8 = b';';

    while i < len {
        match b[i] {
            b'/' if i + 1 < len && b[i + 1] == b'/' => {
                i = skip_line_comment(b, i);
            }
            b'/' if i + 1 < len && b[i + 1] == b'*' => {
                i = skip_block_comment(b, i)?;
            }
            b'\'' | b'"' => {
                let q = b[i];
                i = skip_quoted(b, i + 1, q)?;
                prev_sig = q;
            }
            b'`' => {
                i = skip_template(b, i + 1)?;
                prev_sig = b'`';
            }
            b'{' | b'(' | b'[' => {
                depth += 1;
                prev_sig = b[i];
                i += 1;
            }
            b'}' | b')' | b']' => {
                depth = depth.saturating_sub(1);
                prev_sig = b[i];
                i += 1;
            }
            c if is_js_ident_start(c) => {
                let start = i;
                i = advance_js_ident(b, i);
                let ident = &b[start..i];
                if depth == 0 && prev_sig != b'.' && matches!(ident, b"const" | b"let" | b"var") {
                    let name_start = skip_ws_and_comments(b, i)?;
                    if b.get(name_start).copied().is_some_and(is_js_ident_start) {
                        let name_end = advance_js_ident(b, name_start);
                        if &b[name_start..name_end] == target {
                            decl_ident_positions.push(name_start);
                            let eq_pos = find_binding_equals(b, name_end)?;
                            decl_rhs.push(eq_pos + 1);
                            i = eq_pos + 1;
                            prev_sig = b'=';
                            continue;
                        }
                    }
                } else if ident == target
                    && prev_sig != b'.'
                    && !decl_ident_positions.contains(&start)
                {
                    let after = skip_ws_and_comments(b, i)?;
                    if b.get(after).copied() == Some(b'=')
                        && !matches!(b.get(after + 1).copied(), Some(b'=' | b'>'))
                    {
                        return None;
                    }
                }
                prev_sig = b'a';
            }
            c if c.is_ascii_whitespace() => {
                i += 1;
            }
            c => {
                prev_sig = c;
                i += 1;
            }
        }
    }

    match decl_rhs.as_slice() {
        [single] => Some(*single),
        _ => None,
    }
}

/// Scans past an optional TypeScript type annotation (`: UserConfig`) after a variable name to the
/// initializer `=` sign.
fn find_binding_equals(b: &[u8], start: usize) -> Option<usize> {
    let mut i = skip_ws_and_comments(b, start)?;
    if b.get(i).copied() == Some(b'=') && !matches!(b.get(i + 1).copied(), Some(b'=' | b'>')) {
        return Some(i);
    }
    if b.get(i).copied() != Some(b':') {
        return None;
    }
    i += 1;
    let mut delim_depth = 0usize;
    let mut angle_depth = 0usize;
    while i < b.len() {
        match b[i] {
            b'/' if i + 1 < b.len() && b[i + 1] == b'/' => i = skip_line_comment(b, i),
            b'/' if i + 1 < b.len() && b[i + 1] == b'*' => i = skip_block_comment(b, i)?,
            b'\'' | b'"' => {
                let q = b[i];
                i = skip_quoted(b, i + 1, q)?;
            }
            b'`' => i = skip_template(b, i + 1)?,
            b'=' if i + 1 < b.len() && matches!(b[i + 1], b'=' | b'>') => i += 2,
            b'=' if delim_depth == 0 && angle_depth == 0 => return Some(i),
            b'(' | b'[' | b'{' => {
                delim_depth += 1;
                i += 1;
            }
            b')' | b']' | b'}' => {
                delim_depth = delim_depth.saturating_sub(1);
                i += 1;
            }
            b'<' => {
                angle_depth += 1;
                i += 1;
            }
            b'>' => {
                angle_depth = angle_depth.saturating_sub(1);
                i += 1;
            }
            b';' if delim_depth == 0 && angle_depth == 0 => return None,
            _ => i += 1,
        }
    }
    None
}

/// Scans an object literal starting at `brace_open` (`{`) and locates `[` of a literal
/// `plugins: [...]` / `"plugins": [...]` / `'plugins': [...]` property at depth 1 (immediate
/// properties of that object literal only).
pub(super) fn find_plugins_array_in_object_literal(b: &[u8], brace_open: usize) -> Option<usize> {
    if b.get(brace_open).copied() != Some(b'{') {
        return None;
    }
    let len = b.len();
    let mut i = brace_open + 1;
    let mut depth = 0usize;
    let mut expect_prop_key = true;

    while i < len {
        match b[i] {
            b'/' if i + 1 < len && b[i + 1] == b'/' => {
                i = skip_line_comment(b, i);
            }
            b'/' if i + 1 < len && b[i + 1] == b'*' => {
                i = skip_block_comment(b, i)?;
            }
            b'\'' | b'"' => {
                let q = b[i];
                let start = i;
                i = skip_quoted(b, i + 1, q)?;
                if depth == 0 && expect_prop_key {
                    if &b[start + 1..i - 1] == b"plugins" {
                        if let Some(open) = match_colon_then_open_bracket(b, i) {
                            return Some(open);
                        }
                    }
                    expect_prop_key = false;
                }
            }
            b'`' => {
                i = skip_template(b, i + 1)?;
                if depth == 0 {
                    expect_prop_key = false;
                }
            }
            b'{' | b'(' | b'[' => {
                if depth == 0 {
                    expect_prop_key = false;
                }
                depth += 1;
                i += 1;
            }
            b'}' => {
                if depth == 0 {
                    return None;
                }
                depth -= 1;
                i += 1;
            }
            b')' | b']' => {
                if depth == 0 {
                    return None;
                }
                depth -= 1;
                i += 1;
            }
            b',' if depth == 0 => {
                expect_prop_key = true;
                i += 1;
            }
            c if is_js_ident_start(c) => {
                let start = i;
                i = advance_js_ident(b, i);
                if depth == 0 && expect_prop_key {
                    if &b[start..i] == b"plugins" {
                        if let Some(open) = match_colon_then_open_bracket(b, i) {
                            return Some(open);
                        }
                    }
                    expect_prop_key = false;
                }
            }
            c if c.is_ascii_whitespace() => {
                i += 1;
            }
            _ => {
                if depth == 0 {
                    expect_prop_key = false;
                }
                i += 1;
            }
        }
    }
    None
}

pub(super) fn find_matching_delim(b: &[u8], open_pos: usize, open: u8, close: u8) -> Option<usize> {
    if b.get(open_pos).copied() != Some(open) {
        return None;
    }
    let len = b.len();
    let mut i = open_pos + 1;
    let mut depth = 1usize;
    while i < len {
        match b[i] {
            b'/' if i + 1 < len && b[i + 1] == b'/' => i = skip_line_comment(b, i),
            b'/' if i + 1 < len && b[i + 1] == b'*' => i = skip_block_comment(b, i)?,
            b'\'' | b'"' => {
                let q = b[i];
                i = skip_quoted(b, i + 1, q)?;
            }
            b'`' => i = skip_template(b, i + 1)?,
            c if c == open => {
                depth += 1;
                i += 1;
            }
            c if c == close => {
                depth -= 1;
                if depth == 0 {
                    return Some(i);
                }
                i += 1;
            }
            _ => i += 1,
        }
    }
    None
}

pub(super) fn skip_ts_angle_type(b: &[u8], open_pos: usize) -> Option<usize> {
    if b.get(open_pos).copied() != Some(b'<') {
        return None;
    }
    let len = b.len();
    let mut i = open_pos + 1;
    let mut depth = 1usize;
    while i < len {
        match b[i] {
            b'/' if i + 1 < len && b[i + 1] == b'/' => i = skip_line_comment(b, i),
            b'/' if i + 1 < len && b[i + 1] == b'*' => i = skip_block_comment(b, i)?,
            b'\'' | b'"' => {
                let q = b[i];
                i = skip_quoted(b, i + 1, q)?;
            }
            b'`' => i = skip_template(b, i + 1)?,
            b'=' if i + 1 < len && b[i + 1] == b'>' => i += 2,
            b'<' => {
                depth += 1;
                i += 1;
            }
            b'>' => {
                depth -= 1;
                if depth == 0 {
                    return Some(i + 1);
                }
                i += 1;
            }
            _ => i += 1,
        }
    }
    None
}

pub(super) fn is_expr_terminator(b: &[u8], i: usize) -> bool {
    match b.get(i).copied() {
        None | Some(b';' | b')' | b',' | b'}') => true,
        Some(_) => starts_with_keyword(b, i, b"satisfies") || starts_with_keyword(b, i, b"as"),
    }
}

pub(super) fn starts_with_keyword(b: &[u8], i: usize, kw: &[u8]) -> bool {
    b[i..].starts_with(kw)
        && b.get(i + kw.len())
            .is_none_or(|c| !is_js_ident_continue(*c))
}

pub(super) fn skip_bom(b: &[u8]) -> usize {
    if b.starts_with(b"\xef\xbb\xbf") {
        3
    } else {
        0
    }
}

pub(super) fn advance_js_ident(b: &[u8], mut i: usize) -> usize {
    i += 1;
    while i < b.len() && is_js_ident_continue(b[i]) {
        i += 1;
    }
    i
}

fn match_colon_then_open_bracket(b: &[u8], mut i: usize) -> Option<usize> {
    i = skip_ws_and_comments(b, i)?;
    if b.get(i).copied() != Some(b':') {
        return None;
    }
    i = skip_ws_and_comments(b, i + 1)?;
    (b.get(i).copied() == Some(b'[')).then_some(i)
}

pub(super) fn skip_ws_and_comments(b: &[u8], mut i: usize) -> Option<usize> {
    let len = b.len();
    if i == 0 && b.starts_with(b"\xef\xbb\xbf") {
        i = 3;
    }
    while i < len {
        if b[i].is_ascii_whitespace() {
            i += 1;
        } else if b[i] == b'/' && i + 1 < len && b[i + 1] == b'/' {
            i = skip_line_comment(b, i);
        } else if b[i] == b'/' && i + 1 < len && b[i + 1] == b'*' {
            i = skip_block_comment(b, i)?;
        } else {
            break;
        }
    }
    Some(i)
}

pub(super) fn skip_line_comment(b: &[u8], mut i: usize) -> usize {
    i += 2;
    while i < b.len() && b[i] != b'\n' {
        i += 1;
    }
    i
}

pub(super) fn skip_block_comment(b: &[u8], mut i: usize) -> Option<usize> {
    i += 2;
    while i + 1 < b.len() {
        if b[i] == b'*' && b[i + 1] == b'/' {
            return Some(i + 2);
        }
        i += 1;
    }
    None
}

pub(super) fn skip_quoted(b: &[u8], mut i: usize, quote: u8) -> Option<usize> {
    while i < b.len() {
        if b[i] == b'\\' {
            i += 2;
            continue;
        }
        if b[i] == quote {
            return Some(i + 1);
        }
        i += 1;
    }
    None
}

pub(super) fn skip_template(b: &[u8], mut i: usize) -> Option<usize> {
    enum TemplateFrame {
        Text,
        Interp(usize),
    }

    let mut stack = vec![TemplateFrame::Text];
    while i < b.len() {
        match stack.last_mut()? {
            TemplateFrame::Text => match b[i] {
                b'\\' => i += 2,
                b'`' => {
                    stack.pop();
                    i += 1;
                    if stack.is_empty() {
                        return Some(i);
                    }
                }
                b'$' if i + 1 < b.len() && b[i + 1] == b'{' => {
                    stack.push(TemplateFrame::Interp(1));
                    i += 2;
                }
                _ => i += 1,
            },
            TemplateFrame::Interp(braces) => match b[i] {
                b'/' if i + 1 < b.len() && b[i + 1] == b'/' => i = skip_line_comment(b, i),
                b'/' if i + 1 < b.len() && b[i + 1] == b'*' => i = skip_block_comment(b, i)?,
                b'\'' | b'"' => {
                    let q = b[i];
                    i = skip_quoted(b, i + 1, q)?;
                }
                b'`' => {
                    stack.push(TemplateFrame::Text);
                    i += 1;
                }
                b'{' => {
                    *braces += 1;
                    i += 1;
                }
                b'}' => {
                    *braces -= 1;
                    i += 1;
                    if *braces == 0 {
                        stack.pop();
                    }
                }
                _ => i += 1,
            },
        }
    }
    None
}

pub(super) const fn is_js_ident_start(c: u8) -> bool {
    c.is_ascii_alphabetic() || c == b'_' || c == b'$' || c >= 0x80
}

pub(super) const fn is_js_ident_continue(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'_' || c == b'$' || c >= 0x80
}
