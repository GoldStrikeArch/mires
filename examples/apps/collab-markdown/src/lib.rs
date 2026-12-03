#![forbid(unsafe_code)]

//! Collaborative Markdown, Rope, Diff & Taffy Layout Studio (`collab-markdown`).
//!
//! Combines `ropey` + `pulldown-cmark` + `similar` + `taffy` + `mires` under
//! `#![forbid(unsafe_code)]` to stress `Arc::make_mut` copy-on-write ropes, UTF-8↔UTF-16
//! cursor conversion across emoji/CJK surrogate pairs, inline & word diffs, Markdown→HTML
//! streaming, Flexbox/CSS-Grid tree layout (`Option<f32>` niches), and stateful ES6 class FFI.

mod layout;

use std::fmt::Write as _;

use mires::prelude::*;
use pulldown_cmark::{html, Event, HeadingLevel, Options, Parser, Tag, TagEnd};
use ropey::Rope;
use similar::{ChangeTag, TextDiff};

pub use layout::{LayoutBox, LayoutSnapshot};

#[derive(Debug, Clone, PartialEq, Eq)]
#[js_export(rename_all = "camelCase")]
pub struct CursorInfo {
    pub utf16_offset: u32,
    pub char_offset: u32,
    pub byte_offset: u32,
    pub line: u32,
    pub utf16_col: u32,
    pub total_lines: u32,
    pub total_utf16_len: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
#[js_export(rename_all = "camelCase")]
pub struct DiffHunkLine {
    pub tag: String,
    pub emphasized_spans: u32,
    pub text: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
#[js_export(rename_all = "camelCase")]
pub struct DiffReport {
    pub from_rev: u32,
    pub to_rev: u32,
    pub lines_added: u32,
    pub lines_deleted: u32,
    pub lines_equal: u32,
    pub words_added: u32,
    pub words_deleted: u32,
    pub similarity_bps: u32,
    pub hunks: Vec<DiffHunkLine>,
    pub checksum: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
#[js_export(rename_all = "camelCase")]
pub struct RenderBundle {
    pub html: String,
    pub headings: Vec<String>,
    pub code_blocks: u32,
    pub tables: u32,
    pub task_items: u32,
    pub links: u32,
    pub checksum: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
#[js_export(rename_all = "camelCase")]
pub struct CollabStressReport {
    pub edit_count: u32,
    pub revision_count: u32,
    pub final_lines: u32,
    pub final_chars: u32,
    pub final_utf16_len: u32,
    pub final_bytes: u32,
    pub html_len: u32,
    pub heading_count: u32,
    pub total_diff_changes: u32,
    pub layout_box_count: u32,
    pub snapshot_isolation_verified: bool,
    pub master_digest: String,
}

/// Interactive collaborative Markdown editor studio backed by a copy-on-write `Rope`.
#[js_export]
pub struct CollabStudio {
    title: String,
    rope: Rope,
    revisions: Vec<(String, Rope)>,
}

#[js_export(rename_all = "camelCase")]
impl CollabStudio {
    pub fn new(title: &str, initial_markdown: &str) -> Self {
        let rope = Rope::from_str(initial_markdown);
        let initial_snap = rope.clone();
        Self {
            title: title.to_owned(),
            rope,
            revisions: vec![(String::from("initial"), initial_snap)],
        }
    }

    pub fn title(&self) -> String {
        self.title.clone()
    }

    pub fn revision_count(&self) -> u32 {
        self.revisions.len() as u32
    }

    pub fn current_text(&self) -> String {
        self.rope.to_string()
    }

    pub fn revision_text(&self, rev_id: u32) -> Result<String, JsError> {
        self.revisions
            .get(rev_id as usize)
            .map(|(_, r)| r.to_string())
            .ok_or_else(|| JsError::new(format!("unknown revision {rev_id}")))
    }

    pub fn cursor_at_utf16(&self, utf16_offset: u32) -> Result<CursorInfo, JsError> {
        cursor_info_for_rope(&self.rope, utf16_offset as usize)
    }

    /// Inserts UTF-8 text at a UTF-16 code unit offset (like JS/CodeMirror/Monaco editors).
    pub fn insert_utf16(&mut self, utf16_offset: u32, text: &str) -> Result<CursorInfo, JsError> {
        let total_u16 = self.rope.len_utf16_cu();
        let clamped_u16 = (utf16_offset as usize).min(total_u16);
        let char_idx = self.rope.utf16_cu_to_char(clamped_u16);
        self.rope.insert(char_idx, text);
        let inserted_u16 = text.encode_utf16().count();
        let actual_start_u16 = self.rope.char_to_utf16_cu(char_idx);
        cursor_info_for_rope(&self.rope, actual_start_u16 + inserted_u16)
    }

    /// Removes a UTF-16 code unit range `[start_utf16, end_utf16)` and returns the resulting cursor.
    pub fn remove_utf16(
        &mut self,
        start_utf16: u32,
        end_utf16: u32,
    ) -> Result<CursorInfo, JsError> {
        let total_u16 = self.rope.len_utf16_cu();
        let start = (start_utf16 as usize).min(total_u16);
        let end = (end_utf16 as usize).min(total_u16);
        if start > end {
            return Err(JsError::new("remove_utf16: start > end"));
        }
        let start_char = self.rope.utf16_cu_to_char(start);
        let end_char = self.rope.utf16_cu_to_char(end);
        if start_char < end_char {
            self.rope.remove(start_char..end_char);
        }
        let new_u16 = self.rope.char_to_utf16_cu(start_char);
        cursor_info_for_rope(&self.rope, new_u16)
    }

    /// Captures an O(1) structural-sharing snapshot (`Arc` refcount clone).
    pub fn snapshot(&mut self, label: &str) -> u32 {
        let rev_id = self.revisions.len() as u32;
        self.revisions.push((label.to_owned(), self.rope.clone()));
        rev_id
    }

    /// Computes both line-level (with inline token emphasis) and word-level diffs between revisions.
    pub fn diff_revisions(&self, from_rev: u32, to_rev: u32) -> Result<DiffReport, JsError> {
        let Some((_, old_rope)) = self.revisions.get(from_rev as usize) else {
            return Err(JsError::new(format!("unknown from_rev {from_rev}")));
        };
        let Some((_, new_rope)) = self.revisions.get(to_rev as usize) else {
            return Err(JsError::new(format!("unknown to_rev {to_rev}")));
        };
        let old_text = old_rope.to_string();
        let new_text = new_rope.to_string();
        Ok(compute_diff_report(from_rev, to_rev, &old_text, &new_text))
    }

    /// Renders the current Markdown document to HTML with GFM extensions.
    pub fn render_markdown(&self) -> RenderBundle {
        let md = self.rope.to_string();
        render_markdown_doc(&md)
    }

    /// Computes a responsive CSS-Grid + Flexbox studio layout tree using `taffy`.
    pub fn compute_layout(
        &self,
        viewport_width: f32,
        viewport_height: f32,
    ) -> Result<LayoutSnapshot, JsError> {
        let rendered = self.render_markdown();
        layout::compute_studio_layout(
            &rendered.headings,
            self.rope.len_lines() as u32,
            rendered.html.len() as u32,
            viewport_width,
            viewport_height,
        )
    }

    /// Returns a deterministic digest of the studio's text, rendered HTML, and layout.
    pub fn state_digest(
        &self,
        viewport_width: f32,
        viewport_height: f32,
    ) -> Result<String, JsError> {
        let rendered = self.render_markdown();
        let lay = layout::compute_studio_layout(
            &rendered.headings,
            self.rope.len_lines() as u32,
            rendered.html.len() as u32,
            viewport_width,
            viewport_height,
        )?;
        let summary = format!(
            "{}|{}|{}|{}|{}|{}",
            self.title,
            self.rope.len_chars(),
            self.rope.len_utf16_cu(),
            self.revisions.len(),
            rendered.checksum,
            lay.checksum
        );
        Ok(fnv1a_64_hex(summary.as_bytes()))
    }
}

fn cursor_info_for_rope(rope: &Rope, utf16_offset: usize) -> Result<CursorInfo, JsError> {
    let total_u16 = rope.len_utf16_cu();
    if utf16_offset > total_u16 {
        return Err(JsError::new(format!(
            "utf16 offset {utf16_offset} exceeds document length {total_u16}"
        )));
    }
    let char_idx = rope.utf16_cu_to_char(utf16_offset);
    let byte_idx = rope.char_to_byte(char_idx);
    let line_idx = rope.char_to_line(char_idx);
    let line_start_char = rope.line_to_char(line_idx);
    let line_start_u16 = rope.char_to_utf16_cu(line_start_char);
    let exact_u16 = rope.char_to_utf16_cu(char_idx);

    Ok(CursorInfo {
        utf16_offset: exact_u16 as u32,
        char_offset: char_idx as u32,
        byte_offset: byte_idx as u32,
        line: line_idx as u32,
        utf16_col: (exact_u16 - line_start_u16) as u32,
        total_lines: rope.len_lines() as u32,
        total_utf16_len: total_u16 as u32,
    })
}

fn compute_diff_report(from_rev: u32, to_rev: u32, old_text: &str, new_text: &str) -> DiffReport {
    let line_diff = TextDiff::from_lines(old_text, new_text);
    let word_diff = TextDiff::from_words(old_text, new_text);

    let mut lines_added = 0u32;
    let mut lines_deleted = 0u32;
    let mut lines_equal = 0u32;
    let mut hunks = Vec::new();
    let mut digest_buf = String::new();

    for op in line_diff.ops() {
        for change in line_diff.iter_inline_changes(op) {
            let tag_str = match change.tag() {
                ChangeTag::Delete => {
                    lines_deleted += 1;
                    "-"
                }
                ChangeTag::Insert => {
                    lines_added += 1;
                    "+"
                }
                ChangeTag::Equal => {
                    lines_equal += 1;
                    " "
                }
            };
            let mut emphasized = 0u32;
            let mut text = String::new();
            for &(is_emph, val) in change.values() {
                if is_emph {
                    emphasized += 1;
                }
                text.push_str(val);
            }
            let _ = writeln!(digest_buf, "{tag_str}|{emphasized}|{text}");
            if tag_str != " " && hunks.len() < 48 {
                hunks.push(DiffHunkLine {
                    tag: tag_str.to_owned(),
                    emphasized_spans: emphasized,
                    text,
                });
            }
        }
    }

    let mut words_added = 0u32;
    let mut words_deleted = 0u32;
    for change in word_diff.iter_all_changes() {
        match change.tag() {
            ChangeTag::Insert => words_added += 1,
            ChangeTag::Delete => words_deleted += 1,
            ChangeTag::Equal => {}
        }
    }

    let similarity_bps = (f64::from(line_diff.ratio()) * 10_000.0).round() as u32;
    let _ = writeln!(
        digest_buf,
        "summary:{lines_added}:{lines_deleted}:{lines_equal}:{words_added}:{words_deleted}:{similarity_bps}"
    );

    DiffReport {
        from_rev,
        to_rev,
        lines_added,
        lines_deleted,
        lines_equal,
        words_added,
        words_deleted,
        similarity_bps,
        hunks,
        checksum: fnv1a_64_hex(digest_buf.as_bytes()),
    }
}

fn render_markdown_doc(md: &str) -> RenderBundle {
    let mut opts = Options::empty();
    opts.insert(Options::ENABLE_TABLES);
    opts.insert(Options::ENABLE_STRIKETHROUGH);
    opts.insert(Options::ENABLE_TASKLISTS);
    opts.insert(Options::ENABLE_FOOTNOTES);

    let mut headings = Vec::new();
    let mut current_heading: Option<(HeadingLevel, String)> = None;
    let mut code_blocks = 0u32;
    let mut tables = 0u32;
    let mut task_items = 0u32;
    let mut links = 0u32;

    let parser = Parser::new_ext(md, opts);
    let mut events = Vec::new();
    for event in parser {
        match &event {
            Event::Start(Tag::Heading { level, .. }) => {
                current_heading = Some((*level, String::new()));
            }
            Event::End(TagEnd::Heading(_)) => {
                if let Some((lvl, text)) = current_heading.take() {
                    headings.push(format!("{lvl:?}:{text}"));
                }
            }
            Event::Text(t) | Event::Code(t) => {
                if let Some((_, buf)) = current_heading.as_mut() {
                    buf.push_str(t);
                }
            }
            Event::Start(Tag::CodeBlock(_)) => code_blocks += 1,
            Event::Start(Tag::Table(_)) => tables += 1,
            Event::TaskListMarker(_) => task_items += 1,
            Event::Start(Tag::Link { .. }) => links += 1,
            _ => {}
        }
        events.push(event);
    }

    let mut html_out = String::with_capacity(md.len() + md.len() / 2);
    html::push_html(&mut html_out, events.into_iter());

    let mut digest_buf = String::new();
    let _ = writeln!(
        digest_buf,
        "{code_blocks}|{tables}|{task_items}|{links}|{}|{}",
        headings.join(","),
        html_out
    );

    RenderBundle {
        html: html_out,
        headings,
        code_blocks,
        tables,
        task_items,
        links,
        checksum: fnv1a_64_hex(digest_buf.as_bytes()),
    }
}

/// Runs a deterministic 120-edit Unicode/emoji/CJK collaborative editing session with 13 `Rope`
/// snapshots (`Arc::make_mut` isolation), line/word diffs, `pulldown-cmark` rendering, and
/// 3 responsive `taffy` layouts.
#[js_export(rename_all = "camelCase")]
pub fn run_collab_stress() -> Result<CollabStressReport, JsError> {
    let seed_doc = "\
# Collaborative Studio 🚀\n\
\n\
Welcome to **Mires Studio** — collaborative _Markdown_ with `ropey`, `similar`, `pulldown-cmark`, and `taffy`.\n\
\n\
## Architecture Overview 📐\n\
\n\
| Subsystem | Crate | Role |\n\
| --- | --- | --- |\n\
| Buffer | `ropey` | CoW UTF-8/UTF-16 rope |\n\
| Diff | `similar` | Myers line + inline diff |\n\
| Render | `pulldown-cmark` | Streaming GFM HTML |\n\
| Layout | `taffy` | CSS Grid + Flexbox |\n\
\n\
## Checklist ✅\n\
\n\
- [x] Unicode surrogate pairs: 🧪 👨‍👩‍👧‍👦 Café 日本語\n\
- [ ] Structural sharing snapshots via `Arc::make_mut`\n\
\n\
```rust\n\
fn greet(name: &str) -> String {\n\
    format!(\"Hello, {name}!\")\n\
}\n\
```\n";

    let mut studio = CollabStudio::new("Phase-4C-Studio", seed_doc);
    let mut snap_digests: Vec<(u32, String)> =
        vec![(0, fnv1a_64_hex(studio.current_text().as_bytes()))];

    const SNIPPETS: [&str; 10] = [
        "\n### Section 日本語 ✨\n\nCollaborator Café edited this paragraph with **bold** and ~~strike~~.\n",
        " 🚀[sync-ok] ",
        "\n- [x] Verified UTF-16 cursor offset for 👨‍👩‍👧‍👦 family emoji\n",
        "\n> Quoted insight from [Mires Docs](https://example.invalid/mires) — zero Wasm.\n",
        "\n| Metric | Value |\n| --- | --- |\n| Latency | `1.2ms` |\n",
        " — naïve résumé über ",
        "\n- [ ] Pending diff check for 協作編輯\n",
        "\n```js\nexport const ready = true;\n```\n",
        " 🧪✨ ",
        "\nParagraph update with inline `code_span()` and *emphasis*.\n",
    ];

    let mut cursor_digest_buf = String::new();
    let edit_count = 120u32;

    for step in 0..edit_count {
        let len_u16 = studio.rope.len_utf16_cu();
        if step % 4 == 3 && len_u16 > 64 {
            // Deterministic UTF-16 deletion window in the middle of the rope
            let start = ((step as usize * 37 + 19) % (len_u16 - 32)) as u32;
            let span = (4 + (step % 9)) as u32;
            let info = studio.remove_utf16(start, start + span)?;
            let _ = writeln!(
                cursor_digest_buf,
                "del:{step}:{}:{}:{}:{}:{}",
                info.utf16_offset, info.char_offset, info.byte_offset, info.line, info.utf16_col
            );
        } else {
            // Deterministic UTF-16 insertion (beginning, middle, or end)
            let pos = match step % 3 {
                0 => len_u16 as u32,
                1 => ((step as usize * 53 + 11) % (len_u16.max(1))) as u32,
                _ => ((step as usize * 29) % (len_u16.min(180).max(1))) as u32,
            };
            let snippet = SNIPPETS[(step as usize) % SNIPPETS.len()];
            let info = studio.insert_utf16(pos, snippet)?;
            let roundtrip = studio.cursor_at_utf16(info.utf16_offset)?;
            if roundtrip != info {
                return Err(JsError::new("UTF-16 cursor round-trip mismatch"));
            }
            let _ = writeln!(
                cursor_digest_buf,
                "ins:{step}:{}:{}:{}:{}:{}",
                info.utf16_offset, info.char_offset, info.byte_offset, info.line, info.utf16_col
            );
        }

        if (step + 1) % 10 == 0 {
            let label = format!("rev-{}", (step + 1) / 10);
            let rev_id = studio.snapshot(&label);
            let digest = fnv1a_64_hex(studio.current_text().as_bytes());
            snap_digests.push((rev_id, digest));
        }
    }

    // Verify Arc::make_mut snapshot immutability across all historical revisions
    let mut snapshot_isolation_verified = true;
    for (rev_id, expected_digest) in &snap_digests {
        let rev_text = studio.revision_text(*rev_id)?;
        if fnv1a_64_hex(rev_text.as_bytes()) != *expected_digest {
            snapshot_isolation_verified = false;
        }
    }
    if !snapshot_isolation_verified {
        return Err(JsError::new("Rope CoW snapshot isolation failed"));
    }

    // Compute line + word diffs across revision milestones
    let mut diff_digest_buf = String::new();
    let mut total_diff_changes = 0u32;
    for (a, b) in [(0u32, 4u32), (4, 8), (8, 12), (0, 12)] {
        let diff = studio.diff_revisions(a, b)?;
        total_diff_changes += diff.lines_added + diff.lines_deleted;
        let _ = writeln!(
            diff_digest_buf,
            "diff:{a}->{b}:{}:{}:{}:{}:{}",
            diff.lines_added,
            diff.lines_deleted,
            diff.words_added,
            diff.words_deleted,
            diff.checksum
        );
    }

    // Render Markdown -> HTML
    let rendered = studio.render_markdown();

    // Compute responsive Taffy CSS-Grid + Flexbox layouts across 3 breakpoints
    let mut layout_digest_buf = String::new();
    let mut layout_box_count = 0u32;
    for (w, h) in [(1440.0f32, 900.0f32), (820.0, 1024.0), (390.0, 844.0)] {
        let snap = studio.compute_layout(w, h)?;
        layout_box_count += snap.boxes.len() as u32;
        let _ = writeln!(
            layout_digest_buf,
            "layout:{}:{}x{}:{}:{}",
            snap.breakpoint,
            snap.viewport_width,
            snap.viewport_height,
            snap.boxes.len(),
            snap.checksum
        );
    }

    let master_payload = format!(
        "{}\n{}\n{}\n{}\n{}",
        fnv1a_64_hex(studio.current_text().as_bytes()),
        fnv1a_64_hex(cursor_digest_buf.as_bytes()),
        fnv1a_64_hex(diff_digest_buf.as_bytes()),
        rendered.checksum,
        fnv1a_64_hex(layout_digest_buf.as_bytes()),
    );
    let master_digest = fnv1a_64_hex(master_payload.as_bytes());

    Ok(CollabStressReport {
        edit_count,
        revision_count: studio.revision_count(),
        final_lines: studio.rope.len_lines() as u32,
        final_chars: studio.rope.len_chars() as u32,
        final_utf16_len: studio.rope.len_utf16_cu() as u32,
        final_bytes: studio.rope.len_bytes() as u32,
        html_len: rendered.html.len() as u32,
        heading_count: rendered.headings.len() as u32,
        total_diff_changes,
        layout_box_count,
        snapshot_isolation_verified,
        master_digest,
    })
}

pub(crate) fn fnv1a_64_hex(bytes: &[u8]) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utf16_cursor_and_surrogate_pair_edits_preserve_cow_snapshots() {
        let mut studio = CollabStudio::new("Demo", "# Hi 🚀\nLine 2\n");
        let c0 = studio
            .cursor_at_utf16(7)
            .expect("cursor after rocket emoji");
        assert_eq!(c0.line, 0);
        // "# Hi " (5) + "🚀" (2 UTF-16 code units) = 7
        assert_eq!(c0.utf16_col, 7);
        assert_eq!(c0.char_offset, 6);

        let rev1 = studio.snapshot("before-edit");
        let after = studio
            .insert_utf16(7, " 日本語")
            .expect("insert after emoji");
        assert_eq!(after.line, 0);
        assert_eq!(after.utf16_col, 11);
        let rev2 = studio.snapshot("after-edit");

        // Snapshot rev1 must remain unmodified (Arc::make_mut CoW isolation)
        assert_eq!(studio.revision_text(rev1).unwrap(), "# Hi 🚀\nLine 2\n");
        assert_eq!(
            studio.revision_text(rev2).unwrap(),
            "# Hi 🚀 日本語\nLine 2\n"
        );

        let diff = studio.diff_revisions(rev1, rev2).unwrap();
        assert_eq!(diff.lines_added, 1);
        assert_eq!(diff.lines_deleted, 1);
        assert!(diff.words_added >= 1);
    }

    #[test]
    fn renders_gfm_markdown_and_computes_responsive_taffy_layouts() {
        let studio = CollabStudio::new(
            "LayoutTest",
            "# Title\n\n## Sub A\n\n- [x] Done\n\n| A | B |\n| - | - |\n| 1 | 2 |\n",
        );
        let rendered = studio.render_markdown();
        assert_eq!(rendered.headings.len(), 2);
        assert_eq!(rendered.tables, 1);
        assert_eq!(rendered.task_items, 1);
        assert!(rendered.html.contains("<table>"));

        let desktop = studio.compute_layout(1440.0, 900.0).unwrap();
        let mobile = studio.compute_layout(390.0, 844.0).unwrap();
        assert_eq!(desktop.breakpoint, "desktop");
        assert_eq!(mobile.breakpoint, "mobile");
        let desktop_sidebar = desktop.boxes.iter().find(|b| b.id == "sidebar").unwrap();
        let mobile_sidebar = mobile.boxes.iter().find(|b| b.id == "sidebar").unwrap();
        assert_eq!(desktop_sidebar.width_tenths, 2400);
        assert_eq!(mobile_sidebar.width_tenths, 0);
    }

    #[test]
    fn stress_suite_is_deterministic_over_120_unicode_edits() {
        let r1 = run_collab_stress().expect("stress run 1");
        let r2 = run_collab_stress().expect("stress run 2");
        assert_eq!(r1, r2);
        assert_eq!(r1.edit_count, 120);
        assert_eq!(r1.revision_count, 13);
        assert!(r1.snapshot_isolation_verified);
        assert!(r1.final_utf16_len > r1.final_chars); // verifies surrogate pairs present!
        assert!(r1.final_bytes > r1.final_utf16_len); // verifies multi-byte UTF-8 present!
        assert!(r1.layout_box_count > 40);
        println!("COLLAB_MARKDOWN_DIGEST={}", r1.master_digest);
    }
}
