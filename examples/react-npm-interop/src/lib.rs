#![forbid(unsafe_code)]

pub mod lucide;
pub mod radix_dialog;

use mires::prelude::*;
use mires_react::prelude::*;

use crate::lucide::{Check, Plus, Sparkles, X};
use crate::radix_dialog::{
    Close as DialogClose, Content as DialogContent, Description as DialogDescription,
    Overlay as DialogOverlay, Portal as DialogPortal, Root as DialogRoot, Title as DialogTitle,
    Trigger as DialogTrigger,
};

/// Domain record shared seamlessly between Rust state, `#[component(export)]` props,
/// and TypeScript callbacks via zero-serde `#[js_export]` marshaling.
#[js_export(rename_all = "camelCase")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReleaseNote {
    pub tag: String,
    pub summary: String,
    pub highlights: Vec<String>,
}

/// Pure Rust validation (runs natively on stable `cargo test` and compiled to ESM).
pub fn build_release_note(
    raw_tag: &str,
    raw_summary: &str,
    raw_highlights: &str,
) -> Result<ReleaseNote, String> {
    let tag = raw_tag.trim();
    if tag.is_empty() || !tag.starts_with('v') {
        return Err("release tag must start with 'v' (e.g. v0.2.0)".to_owned());
    }
    let summary = raw_summary.trim();
    if summary.is_empty() {
        return Err("summary must not be empty".to_owned());
    }
    let highlights: Vec<String> = raw_highlights
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(str::to_owned)
        .collect();
    Ok(ReleaseNote {
        tag: tag.to_owned(),
        summary: summary.to_owned(),
        highlights,
    })
}

/// Validates a release tag, panicking with a clean `.rs` source-mapped stack trace when blank.
#[js_export(name = "assertValidTag")]
pub fn assert_valid_tag(tag: &str) -> String {
    let trimmed = tag.trim();
    assert!(!trimmed.is_empty(), "release tag must not be empty");
    trimmed.to_owned()
}

/// Exported Rust React 19 component rendered directly from TSX (`<ReleaseNoteModal ... />`)
/// while internally composing real npm components from `@radix-ui/react-dialog` and `lucide-react`
/// generated via `cargo mires bindgen --react`.
#[component(export)]
pub fn ReleaseNoteModal(
    default_tag: String,
    on_publish: Callback<ReleaseNote>,
    children: ReactNode,
) -> Element {
    let (open, set_open) = use_state(|| false);
    let (tag, set_tag) = use_state(move || default_tag.clone());
    let (summary, set_summary) = use_state(String::new);
    let (highlights, set_highlights) = use_state(String::new);
    let (error_msg, set_error_msg) = use_state(|| Option::<String>::None);

    let trigger_style = Style::new()
        .display("inline-flex")
        .align_items("center")
        .gap("8px")
        .padding("10px 16px")
        .border_radius("10px")
        .border("1px solid #0f172a")
        .background("#0f172a")
        .color("#ffffff")
        .cursor("pointer");

    let overlay_style = Style::new()
        .set("position", "fixed")
        .set("inset", "0")
        .background("rgba(15, 23, 42, 0.55)");

    let content_style = Style::new()
        .set("position", "fixed")
        .set("top", "50%")
        .set("left", "50%")
        .transform("translate(-50%, -50%)")
        .background("#ffffff")
        .border_radius("14px")
        .padding("24px")
        .width("min(480px, 92vw)")
        .box_shadow("0 20px 50px rgba(15, 23, 42, 0.25)");

    let header_style = Style::new()
        .display("flex")
        .justify_content("space-between")
        .align_items("center")
        .margin("0 0 12px 0");

    let field_style = Style::new()
        .display("flex")
        .flex_direction("column")
        .gap("6px")
        .margin("0 0 12px 0");

    let submit_style = Style::new()
        .display("inline-flex")
        .align_items("center")
        .gap("6px")
        .padding("8px 14px")
        .border_radius("8px")
        .border("none")
        .background("#2563eb")
        .color("#ffffff")
        .cursor("pointer");

    rsx! {
        <section class="release-modal-host">
            <div class="host-intro">{children}</div>
            <DialogRoot
                open={open.get()}
                on_open_change={move |next: bool| {
                    set_open.set(next);
                    if !next {
                        set_error_msg.set(None);
                    }
                }}
            >
                <DialogTrigger style={trigger_style}>
                    <Plus width={16.0} height={16.0} color="#ffffff" />
                    "New Release Note"
                </DialogTrigger>
                <DialogPortal>
                    <DialogOverlay style={overlay_style} />
                    <DialogContent style={content_style}>
                        <div style={header_style}>
                            <DialogTitle style={Style::new().display("inline-flex").align_items("center").gap("8px").margin("0")}>
                                <Sparkles width={18.0} height={18.0} color="#2563eb" />
                                "Publish Release Note"
                            </DialogTitle>
                            <DialogClose
                                aria_label="Close dialog"
                                style={Style::new().background("transparent").border("none").cursor("pointer")}
                            >
                                <X width={18.0} height={18.0} color="#64748b" />
                            </DialogClose>
                        </div>

                        <DialogDescription style={Style::new().color("#475569").margin("0 0 16px 0")}>
                            "Validated in Rust and emitted to your TSX app with typed props and zero serde."
                        </DialogDescription>

                        <form
                            on_submit={move |ev: FormEvent| {
                                ev.prevent_default();
                                match build_release_note(
                                    &tag.get(),
                                    &summary.get(),
                                    &highlights.get(),
                                ) {
                                    Ok(note) => {
                                        on_publish.emit(note);
                                        set_summary.set(String::new());
                                        set_highlights.set(String::new());
                                        set_error_msg.set(None);
                                        set_open.set(false);
                                    }
                                    Err(err) => set_error_msg.set(Some(err)),
                                }
                            }}
                        >
                            <label style={field_style}>
                                <span>"Version Tag"</span>
                                <input
                                    type="text"
                                    value={tag.get()}
                                    on_change={move |ev: ChangeEvent| set_tag.set(ev.target_value())}
                                    placeholder="v0.2.0"
                                />
                            </label>
                            <label style={field_style}>
                                <span>"Summary"</span>
                                <input
                                    type="text"
                                    value={summary.get()}
                                    on_change={move |ev: ChangeEvent| set_summary.set(ev.target_value())}
                                    placeholder="Bidirectional React + npm interop"
                                />
                            </label>
                            <label style={field_style}>
                                <span>"Highlights (one per line)"</span>
                                <textarea
                                    rows={3}
                                    value={highlights.get()}
                                    on_change={move |ev: TextAreaChangeEvent| set_highlights.set(ev.target_value())}
                                    placeholder="Lucide SVG icons\nRadix UI Dialog"
                                />
                            </label>

                            if let Some(msg) = error_msg.get() {
                                <p role="alert" style={Style::new().color("#dc2626").margin("0 0 12px 0")}>
                                    {msg}
                                </p>
                            }

                            <button type="submit" style={submit_style}>
                                <Check width={16.0} height={16.0} color="#ffffff" />
                                "Publish"
                            </button>
                        </form>
                    </DialogContent>
                </DialogPortal>
            </DialogRoot>
        </section>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_and_parses_release_notes() {
        let note = build_release_note(
            "  v0.2.0 ",
            " Bidirectional React interop ",
            "Lucide icons\n\n  Radix Dialog  ",
        )
        .expect("valid release note");
        assert_eq!(note.tag, "v0.2.0");
        assert_eq!(note.summary, "Bidirectional React interop");
        assert_eq!(note.highlights, vec!["Lucide icons", "Radix Dialog"]);

        assert!(build_release_note("0.2.0", "Missing v prefix", "").is_err());
        assert!(build_release_note("v0.2.0", "   ", "").is_err());
    }

    #[test]
    fn validates_non_empty_tag() {
        assert_eq!(assert_valid_tag(" v1.0.0 "), "v1.0.0");
    }
}
