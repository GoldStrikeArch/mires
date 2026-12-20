use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

fn root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("mires-object sits directly under the workspace root")
}

fn strip_inline_code(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut in_code = false;
    for ch in line.chars() {
        if ch == '`' {
            in_code = !in_code;
        } else if !in_code {
            out.push(ch);
        }
    }
    out
}

fn github_heading_slugs(markdown: &str) -> BTreeSet<String> {
    let mut slugs = BTreeSet::new();
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut fence_char: Option<(char, usize)> = None;
    for line in markdown.lines() {
        let trimmed = line.trim_start();
        if let Some((fc, flen)) = fence_char {
            let run = trimmed.chars().take_while(|&c| c == fc).count();
            if run >= flen && trimmed[run..].trim().is_empty() {
                fence_char = None;
            }
            continue;
        }
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            let fc = trimmed.chars().next().unwrap();
            let flen = trimmed.chars().take_while(|&c| c == fc).count();
            fence_char = Some((fc, flen));
            continue;
        }
        let hashes = trimmed.bytes().take_while(|&b| b == b'#').count();
        if !(1..=6).contains(&hashes) {
            continue;
        }
        let heading = &trimmed[hashes..];
        if !heading.starts_with(' ') && !heading.starts_with('\t') {
            continue;
        }
        let base: String = heading
            .trim()
            .trim_end_matches('#')
            .trim()
            .chars()
            .filter_map(|ch| {
                if ch.is_alphanumeric() {
                    Some(ch.to_lowercase().next().unwrap_or(ch))
                } else if ch == ' ' || ch == '-' || ch == '_' {
                    Some(if ch == ' ' { '-' } else { ch })
                } else {
                    None
                }
            })
            .collect();
        if base.is_empty() {
            continue;
        }
        let seen = counts.entry(base.clone()).or_insert(0);
        let slug = if *seen == 0 {
            base
        } else {
            format!("{base}-{}", *seen)
        };
        *seen += 1;
        slugs.insert(slug);
    }
    slugs
}

const REPO_PATH_PREFIXES: &[&str] = &[
    ".github/",
    "backend/",
    "cargo-mires/",
    "ecosystem/",
    "examples/",
    "experiments/",
    "mires/",
    "mires-build/",
    "mires-config/",
    "mires-interp/",
    "mires-jir-ssa/",
    "mires-jsast/",
    "mires-link/",
    "mires-macro/",
    "mires-marker-abi/",
    "mires-object/",
    "mires-runtime/",
    "mires-std/",
    "mires-test/",
    "oracle/",
    "packages/",
    "patches/",
    "runtime/",
    "scripts/",
    "structurizer/",
    "targets/",
];

fn is_checked_repo_path(token: &str) -> bool {
    if token.contains('*')
        || token.contains('<')
        || token.contains('>')
        || token.contains('{')
        || token.contains("...")
        || token.contains("::")
    {
        return false;
    }
    REPO_PATH_PREFIXES
        .iter()
        .any(|prefix| token.starts_with(prefix) && token.len() > prefix.len())
}

#[test]
fn claude_uses_the_shared_guide() {
    let guide = fs::read_to_string(root().join("CLAUDE.md")).expect("read CLAUDE.md");
    assert_eq!(guide.trim(), "@AGENTS.md");
}

#[test]
fn local_links_anchors_and_repository_paths_resolve() {
    let mut slug_cache: BTreeMap<PathBuf, BTreeSet<String>> = BTreeMap::new();
    for doc in [
        "README.md",
        "CONTRACT.md",
        "AGENTS.md",
        "backend/AGENTS.md",
        "mires-link/AGENTS.md",
        "runtime/AGENTS.md",
        "examples/apps/README.md",
        "oracle/README.md",
        "scripts/fuzz/README.md",
    ] {
        let path = root().join(doc);
        let dir = path.parent().expect("guide has a parent directory");
        let text = fs::read_to_string(&path).unwrap_or_else(|err| panic!("{doc}: {err}"));
        let mut fence_char: Option<(char, usize)> = None;
        for (idx, line) in text.lines().enumerate() {
            let line_no = idx + 1;
            let trimmed = line.trim_start();
            if let Some((fc, flen)) = fence_char {
                let run = trimmed.chars().take_while(|&c| c == fc).count();
                if run >= flen && trimmed[run..].trim().is_empty() {
                    fence_char = None;
                    continue;
                }
            } else if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
                let fc = trimmed.chars().next().unwrap();
                let flen = trimmed.chars().take_while(|&c| c == fc).count();
                fence_char = Some((fc, flen));
                continue;
            }
            let check = |base: &Path, target: &str| {
                assert!(
                    base.join(target).exists(),
                    "{doc}:{line_no}: missing path {target}",
                );
            };

            if fence_char.is_none() {
                let prose = strip_inline_code(line);
                for link in prose.split("](").skip(1) {
                    let Some(raw) = link.split(')').next() else {
                        continue;
                    };
                    if raw.is_empty() || raw.contains("://") {
                        continue;
                    }
                    let (target, fragment) = match raw.split_once('#') {
                        Some((t, f)) => (t, Some(f)),
                        None => (raw, None),
                    };
                    let target_path = if target.is_empty() {
                        path.clone()
                    } else {
                        check(dir, target);
                        dir.join(target)
                    };
                    if let Some(anchor) = fragment {
                        if target_path.extension().and_then(|e| e.to_str()) == Some("md")
                            && target_path.is_file()
                        {
                            let canonical = target_path
                                .canonicalize()
                                .unwrap_or_else(|_| target_path.clone());
                            let slugs = slug_cache.entry(canonical).or_insert_with(|| {
                                let target_text = fs::read_to_string(&target_path)
                                    .unwrap_or_else(|err| panic!("{doc}:{line_no}: {err}"));
                                github_heading_slugs(&target_text)
                            });
                            assert!(
                                slugs.contains(anchor),
                                "{doc}:{line_no}: missing anchor #{anchor} in {}",
                                target_path.display()
                            );
                        }
                    }
                }
            }

            // Commands and repo-relative paths in these guides resolve from the repository root.
            for token in line.split([' ', '\t', '`', '\'', '"', '(', ')', '=']) {
                let raw = token
                    .trim_start_matches("./")
                    .trim_end_matches(['.', ',', ';', ':']);
                let file = raw.split('#').next().unwrap_or(raw);
                if is_checked_repo_path(file) {
                    check(root(), file);
                }
            }
        }
        assert!(fence_char.is_none(), "{doc}: unterminated code block");
    }
}
