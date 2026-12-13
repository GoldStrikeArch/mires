#![forbid(unsafe_code)]

//! Line-by-line differential self-host test suite parsing, visiting,
//! pretty-printing, and roundtripping `mires`'s own Rust source files with
//! `syn` + `prettyplease`.

use mires_oracle_syn_selfhost::{
    AstMetrics, CORPUS, analyze_and_verify_file, fnv1a_64, run_and_emit_file, sha256_hex,
};

#[test]
fn selfhost_mires_object_ident() {
    run_and_emit_file("mires_object_ident");
}

#[test]
fn selfhost_mires_object_manifest() {
    run_and_emit_file("mires_object_manifest");
}

#[test]
fn selfhost_mires_object_index_vec() {
    run_and_emit_file("mires_object_index_vec");
}

#[test]
fn selfhost_mires_object_jir_semantic() {
    run_and_emit_file("mires_object_jir_semantic");
}

#[test]
fn selfhost_mires_jsast_ptr() {
    run_and_emit_file("mires_jsast_ptr");
}

#[test]
fn selfhost_mires_jsast_host() {
    run_and_emit_file("mires_jsast_host");
}

#[test]
fn selfhost_mires_jsast_ast() {
    run_and_emit_file("mires_jsast_ast");
}

#[test]
fn selfhost_structurizer_dom() {
    run_and_emit_file("structurizer_dom");
}

#[test]
fn selfhost_structurizer_region() {
    run_and_emit_file("structurizer_region");
}

#[test]
fn selfhost_structurizer_emit() {
    run_and_emit_file("structurizer_emit");
}

#[test]
fn selfhost_mires_interp_lib() {
    run_and_emit_file("mires_interp_lib");
}

#[test]
fn selfhost_mires_interp_value() {
    run_and_emit_file("mires_interp_value");
}

#[test]
fn selfhost_mires_interp_heap() {
    run_and_emit_file("mires_interp_heap");
}

#[test]
fn selfhost_mires_std_panic() {
    run_and_emit_file("mires_std_panic");
}

#[test]
fn selfhost_mires_std_time() {
    run_and_emit_file("mires_std_time");
}

#[test]
fn selfhost_mires_std_sync_once_lock() {
    run_and_emit_file("mires_std_sync_once_lock");
}

#[test]
fn selfhost_fixture_syntax_stress() {
    let report = run_and_emit_file("fixture_syntax_stress");
    assert!(report.parsed_metrics.fns >= 8);
    assert!(report.parsed_metrics.traits >= 1);
    assert!(report.parsed_metrics.structs >= 1);
    assert!(report.parsed_metrics.impls >= 1);
    assert!(report.parsed_metrics.macros >= 6);
    assert!(report.parsed_metrics.attrs >= 10);
    assert!(report.parsed_metrics.pats >= 20);
}

#[test]
fn selfhost_error_diagnostics_and_spans() {
    let invalid_cases: &[(&str, &str)] = &[
        (
            "unclosed_brace",
            "fn broken(x: i32) -> i32 {\n    let y = x + 1;\n",
        ),
        (
            "missing_semicolon",
            "fn bad() {\n    let a = 1\n    let b = 2;\n}\n",
        ),
        ("bad_generics", "struct Oops<T, const N: > { x: T }\n"),
        ("unexpected_token", "impl Foo for {\n    fn bar() {}\n}\n"),
        ("unterminated_string", "const S: &str = \"hello\nworld;\n"),
        (
            "bad_pattern",
            "fn p(x: i32) {\n    match x { 1 | => {} }\n}\n",
        ),
    ];

    for &(case_name, src) in invalid_cases {
        let err = syn::parse_file(src).expect_err(&format!(
            "expected syntax error for invalid case {case_name}"
        ));
        let msg = err.to_string();
        assert!(!msg.is_empty(), "empty error message for {case_name}");
        let start = err.span().start();
        println!(
            "ERR|{case_name}|line={}|col={}|msg={msg}",
            start.line, start.column
        );
    }
}

#[test]
fn selfhost_corpus_summary() {
    let mut total_src_bytes = 0usize;
    let mut total_src_lines = 0usize;
    let mut total_fmt_bytes = 0usize;
    let mut total_fmt_lines = 0usize;
    let mut total_metrics = AstMetrics::default();
    let mut direct_eq_count = 0usize;
    let mut manifest_buf = String::new();

    for entry in CORPUS {
        let report = analyze_and_verify_file(entry);
        total_src_bytes += report.src_bytes;
        total_src_lines += report.src_lines;
        total_fmt_bytes += report.fmt_bytes;
        total_fmt_lines += report.fmt_lines;
        total_metrics.add_assign(&report.parsed_metrics);
        if report.direct_ast_eq {
            direct_eq_count += 1;
        }
        manifest_buf.push_str(report.path);
        manifest_buf.push(':');
        manifest_buf.push_str(&report.fmt_sha256);
        manifest_buf.push('\n');
    }

    assert!(
        total_src_bytes >= 150_000,
        "corpus too small: {total_src_bytes} bytes"
    );

    let corpus_sha256 = sha256_hex(manifest_buf.as_bytes());
    let corpus_fnv64 = fnv1a_64(manifest_buf.as_bytes());
    println!(
        "SUMMARY|files={}|src_bytes={}|src_lines={}|fmt_bytes={}|fmt_lines={}|direct_ast_eq={}/{}|corpus_sha256={}|corpus_fnv64={:016x}",
        CORPUS.len(),
        total_src_bytes,
        total_src_lines,
        total_fmt_bytes,
        total_fmt_lines,
        direct_eq_count,
        CORPUS.len(),
        corpus_sha256,
        corpus_fnv64,
    );
    println!("SUMMARY_AST|{}", total_metrics.format_fields());
}
