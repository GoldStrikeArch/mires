use glob::Pattern;

#[test]
fn glob_pattern_matching() {
    let pat = Pattern::new("src/**/test_?.rs").unwrap();
    assert!(pat.matches("src/foo/bar/test_1.rs"));
    assert!(pat.matches("src/test_a.rs"));
    assert!(!pat.matches("src/foo/test_12.rs"));
    let escaped = Pattern::escape("a[b]*c?");
    assert!(Pattern::new(&escaped).unwrap().matches("a[b]*c?"));
}
