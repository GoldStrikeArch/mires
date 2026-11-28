use globset::{Glob, GlobSetBuilder};

#[test]
fn globset_multi_pattern() {
    let mut builder = GlobSetBuilder::new();
    builder.add(Glob::new("*.rs").unwrap());
    builder.add(Glob::new("src/**/*.toml").unwrap());
    builder.add(Glob::new("docs/*.md").unwrap());
    let set = builder.build().unwrap();
    assert_eq!(set.matches("lib.rs"), vec![0]);
    assert_eq!(set.matches("src/a/b/Cargo.toml"), vec![1]);
    assert_eq!(set.matches("docs/guide.md"), vec![2]);
    assert!(set.matches("README.txt").is_empty());
}
