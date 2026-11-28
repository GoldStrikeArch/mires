use aho_corasick::{AhoCorasick, AhoCorasickBuilder, AhoCorasickKind, MatchKind};

#[test]
fn aho_corasick_find_replace_and_all_kinds() {
    let patterns = &["apple", "maple", "Snapple"];
    let haystack = "Nobody likes maple in their apple flavored Snapple.";
    let ac = AhoCorasick::new(patterns).unwrap();
    let matches: Vec<_> = ac.find_iter(haystack).map(|m| (m.pattern().as_usize(), m.start(), m.end())).collect();
    assert_eq!(matches, vec![(1, 13, 18), (0, 28, 33), (2, 43, 50)]);
    let replaced = ac.replace_all(haystack, &["pear", "oak", "juice"]);
    assert_eq!(replaced, "Nobody likes oak in their pear flavored juice.");

    let many = &[
        "apple", "maple", "Snapple", "banana", "bandana", "orange", "grape",
        "grapefruit", "watermelon", "melon", "pineapple", "peach", "pear",
        "cherry", "berry", "strawberry", "blueberry", "blackberry", "kiwi",
    ];
    let text = "Nobody likes maple in their apple flavored Snapple, nor banana bandana or grapefruit strawberry pie.";
    for kind in [AhoCorasickKind::NoncontiguousNFA, AhoCorasickKind::ContiguousNFA, AhoCorasickKind::DFA] {
        for mk in [MatchKind::Standard, MatchKind::LeftmostFirst, MatchKind::LeftmostLongest] {
            let engine = AhoCorasickBuilder::new().kind(Some(kind)).match_kind(mk).build(many).unwrap();
            assert!(engine.find_iter(text).count() >= 6);
        }
    }
}
