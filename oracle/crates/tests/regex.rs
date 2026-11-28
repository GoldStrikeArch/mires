use regex::Regex;

#[test]
fn regex_match_captures_and_unicode() {
    let re = Regex::new(r"(?P<year>\d{4})-(?P<month>\d{2})-(?P<day>\d{2})").unwrap();
    let caps = re.captures("date: 2026-11-28!").unwrap();
    assert_eq!(&caps["year"], "2026");
    assert_eq!(&caps["month"], "11");
    assert_eq!(&caps["day"], "28");

    let word = Regex::new(r"\p{L}+").unwrap();
    let words: Vec<_> = word.find_iter("café 42 naïve").map(|m| m.as_str()).collect();
    assert_eq!(words, vec!["café", "naïve"]);
}
