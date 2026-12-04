use jiff::civil::{date, time};
use jiff::tz::TimeZone;
use jiff::{Timestamp, ToSpan, Zoned};

#[test]
fn jiff_civil_timestamp_bundled_tzdb_and_dst() {
    let d = date(2026, 6, 15);
    let t = time(14, 30, 0, 0);
    let dt = d.to_datetime(t);
    assert_eq!(dt.to_string(), "2026-06-15T14:30:00");

    let next_week = dt.checked_add(7.days().hours(2)).unwrap();
    assert_eq!(next_week.to_string(), "2026-06-22T16:30:00");

    // Bundled IANA tzdb works cleanly in alloc-only mode on mires32-unwind.
    let ny = TimeZone::get("America/New_York").expect("bundled tzdb America/New_York");
    let tokyo = TimeZone::get("Asia/Tokyo").expect("bundled tzdb Asia/Tokyo");

    // Summer EDT (-04:00) vs Winter EST (-05:00) DST verification.
    let summer = ny.to_zoned(date(2026, 7, 1).at(12, 0, 0, 0)).unwrap();
    let winter = ny.to_zoned(date(2026, 1, 15).at(12, 0, 0, 0)).unwrap();
    assert_eq!(summer.offset().seconds(), -4 * 3600);
    assert_eq!(winter.offset().seconds(), -5 * 3600);

    let in_tokyo = summer.with_time_zone(tokyo);
    assert_eq!(in_tokyo.offset().seconds(), 9 * 3600);
    assert_eq!(in_tokyo.date(), date(2026, 7, 2));
    assert_eq!(in_tokyo.hour(), 1);

    // RFC 9557 zoned timestamp parse & roundtrip.
    let z: Zoned = "2026-03-08T01:30:00-05:00[America/New_York]"
        .parse()
        .unwrap();
    // Spring-forward DST jump: +1 hour lands at 03:30 EDT.
    let jumped = z.checked_add(1.hour()).unwrap();
    assert_eq!(jumped.hour(), 3);
    assert_eq!(jumped.minute(), 30);
    assert_eq!(jumped.offset().seconds(), -4 * 3600);

    let ts: Timestamp = "2026-06-15T10:34:56Z".parse().unwrap();
    assert_eq!(ts.as_second(), 1_781_519_696);
}
