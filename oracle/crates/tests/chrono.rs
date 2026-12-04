use chrono::{
    DateTime, Datelike, Duration, FixedOffset, NaiveDate, NaiveDateTime, NaiveTime, TimeDelta,
    TimeZone, Timelike, Utc, Weekday,
};
use serde::{Deserialize, Serialize};

#[derive(Debug, PartialEq, Serialize, Deserialize)]
struct Event {
    title: String,
    at: DateTime<Utc>,
    date: NaiveDate,
}

#[test]
fn parse_format_and_rfc3339() {
    let dt = DateTime::parse_from_rfc3339("2026-06-15T12:34:56.789+02:00").unwrap();
    assert_eq!(dt.year(), 2026);
    assert_eq!(dt.month(), 6);
    assert_eq!(dt.day(), 15);
    assert_eq!(dt.hour(), 12);
    assert_eq!(dt.minute(), 34);
    assert_eq!(dt.second(), 56);
    assert_eq!(dt.weekday(), Weekday::Mon);

    let utc = dt.with_timezone(&Utc);
    assert_eq!(utc.hour(), 10);
    assert_eq!(utc.to_rfc3339(), "2026-06-15T10:34:56.789+00:00");

    // Exercises chrono's `%r` strftime formatter backed by nested static `T_FMT_AMPM`.
    assert_eq!(
        utc.format("%r %Y-%m-%d").to_string(),
        "10:34:56 AM 2026-06-15"
    );
    let pm = Utc.with_ymd_and_hms(2026, 12, 3, 19, 5, 9).unwrap();
    assert_eq!(pm.format("%r").to_string(), "07:05:09 PM");

    let rfc2822 = DateTime::parse_from_rfc2822("Mon, 15 Jun 2026 10:34:56 +0000").unwrap();
    assert_eq!(rfc2822.with_timezone(&Utc).timestamp(), utc.timestamp());
}

#[test]
fn arithmetic_leap_years_and_timezones() {
    let leap = NaiveDate::from_ymd_opt(2024, 2, 29).unwrap();
    assert!(NaiveDate::from_ymd_opt(2025, 2, 29).is_none());
    assert_eq!(leap.succ_opt(), NaiveDate::from_ymd_opt(2024, 3, 1));
    assert_eq!(leap.pred_opt(), NaiveDate::from_ymd_opt(2024, 2, 28));

    let dt = NaiveDateTime::new(leap, NaiveTime::from_hms_opt(23, 50, 0).unwrap());
    let shifted = dt + TimeDelta::minutes(25);
    assert_eq!(
        shifted,
        NaiveDateTime::new(
            NaiveDate::from_ymd_opt(2024, 3, 1).unwrap(),
            NaiveTime::from_hms_opt(0, 15, 0).unwrap()
        )
    );
    assert_eq!(shifted - dt, Duration::seconds(1500));

    let east = FixedOffset::east_opt(5 * 3600 + 30 * 60).unwrap();
    let local = east.from_utc_datetime(&dt);
    assert_eq!(
        local.date_naive(),
        NaiveDate::from_ymd_opt(2024, 3, 1).unwrap()
    );
    assert_eq!(local.hour(), 5);
    assert_eq!(local.minute(), 20);
}

#[test]
fn clock_and_serde_roundtrip() {
    let now = Utc::now();
    // Sanity check real system clock (year >= 2024).
    assert!(now.year() >= 2024, "unexpected Utc::now(): {now}");

    let ev = Event {
        title: "release".into(),
        at: Utc.with_ymd_and_hms(2026, 7, 27, 8, 15, 30).unwrap(),
        date: NaiveDate::from_ymd_opt(2026, 7, 27).unwrap(),
    };
    let json = serde_json::to_string(&ev).unwrap();
    assert!(json.contains("2026-07-27T08:15:30Z"));
    let back: Event = serde_json::from_str(&json).unwrap();
    assert_eq!(back, ev);
}
