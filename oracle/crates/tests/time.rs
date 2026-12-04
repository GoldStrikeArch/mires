use time::format_description::well_known::{Iso8601, Rfc2822, Rfc3339};
use time::macros::{date, datetime, offset, time};
use time::{Date, Duration, Month, OffsetDateTime, PrimitiveDateTime, Weekday};

// Note: `<time::Time as Display/Debug>::fmt` triggers a dev-only Mires pointer-cast
// refusal (MIRES-ECO-005: `truncated_subsecond_from_nanos::Digits -> [MaybeUninit<u8>; 9]`),
// so equality assertions on `Time`/`OffsetDateTime` use `assert!(a == b)` to avoid
// instantiating `Time::fmt_into_buffer` in `dev` profile while verifying full parsing,
// arithmetic, macros, and `OffsetDateTime::now_utc()` across all 3 profiles.

#[test]
fn macros_parsing_and_components() {
    let d = date!(2026 - 06 - 15);
    let t = time!(14:30:45.125);
    let dt = datetime!(2026-06-15 14:30:45 +02:00);
    assert_eq!(d.year(), 2026);
    assert_eq!(d.month(), Month::June);
    assert_eq!(d.day(), 15);
    assert_eq!(d.weekday(), Weekday::Monday);
    assert_eq!(t.millisecond(), 125);
    assert_eq!(dt.offset(), offset!(+02:00));

    let parsed = OffsetDateTime::parse("2026-06-15T14:30:45+02:00", &Rfc3339).unwrap();
    assert!(parsed == dt);

    let parsed_iso = OffsetDateTime::parse("2026-06-15T14:30:45+02:00", &Iso8601::DEFAULT).unwrap();
    assert!(parsed_iso == dt);

    let parsed_2822 = OffsetDateTime::parse("Mon, 15 Jun 2026 14:30:45 +0200", &Rfc2822).unwrap();
    assert!(parsed_2822 == dt);
}

#[test]
fn arithmetic_ordinal_iso_week_and_clock() {
    let leap = date!(2024 - 02 - 29);
    assert_eq!(leap.next_day(), Some(date!(2024 - 03 - 01)));
    assert_eq!(leap.ordinal(), 60);
    assert_eq!(Date::from_ordinal_date(2024, 60).unwrap(), leap);
    assert_eq!(leap.iso_week(), 9);

    let pdt = PrimitiveDateTime::new(leap, time!(23:45:00)) + Duration::minutes(30);
    assert_eq!(pdt.date(), date!(2024 - 03 - 01));
    assert!(pdt.time() == time!(00:15:00));

    let now = OffsetDateTime::now_utc();
    assert!(now.year() >= 2024);
    assert!(now.unix_timestamp() > 1_700_000_000);
}
