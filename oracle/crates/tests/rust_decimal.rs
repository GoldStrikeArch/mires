use rust_decimal::Decimal;
use std::str::FromStr;

#[test]
fn exact_decimal_arithmetic_and_rounding() {
    let a = Decimal::from_str("0.1").unwrap();
    let b = Decimal::from_str("0.2").unwrap();
    assert_eq!((a + b).to_string(), "0.3");

    let price = Decimal::from_str("19.99").unwrap();
    let qty = Decimal::from(3);
    let tax = Decimal::from_str("0.0825").unwrap();
    let total = (price * qty * (Decimal::ONE + tax)).round_dp(2);
    assert_eq!(total.to_string(), "64.92");

    let div = Decimal::from(10) / Decimal::from(4);
    assert_eq!(div.normalize().to_string(), "2.5");
}
