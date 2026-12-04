use subtle::{
    Choice, ConditionallyNegatable, ConditionallySelectable, ConstantTimeEq, ConstantTimeGreater,
    ConstantTimeLess, CtOption,
};

#[test]
fn constant_time_ops_and_ct_option() {
    let t = Choice::from(1u8);
    let f = Choice::from(0u8);
    assert!(bool::from(t));
    assert!(!bool::from(f));
    assert_eq!(bool::from(t & f), false);
    assert_eq!(bool::from(t | f), true);
    assert_eq!(bool::from(!t), false);

    assert!(bool::from(42u64.ct_eq(&42u64)));
    assert!(!bool::from(42u64.ct_eq(&43u64)));
    assert!(bool::from(10u32.ct_lt(&20u32)));
    assert!(bool::from(20u32.ct_gt(&10u32)));

    assert!(bool::from(b"secret-key"[..].ct_eq(b"secret-key")));
    assert!(!bool::from(b"secret-key"[..].ct_eq(b"secret-kez")));

    assert_eq!(u64::conditional_select(&100, &200, f), 100);
    assert_eq!(u64::conditional_select(&100, &200, t), 200);

    let mut x = 15i32;
    x.conditional_negate(f);
    assert_eq!(x, 15);
    x.conditional_negate(t);
    assert_eq!(x, -15);

    let some = CtOption::new(77u32, t);
    let none = CtOption::new(77u32, f);
    assert_eq!(Option::<u32>::from(some), Some(77));
    assert_eq!(Option::<u32>::from(none), None);
    assert_eq!(none.unwrap_or(99), 99);
}
