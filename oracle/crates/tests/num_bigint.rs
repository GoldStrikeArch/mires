use num_bigint::BigUint;

#[test]
fn biguint_factorial_pow_and_modpow() {
    let mut fact = BigUint::from(1u32);
    for k in 2..=50u32 {
        fact *= k;
    }
    assert_eq!(
        fact.to_str_radix(10),
        "30414093201713378043612608166064768844377641568960512000000000000"
    );

    let base = BigUint::from(2u32);
    let exp = BigUint::from(128u32);
    let modulus = BigUint::from(1_000_000_007u32);
    let mp = base.modpow(&exp, &modulus);
    assert_eq!(mp, BigUint::from(279632277u32));
}
