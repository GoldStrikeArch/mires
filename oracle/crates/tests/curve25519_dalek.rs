use curve25519_dalek::constants::{ED25519_BASEPOINT_POINT, RISTRETTO_BASEPOINT_POINT};
use curve25519_dalek::edwards::EdwardsPoint;
use curve25519_dalek::ristretto::{CompressedRistretto, RistrettoPoint};
use curve25519_dalek::scalar::Scalar;
use curve25519_dalek::traits::MultiscalarMul;

#[test]
fn edwards_and_ristretto_group_laws() {
    let a = Scalar::from(123_456_789u64);
    let b = Scalar::from(987_654_321u64);

    // Commutativity and distributivity on Edwards curve.
    let pa = ED25519_BASEPOINT_POINT * a;
    let pb = ED25519_BASEPOINT_POINT * b;
    assert_eq!(pa * b, pb * a);
    assert_eq!(pa + pb, ED25519_BASEPOINT_POINT * (a + b));

    // Compress / decompress roundtrip.
    let comp = pa.compress();
    assert_eq!(comp.decompress().unwrap(), pa);

    // Multiscalar multiplication matches naive sum.
    let c = Scalar::from(42u64);
    let msm = EdwardsPoint::multiscalar_mul([a, b, c], [ED25519_BASEPOINT_POINT, pa, pb]);
    let naive = ED25519_BASEPOINT_POINT * a + pa * b + pb * c;
    assert_eq!(msm, naive);

    // Montgomery X25519 projection consistency.
    let ma = pa.to_montgomery();
    let mb = pb.to_montgomery();
    assert_eq!(ma * b, mb * a);

    // Ristretto255 prime-order group ops + compress/decompress.
    let ra = RISTRETTO_BASEPOINT_POINT * a;
    let rb = RISTRETTO_BASEPOINT_POINT * b;
    assert_eq!(ra * b, rb * a);
    let rc: CompressedRistretto = (ra + rb).compress();
    let rt: RistrettoPoint = rc.decompress().unwrap();
    assert_eq!(rt, RISTRETTO_BASEPOINT_POINT * (a + b));
}
