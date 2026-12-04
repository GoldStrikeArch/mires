use rand::distr::weighted::WeightedIndex;
use rand::distr::{Alphanumeric, Bernoulli, Uniform};
use rand::rngs::{SmallRng, StdRng};
use rand::seq::{IndexedRandom, SliceRandom};
use rand::{Rng, SeedableRng};

#[test]
fn deterministic_seeded_small_rng_and_distributions() {
    let mut small_rng = SmallRng::seed_from_u64(0x1234_5678_9abc_def0);
    let mut small_rng2 = SmallRng::seed_from_u64(0x1234_5678_9abc_def0);

    let vals: Vec<u32> = (0..16).map(|_| small_rng.random()).collect();
    let vals2: Vec<u32> = (0..16).map(|_| small_rng2.random()).collect();
    assert_eq!(vals, vals2);

    let uni = Uniform::new_inclusive(10i32, 20i32).unwrap();
    for _ in 0..200 {
        let v = small_rng.sample(uni);
        assert!((10..=20).contains(&v));
    }

    let bern = Bernoulli::new(0.5).unwrap();
    let trues = (0..400).filter(|_| small_rng.sample(bern)).count();
    assert!((140..=260).contains(&trues), "trues={trues}");

    let weights = [10u32, 30, 60];
    let dist = WeightedIndex::new(weights).unwrap();
    let mut counts = [0usize; 3];
    for _ in 0..1000 {
        counts[small_rng.sample(&dist)] += 1;
    }
    assert!(
        counts[2] > counts[1] && counts[1] > counts[0],
        "counts={counts:?}"
    );

    let token: String = (0..24)
        .map(|_| char::from(small_rng.sample(Alphanumeric)))
        .collect();
    assert_eq!(token.len(), 24);
    assert!(token.bytes().all(|b| b.is_ascii_alphanumeric()));
}

#[test]
fn shuffle_choose_and_zero_config_os_csprng() {
    let mut rng = SmallRng::seed_from_u64(999);
    let mut data: Vec<u32> = (0..32).collect();
    data.shuffle(&mut rng);
    assert_ne!(data, (0..32).collect::<Vec<_>>());
    let mut sorted = data.clone();
    sorted.sort_unstable();
    assert_eq!(sorted, (0..32).collect::<Vec<_>>());

    let chosen = *data.choose(&mut rng).unwrap();
    assert!(chosen < 32);

    // Zero-config OS CSPRNG via Mires getrandom custom backend.
    let mut os_rng = SmallRng::from_os_rng();
    let mut buf = [0u8; 64];
    os_rng.fill(&mut buf);
    assert!(buf.iter().any(|&b| b != 0));
    let a: u64 = os_rng.random();
    let b: u64 = os_rng.random();
    assert_ne!(a, b);
}

#[test]
#[ignore = "Compiler bug (MIRES-ECO-004): StdRng/rand_chacha -> ppv-lite86 -> zerocopy::FromBytes::read_from_bytes triggers WeakMap.set invalid key in __rt.box"]
fn std_rng_chacha_seeded() {
    let mut std_rng = StdRng::seed_from_u64(0x1234_5678_9abc_def0);
    let a: u64 = std_rng.random();
    let b: u64 = std_rng.random();
    assert_ne!(a, b);
}
