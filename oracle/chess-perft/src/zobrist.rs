#![forbid(unsafe_code)]

//! Deterministic SplitMix64-generated Zobrist hashing keys for incremental
//! position hashing and full-board hash consistency verification.

pub struct ZobristKeys {
    pub piece_sq: [u64; 768],
    pub side_to_move: u64,
    pub castling: [u64; 16],
    pub ep_file: [u64; 8],
}

const fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

const fn build_zobrist_keys() -> ZobristKeys {
    let mut seed = 0x2026_C4E5_5101_0001u64;
    let mut piece_sq = [0u64; 768];
    let mut i = 0usize;
    while i < 768 {
        piece_sq[i] = splitmix64(&mut seed);
        i += 1;
    }
    let side_to_move = splitmix64(&mut seed);
    let mut castling = [0u64; 16];
    let mut c = 0usize;
    while c < 16 {
        castling[c] = splitmix64(&mut seed);
        c += 1;
    }
    let mut ep_file = [0u64; 8];
    let mut f = 0usize;
    while f < 8 {
        ep_file[f] = splitmix64(&mut seed);
        f += 1;
    }
    ZobristKeys {
        piece_sq,
        side_to_move,
        castling,
        ep_file,
    }
}

pub static ZOBRIST: ZobristKeys = build_zobrist_keys();

#[inline]
pub const fn mix_hash64(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    x ^= x >> 33;
    x = x.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
    x ^ (x >> 33)
}
