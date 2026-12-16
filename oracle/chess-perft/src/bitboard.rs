#![forbid(unsafe_code)]

//! 64-bit bitboard representation (`a1 = 0`, `h1 = 7`, `a8 = 56`, `h8 = 63`)
//! with `const fn` precomputed attack tables and ray-based sliding attacks.

pub const FILE_A: u64 = 0x0101_0101_0101_0101;
pub const FILE_H: u64 = 0x8080_8080_8080_8080;
pub const NOT_FILE_A: u64 = !FILE_A;
pub const NOT_FILE_H: u64 = !FILE_H;

pub const RANK_1: u64 = 0x0000_0000_0000_00FF;
pub const RANK_2: u64 = 0x0000_0000_0000_FF00;
pub const RANK_4: u64 = 0x0000_0000_FF00_0000;
pub const RANK_5: u64 = 0x0000_00FF_0000_0000;
pub const RANK_7: u64 = 0x00FF_0000_0000_0000;
pub const RANK_8: u64 = 0xFF00_0000_0000_0000;

pub const DIR_N: usize = 0;
pub const DIR_E: usize = 1;
pub const DIR_NE: usize = 2;
pub const DIR_NW: usize = 3;
pub const DIR_S: usize = 4;
pub const DIR_W: usize = 5;
pub const DIR_SE: usize = 6;
pub const DIR_SW: usize = 7;

#[inline]
pub const fn sq_bb(sq: usize) -> u64 {
    1u64 << sq
}

#[inline]
pub const fn file_of(sq: usize) -> usize {
    sq & 7
}

#[inline]
pub const fn rank_of(sq: usize) -> usize {
    sq >> 3
}

#[inline]
pub const fn make_sq(file: usize, rank: usize) -> usize {
    (rank << 3) | file
}

pub fn sq_name(sq: usize) -> [u8; 2] {
    [b'a' + (sq & 7) as u8, b'1' + (sq >> 3) as u8]
}

pub fn parse_sq(s: &str) -> Result<usize, String> {
    let b = s.as_bytes();
    if b.len() != 2 || !(b'a'..=b'h').contains(&b[0]) || !(b'1'..=b'8').contains(&b[1]) {
        return Err(format!("invalid square '{s}'"));
    }
    Ok(make_sq((b[0] - b'a') as usize, (b[1] - b'1') as usize))
}

const fn compute_knight_attacks() -> [u64; 64] {
    const OFFSETS: [(i32, i32); 8] = [
        (-2, -1),
        (-2, 1),
        (-1, -2),
        (-1, 2),
        (1, -2),
        (1, 2),
        (2, -1),
        (2, 1),
    ];
    let mut table = [0u64; 64];
    let mut sq = 0usize;
    while sq < 64 {
        let f = (sq & 7) as i32;
        let r = (sq >> 3) as i32;
        let mut mask = 0u64;
        let mut i = 0;
        while i < 8 {
            let nf = f + OFFSETS[i].0;
            let nr = r + OFFSETS[i].1;
            if nf >= 0 && nf < 8 && nr >= 0 && nr < 8 {
                mask |= 1u64 << ((nr as usize) * 8 + (nf as usize));
            }
            i += 1;
        }
        table[sq] = mask;
        sq += 1;
    }
    table
}

const fn compute_king_attacks() -> [u64; 64] {
    const OFFSETS: [(i32, i32); 8] = [
        (-1, -1),
        (-1, 0),
        (-1, 1),
        (0, -1),
        (0, 1),
        (1, -1),
        (1, 0),
        (1, 1),
    ];
    let mut table = [0u64; 64];
    let mut sq = 0usize;
    while sq < 64 {
        let f = (sq & 7) as i32;
        let r = (sq >> 3) as i32;
        let mut mask = 0u64;
        let mut i = 0;
        while i < 8 {
            let nf = f + OFFSETS[i].0;
            let nr = r + OFFSETS[i].1;
            if nf >= 0 && nf < 8 && nr >= 0 && nr < 8 {
                mask |= 1u64 << ((nr as usize) * 8 + (nf as usize));
            }
            i += 1;
        }
        table[sq] = mask;
        sq += 1;
    }
    table
}

const fn compute_pawn_attacks() -> [u64; 128] {
    let mut table = [0u64; 128];
    let mut sq = 0usize;
    while sq < 64 {
        let b = 1u64 << sq;
        // White pawns attack north-west (+7, not from file A) and north-east (+9, not from file H).
        table[sq] = ((b & NOT_FILE_A) << 7) | ((b & NOT_FILE_H) << 9);
        // Black pawns attack south-east (-7, not from file H) and south-west (-9, not from file A).
        table[64 + sq] = ((b & NOT_FILE_H) >> 7) | ((b & NOT_FILE_A) >> 9);
        sq += 1;
    }
    table
}

const fn compute_ray_attacks() -> [u64; 512] {
    const DIRS: [(i32, i32); 8] = [
        (0, 1),   // N  (+8)
        (1, 0),   // E  (+1)
        (1, 1),   // NE (+9)
        (-1, 1),  // NW (+7)
        (0, -1),  // S  (-8)
        (-1, 0),  // W  (-1)
        (1, -1),  // SE (-7)
        (-1, -1), // SW (-9)
    ];
    let mut table = [0u64; 512];
    let mut d = 0usize;
    while d < 8 {
        let (df, dr) = DIRS[d];
        let mut sq = 0usize;
        while sq < 64 {
            let mut f = (sq & 7) as i32 + df;
            let mut r = (sq >> 3) as i32 + dr;
            let mut mask = 0u64;
            while f >= 0 && f < 8 && r >= 0 && r < 8 {
                mask |= 1u64 << ((r as usize) * 8 + (f as usize));
                f += df;
                r += dr;
            }
            table[d * 64 + sq] = mask;
            sq += 1;
        }
        d += 1;
    }
    table
}

const fn compute_combined_rays(dirs: [usize; 4]) -> [u64; 64] {
    let mut table = [0u64; 64];
    let mut sq = 0usize;
    while sq < 64 {
        table[sq] = RAY_ATTACKS[dirs[0] * 64 + sq]
            | RAY_ATTACKS[dirs[1] * 64 + sq]
            | RAY_ATTACKS[dirs[2] * 64 + sq]
            | RAY_ATTACKS[dirs[3] * 64 + sq];
        sq += 1;
    }
    table
}

pub static KNIGHT_ATTACKS: [u64; 64] = compute_knight_attacks();
pub static KING_ATTACKS: [u64; 64] = compute_king_attacks();
pub static PAWN_ATTACKS: [u64; 128] = compute_pawn_attacks();
pub static RAY_ATTACKS: [u64; 512] = compute_ray_attacks();
pub static ORTHO_RAYS: [u64; 64] = compute_combined_rays([DIR_N, DIR_E, DIR_S, DIR_W]);
pub static DIAG_RAYS: [u64; 64] = compute_combined_rays([DIR_NE, DIR_NW, DIR_SE, DIR_SW]);

#[inline]
fn positive_ray_attacks(dir: usize, sq: usize, occ: u64) -> u64 {
    let base = dir * 64;
    let mut attacks = RAY_ATTACKS[base + sq];
    let blockers = attacks & occ;
    if blockers != 0 {
        let first = blockers.trailing_zeros() as usize;
        attacks ^= RAY_ATTACKS[base + first];
    }
    attacks
}

#[inline]
fn negative_ray_attacks(dir: usize, sq: usize, occ: u64) -> u64 {
    let base = dir * 64;
    let mut attacks = RAY_ATTACKS[base + sq];
    let blockers = attacks & occ;
    if blockers != 0 {
        let first = 63 - blockers.leading_zeros() as usize;
        attacks ^= RAY_ATTACKS[base + first];
    }
    attacks
}

#[inline]
pub fn rook_attacks(sq: usize, occ: u64) -> u64 {
    positive_ray_attacks(DIR_N, sq, occ)
        | positive_ray_attacks(DIR_E, sq, occ)
        | negative_ray_attacks(DIR_S, sq, occ)
        | negative_ray_attacks(DIR_W, sq, occ)
}

#[inline]
pub fn bishop_attacks(sq: usize, occ: u64) -> u64 {
    positive_ray_attacks(DIR_NE, sq, occ)
        | positive_ray_attacks(DIR_NW, sq, occ)
        | negative_ray_attacks(DIR_SE, sq, occ)
        | negative_ray_attacks(DIR_SW, sq, occ)
}

#[inline]
pub fn queen_attacks(sq: usize, occ: u64) -> u64 {
    rook_attacks(sq, occ) | bishop_attacks(sq, occ)
}

#[inline]
pub fn diag_slider_attacks_sq(sq: usize, occ: u64, sliders: u64) -> bool {
    if (DIAG_RAYS[sq] & sliders) == 0 {
        return false;
    }
    if (RAY_ATTACKS[DIR_NE * 64 + sq] & sliders) != 0
        && (positive_ray_attacks(DIR_NE, sq, occ) & sliders) != 0
    {
        return true;
    }
    if (RAY_ATTACKS[DIR_NW * 64 + sq] & sliders) != 0
        && (positive_ray_attacks(DIR_NW, sq, occ) & sliders) != 0
    {
        return true;
    }
    if (RAY_ATTACKS[DIR_SE * 64 + sq] & sliders) != 0
        && (negative_ray_attacks(DIR_SE, sq, occ) & sliders) != 0
    {
        return true;
    }
    (RAY_ATTACKS[DIR_SW * 64 + sq] & sliders) != 0
        && (negative_ray_attacks(DIR_SW, sq, occ) & sliders) != 0
}

#[inline]
pub fn ortho_slider_attacks_sq(sq: usize, occ: u64, sliders: u64) -> bool {
    if (ORTHO_RAYS[sq] & sliders) == 0 {
        return false;
    }
    if (RAY_ATTACKS[DIR_N * 64 + sq] & sliders) != 0
        && (positive_ray_attacks(DIR_N, sq, occ) & sliders) != 0
    {
        return true;
    }
    if (RAY_ATTACKS[DIR_E * 64 + sq] & sliders) != 0
        && (positive_ray_attacks(DIR_E, sq, occ) & sliders) != 0
    {
        return true;
    }
    if (RAY_ATTACKS[DIR_S * 64 + sq] & sliders) != 0
        && (negative_ray_attacks(DIR_S, sq, occ) & sliders) != 0
    {
        return true;
    }
    (RAY_ATTACKS[DIR_W * 64 + sq] & sliders) != 0
        && (negative_ray_attacks(DIR_W, sq, occ) & sliders) != 0
}

pub struct BitIter(pub u64);

impl Iterator for BitIter {
    type Item = usize;

    #[inline]
    fn next(&mut self) -> Option<usize> {
        let bb = self.0;
        if bb == 0 {
            return None;
        }
        let sq = bb.trailing_zeros() as usize;
        self.0 = bb & (bb - 1);
        Some(sq)
    }
}
