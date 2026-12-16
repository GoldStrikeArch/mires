#![forbid(unsafe_code)]

//! Recursive `perft` engine, per-move `divide` breakdown, and Zobrist digest accumulator.

use crate::movegen::{generate_pseudo_legal, MoveStack};
use crate::position::Position;
use crate::zobrist::mix_hash64;

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct PerftStats {
    pub nodes: u64,
    pub captures: u64,
    pub en_passant: u64,
    pub castles: u64,
    pub promotions: u64,
    pub checks: u64,
    pub hash_digest: u64,
}

impl PerftStats {
    #[inline]
    pub fn add_assign(&mut self, other: &PerftStats) {
        self.nodes += other.nodes;
        self.captures += other.captures;
        self.en_passant += other.en_passant;
        self.castles += other.castles;
        self.promotions += other.promotions;
        self.checks += other.checks;
        self.hash_digest = self.hash_digest.wrapping_add(other.hash_digest);
    }
}

fn perft_inner(
    pos: &mut Position,
    stack: &mut MoveStack,
    depth: u32,
    verify_invariants: bool,
    stats: &mut PerftStats,
) {
    let start = stack.len();
    generate_pseudo_legal(pos, stack);
    let end = stack.len();

    if depth == 1 {
        for idx in start..end {
            let mv = stack.get(idx);
            let (undo, legal) = pos.make_move(mv);
            if legal {
                if verify_invariants {
                    pos.assert_invariants();
                }
                stats.nodes += 1;
                if mv.is_capture() {
                    stats.captures += 1;
                }
                if mv.is_ep() {
                    stats.en_passant += 1;
                }
                if mv.is_castle() {
                    stats.castles += 1;
                }
                if mv.is_promotion() {
                    stats.promotions += 1;
                }
                if pos.in_check(pos.side) {
                    stats.checks += 1;
                }
                stats.hash_digest = stats.hash_digest.wrapping_add(mix_hash64(pos.hash));
            }
            pos.unmake_move(mv, undo);
            if verify_invariants && legal {
                pos.assert_invariants();
            }
        }
        stack.truncate(start);
        return;
    }

    for idx in start..end {
        let mv = stack.get(idx);
        let (undo, legal) = pos.make_move(mv);
        if legal {
            if verify_invariants {
                pos.assert_invariants();
            }
            perft_inner(pos, stack, depth - 1, verify_invariants, stats);
        }
        pos.unmake_move(mv, undo);
        if verify_invariants && legal {
            pos.assert_invariants();
        }
    }
    stack.truncate(start);
}

pub fn perft(pos: &mut Position, depth: u32, verify_invariants: bool) -> PerftStats {
    if depth == 0 {
        return PerftStats {
            nodes: 1,
            hash_digest: mix_hash64(pos.hash),
            ..PerftStats::default()
        };
    }
    let mut stack = MoveStack::new();
    let mut stats = PerftStats::default();
    perft_inner(pos, &mut stack, depth, verify_invariants, &mut stats);
    stats
}

pub fn perft_divide(
    pos: &mut Position,
    depth: u32,
    verify_invariants: bool,
) -> (PerftStats, Vec<(String, PerftStats)>) {
    assert!(depth >= 1, "perft_divide requires depth >= 1");
    let mut stack = MoveStack::new();
    generate_pseudo_legal(pos, &mut stack);
    let end = stack.len();
    let mut entries: Vec<(String, PerftStats)> = Vec::new();
    let mut total = PerftStats::default();

    for idx in 0..end {
        let mv = stack.get(idx);
        let (undo, legal) = pos.make_move(mv);
        if legal {
            if verify_invariants {
                pos.assert_invariants();
            }
            let mut sub = PerftStats::default();
            if depth == 1 {
                sub.nodes = 1;
                sub.captures = u64::from(mv.is_capture());
                sub.en_passant = u64::from(mv.is_ep());
                sub.castles = u64::from(mv.is_castle());
                sub.promotions = u64::from(mv.is_promotion());
                sub.checks = u64::from(pos.in_check(pos.side));
                sub.hash_digest = mix_hash64(pos.hash);
            } else {
                perft_inner(pos, &mut stack, depth - 1, verify_invariants, &mut sub);
            }
            total.add_assign(&sub);
            entries.push((mv.to_uci(), sub));
        }
        pos.unmake_move(mv, undo);
        if verify_invariants && legal {
            pos.assert_invariants();
        }
    }

    entries.sort_by(|a, b| a.0.cmp(&b.0));
    (total, entries)
}

pub fn fnv1a_step(mut acc: u64, val: u64) -> u64 {
    acc ^= val;
    acc.wrapping_mul(0x100_0000_01B3)
}
