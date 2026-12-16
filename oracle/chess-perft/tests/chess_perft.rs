#![forbid(unsafe_code)]

use mires_oracle_chess_perft::perft::{fnv1a_step, perft, perft_divide, PerftStats};
use mires_oracle_chess_perft::position::Position;

struct ExpectedDepth {
    depth: u32,
    nodes: u64,
    captures: Option<u64>,
    en_passant: Option<u64>,
    castles: Option<u64>,
    promotions: Option<u64>,
    checks: Option<u64>,
}

fn run_position_suite(
    suite_tag: &str,
    fen: &str,
    depths: &[ExpectedDepth],
    verify_invariants_up_to: u32,
) {
    let mut pos = Position::from_fen(fen).expect("valid canonical FEN");
    let orig = pos.clone();
    assert_eq!(pos.to_fen(), fen, "FEN roundtrip mismatch for {suite_tag}");

    let mut total_nodes = 0u64;
    let mut checks_count = 0u64;
    let mut digest = 0xcbf2_9ce4_8422_2325u64;
    let max_depth = depths.iter().map(|d| d.depth).max().unwrap_or(0);

    for exp in depths {
        let verify_inv = exp.depth <= verify_invariants_up_to;
        let (stats, divide_entries) = if exp.depth == max_depth {
            let (tot, entries) = perft_divide(&mut pos, exp.depth, verify_inv);
            (tot, Some(entries))
        } else {
            (perft(&mut pos, exp.depth, verify_inv), None)
        };

        assert_eq!(
            pos, orig,
            "position corrupted after unmake in {suite_tag} d{}",
            exp.depth
        );
        pos.assert_invariants();

        assert_eq!(
            stats.nodes, exp.nodes,
            "{suite_tag} depth {} nodes mismatch",
            exp.depth
        );
        checks_count += 1;

        if let Some(c) = exp.captures {
            assert_eq!(
                stats.captures, c,
                "{suite_tag} depth {} captures mismatch",
                exp.depth
            );
            checks_count += 1;
        }
        if let Some(ep) = exp.en_passant {
            assert_eq!(
                stats.en_passant, ep,
                "{suite_tag} depth {} ep mismatch",
                exp.depth
            );
            checks_count += 1;
        }
        if let Some(ca) = exp.castles {
            assert_eq!(
                stats.castles, ca,
                "{suite_tag} depth {} castles mismatch",
                exp.depth
            );
            checks_count += 1;
        }
        if let Some(pr) = exp.promotions {
            assert_eq!(
                stats.promotions, pr,
                "{suite_tag} depth {} promotions mismatch",
                exp.depth
            );
            checks_count += 1;
        }
        if let Some(ch) = exp.checks {
            assert_eq!(
                stats.checks, ch,
                "{suite_tag} depth {} checks mismatch",
                exp.depth
            );
            checks_count += 1;
        }

        println!(
            "POS|{suite_tag}|depth={}|nodes={}|captures={}|ep={}|castles={}|promotions={}|checks={}|zobrist=0x{:016x}",
            exp.depth,
            stats.nodes,
            stats.captures,
            stats.en_passant,
            stats.castles,
            stats.promotions,
            stats.checks,
            stats.hash_digest,
        );

        total_nodes += stats.nodes;
        digest = mix_stats(digest, exp.depth as u64, &stats);

        if let Some(entries) = divide_entries {
            let mut sum = PerftStats::default();
            for (uci, sub) in &entries {
                sum.add_assign(sub);
                println!(
                    "DIVIDE|{suite_tag}|depth={}|move={uci}|nodes={}|captures={}|ep={}|castles={}|promotions={}|checks={}|zobrist=0x{:016x}",
                    exp.depth,
                    sub.nodes,
                    sub.captures,
                    sub.en_passant,
                    sub.castles,
                    sub.promotions,
                    sub.checks,
                    sub.hash_digest,
                );
                digest = mix_stats(digest, sub.nodes, sub);
            }
            assert_eq!(
                sum, stats,
                "divide sum mismatch for {suite_tag} d{}",
                exp.depth
            );
            checks_count += 1;
        }
    }

    println!(
        "SUMMARY|{suite_tag}|nodes={total_nodes}|assertions={checks_count}|digest=0x{digest:016x}"
    );
}

fn mix_stats(mut acc: u64, tag: u64, s: &PerftStats) -> u64 {
    acc = fnv1a_step(acc, tag);
    acc = fnv1a_step(acc, s.nodes);
    acc = fnv1a_step(acc, s.captures);
    acc = fnv1a_step(acc, s.en_passant);
    acc = fnv1a_step(acc, s.castles);
    acc = fnv1a_step(acc, s.promotions);
    acc = fnv1a_step(acc, s.checks);
    fnv1a_step(acc, s.hash_digest)
}

#[test]
fn pos1_startpos() {
    run_position_suite(
        "pos1_startpos",
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        &[
            ExpectedDepth {
                depth: 1,
                nodes: 20,
                captures: Some(0),
                en_passant: Some(0),
                castles: Some(0),
                promotions: Some(0),
                checks: Some(0),
            },
            ExpectedDepth {
                depth: 2,
                nodes: 400,
                captures: Some(0),
                en_passant: Some(0),
                castles: Some(0),
                promotions: Some(0),
                checks: Some(0),
            },
            ExpectedDepth {
                depth: 3,
                nodes: 8_902,
                captures: Some(34),
                en_passant: Some(0),
                castles: Some(0),
                promotions: Some(0),
                checks: Some(12),
            },
            ExpectedDepth {
                depth: 4,
                nodes: 197_281,
                captures: Some(1_576),
                en_passant: Some(0),
                castles: Some(0),
                promotions: Some(0),
                checks: Some(469),
            },
        ],
        1,
    );
}

#[test]
fn pos2_kiwipete() {
    run_position_suite(
        "pos2_kiwipete",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        &[
            ExpectedDepth {
                depth: 1,
                nodes: 48,
                captures: Some(8),
                en_passant: Some(0),
                castles: Some(2),
                promotions: Some(0),
                checks: Some(0),
            },
            ExpectedDepth {
                depth: 2,
                nodes: 2_039,
                captures: Some(351),
                en_passant: Some(1),
                castles: Some(91),
                promotions: Some(0),
                checks: Some(3),
            },
            ExpectedDepth {
                depth: 3,
                nodes: 97_862,
                captures: Some(17_102),
                en_passant: Some(45),
                castles: Some(3_162),
                promotions: Some(0),
                checks: Some(993),
            },
        ],
        1,
    );
}

#[test]
fn pos3_en_passant_pin() {
    run_position_suite(
        "pos3_en_passant_pin",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        &[
            ExpectedDepth {
                depth: 1,
                nodes: 14,
                captures: Some(1),
                en_passant: Some(0),
                castles: Some(0),
                promotions: Some(0),
                checks: Some(2),
            },
            ExpectedDepth {
                depth: 2,
                nodes: 191,
                captures: Some(14),
                en_passant: Some(0),
                castles: Some(0),
                promotions: Some(0),
                checks: Some(10),
            },
            ExpectedDepth {
                depth: 3,
                nodes: 2_812,
                captures: Some(209),
                en_passant: Some(2),
                castles: Some(0),
                promotions: Some(0),
                checks: Some(267),
            },
            ExpectedDepth {
                depth: 4,
                nodes: 43_238,
                captures: Some(3_348),
                en_passant: Some(123),
                castles: Some(0),
                promotions: Some(0),
                checks: Some(1_680),
            },
        ],
        2,
    );
}

#[test]
fn pos4_promotions_and_castling() {
    run_position_suite(
        "pos4_white",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        &[
            ExpectedDepth {
                depth: 1,
                nodes: 6,
                captures: Some(0),
                en_passant: Some(0),
                castles: Some(0),
                promotions: Some(0),
                checks: Some(0),
            },
            ExpectedDepth {
                depth: 2,
                nodes: 264,
                captures: Some(87),
                en_passant: Some(0),
                castles: Some(6),
                promotions: Some(48),
                checks: Some(10),
            },
            ExpectedDepth {
                depth: 3,
                nodes: 9_467,
                captures: Some(1_021),
                en_passant: Some(4),
                castles: Some(0),
                promotions: Some(120),
                checks: Some(38),
            },
        ],
        2,
    );
}

#[test]
fn pos4_mirrored() {
    run_position_suite(
        "pos4_mirrored",
        "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1",
        &[
            ExpectedDepth {
                depth: 1,
                nodes: 6,
                captures: Some(0),
                en_passant: Some(0),
                castles: Some(0),
                promotions: Some(0),
                checks: Some(0),
            },
            ExpectedDepth {
                depth: 2,
                nodes: 264,
                captures: Some(87),
                en_passant: Some(0),
                castles: Some(6),
                promotions: Some(48),
                checks: Some(10),
            },
            ExpectedDepth {
                depth: 3,
                nodes: 9_467,
                captures: Some(1_021),
                en_passant: Some(4),
                castles: Some(0),
                promotions: Some(120),
                checks: Some(38),
            },
        ],
        2,
    );
}

#[test]
fn pos5_promotion_check() {
    run_position_suite(
        "pos5_promotion_check",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        &[
            ExpectedDepth {
                depth: 1,
                nodes: 44,
                captures: None,
                en_passant: None,
                castles: None,
                promotions: None,
                checks: None,
            },
            ExpectedDepth {
                depth: 2,
                nodes: 1_486,
                captures: None,
                en_passant: None,
                castles: None,
                promotions: None,
                checks: None,
            },
            ExpectedDepth {
                depth: 3,
                nodes: 62_379,
                captures: None,
                en_passant: None,
                castles: None,
                promotions: None,
                checks: None,
            },
        ],
        1,
    );
}

#[test]
fn pos6_balanced_middlegame() {
    run_position_suite(
        "pos6_balanced_middlegame",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        &[
            ExpectedDepth {
                depth: 1,
                nodes: 46,
                captures: None,
                en_passant: None,
                castles: None,
                promotions: None,
                checks: None,
            },
            ExpectedDepth {
                depth: 2,
                nodes: 2_079,
                captures: None,
                en_passant: None,
                castles: None,
                promotions: None,
                checks: None,
            },
            ExpectedDepth {
                depth: 3,
                nodes: 89_890,
                captures: None,
                en_passant: None,
                castles: None,
                promotions: None,
                checks: None,
            },
        ],
        1,
    );
}

#[test]
fn zobrist_and_state_invariants() {
    // Exhaustive per-node incremental Zobrist + bitboard consistency verification
    // across castling, en passant, promotions, and rook captures revoking castling rights.
    let cases = [
        (
            "kiwipete_inv_d2",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            2u32,
            2_039u64,
        ),
        (
            "ep_pin_inv_d2",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            2u32,
            191u64,
        ),
        (
            "promo_castle_inv_d2",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            2u32,
            264u64,
        ),
        (
            "rook_capture_rights_d2",
            "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
            2u32,
            568u64,
        ),
    ];

    let mut total_nodes = 0u64;
    let mut assertions = 0u64;
    let mut digest = 0xcbf2_9ce4_8422_2325u64;

    for (name, fen, depth, expected_nodes) in cases {
        let mut pos = Position::from_fen(fen).expect("valid FEN");
        let orig = pos.clone();
        let stats = perft(&mut pos, depth, true);
        assert_eq!(pos, orig, "unmake state mismatch in {name}");
        assert_eq!(stats.nodes, expected_nodes, "node count mismatch in {name}");
        println!(
            "INV|{name}|depth={depth}|nodes={}|zobrist=0x{:016x}|root_hash=0x{:016x}",
            stats.nodes, stats.hash_digest, pos.hash
        );
        total_nodes += stats.nodes;
        assertions += 2;
        digest = fnv1a_step(digest, stats.nodes);
        digest = fnv1a_step(digest, stats.hash_digest);
        digest = fnv1a_step(digest, pos.hash);
    }

    // Verify transposition Zobrist equality (identical piece placement, castling, ep, halfmove):
    // 1. e4 e5 2. Nf3 Nc6 3. Bc4 Nf6 == 1. e4 e5 2. Bc4 Nf6 3. Nf3 Nc6
    let mut p_a =
        Position::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1").unwrap();
    let mut p_b = p_a.clone();
    play_uci_seq(&mut p_a, &["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6"]);
    play_uci_seq(&mut p_b, &["e2e4", "e7e5", "f1c4", "g8f6", "g1f3", "b8c6"]);
    assert_eq!(
        p_a.hash, p_b.hash,
        "transposition Zobrist hashes must match"
    );
    assert_eq!(p_a.to_fen(), p_b.to_fen(), "transposition FENs must match");
    println!("TRANSPOSITION|italian_two_knights|hash=0x{:016x}", p_a.hash);
    assertions += 2;
    digest = fnv1a_step(digest, p_a.hash);

    println!(
        "SUMMARY|zobrist_invariants|nodes={total_nodes}|assertions={assertions}|digest=0x{digest:016x}"
    );
}

fn play_uci_seq(pos: &mut Position, moves: &[&str]) {
    use mires_oracle_chess_perft::movegen::{generate_pseudo_legal, MoveStack};
    for &uci in moves {
        let mut stack = MoveStack::new();
        generate_pseudo_legal(pos, &mut stack);
        let mut found = None;
        for i in 0..stack.len() {
            let m = stack.get(i);
            if m.to_uci() == uci {
                found = Some(m);
                break;
            }
        }
        let mv =
            found.unwrap_or_else(|| panic!("move {uci} not found in position {}", pos.to_fen()));
        let (_undo, legal) = pos.make_move(mv);
        assert!(legal, "move {uci} must be legal");
        pos.assert_invariants();
    }
}
