#![forbid(unsafe_code)]

//! Pseudo-legal bitboard move generator backed by a single reusable flat `MoveStack`
//! (zero heap or per-node array allocations during recursive `perft` search).

use crate::bitboard::{
    bishop_attacks, queen_attacks, rook_attacks, sq_bb, BitIter, KING_ATTACKS, KNIGHT_ATTACKS,
    NOT_FILE_A, NOT_FILE_H, PAWN_ATTACKS, RANK_2, RANK_7,
};
use crate::position::{
    Color, Move, Piece, Position, CASTLE_BK, CASTLE_BQ, CASTLE_WK, CASTLE_WQ, MK_CAPTURE,
    MK_DOUBLE_PAWN, MK_EP_CAPTURE, MK_KING_CASTLE, MK_PROMO_BISHOP, MK_PROMO_CAP_BISHOP,
    MK_PROMO_CAP_KNIGHT, MK_PROMO_CAP_QUEEN, MK_PROMO_CAP_ROOK, MK_PROMO_KNIGHT, MK_PROMO_QUEEN,
    MK_PROMO_ROOK, MK_QUEEN_CASTLE, MK_QUIET, NO_EP,
};

pub struct MoveStack {
    buf: Vec<u32>,
}

impl MoveStack {
    pub fn new() -> Self {
        Self {
            buf: Vec::with_capacity(2048),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.buf.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    #[inline]
    pub fn push(&mut self, mv: Move) {
        self.buf.push(mv.0);
    }

    #[inline]
    pub fn get(&self, idx: usize) -> Move {
        Move(self.buf[idx])
    }

    #[inline]
    pub fn truncate(&mut self, len: usize) {
        self.buf.truncate(len);
    }
}

impl Default for MoveStack {
    fn default() -> Self {
        Self::new()
    }
}

#[inline]
fn push_promotions(stack: &mut MoveStack, from: usize, to: usize, is_cap: bool) {
    if is_cap {
        stack.push(Move::new(from, to, Piece::Pawn, MK_PROMO_CAP_QUEEN));
        stack.push(Move::new(from, to, Piece::Pawn, MK_PROMO_CAP_ROOK));
        stack.push(Move::new(from, to, Piece::Pawn, MK_PROMO_CAP_BISHOP));
        stack.push(Move::new(from, to, Piece::Pawn, MK_PROMO_CAP_KNIGHT));
    } else {
        stack.push(Move::new(from, to, Piece::Pawn, MK_PROMO_QUEEN));
        stack.push(Move::new(from, to, Piece::Pawn, MK_PROMO_ROOK));
        stack.push(Move::new(from, to, Piece::Pawn, MK_PROMO_BISHOP));
        stack.push(Move::new(from, to, Piece::Pawn, MK_PROMO_KNIGHT));
    }
}

pub fn generate_pseudo_legal(pos: &Position, stack: &mut MoveStack) {
    let us = pos.side;
    let them = us.flip();
    let us_occ = pos.occ(us);
    let them_occ = pos.occ(them);
    let empty = !pos.occ_all;

    // 1. Pawns
    let pawns = pos.piece_bb(us, Piece::Pawn);
    match us {
        Color::White => {
            let promo_pawns = pawns & RANK_7;
            let non_promo = pawns & !RANK_7;

            let single = (non_promo << 8) & empty;
            for to in BitIter(single) {
                stack.push(Move::new(to - 8, to, Piece::Pawn, MK_QUIET));
            }
            let double = (((non_promo & RANK_2) << 8) & empty) << 8 & empty;
            for to in BitIter(double) {
                stack.push(Move::new(to - 16, to, Piece::Pawn, MK_DOUBLE_PAWN));
            }
            let promo_push = (promo_pawns << 8) & empty;
            for to in BitIter(promo_push) {
                push_promotions(stack, to - 8, to, false);
            }
            let cap_w = ((non_promo & NOT_FILE_A) << 7) & them_occ;
            for to in BitIter(cap_w) {
                stack.push(Move::new(to - 7, to, Piece::Pawn, MK_CAPTURE));
            }
            let cap_e = ((non_promo & NOT_FILE_H) << 9) & them_occ;
            for to in BitIter(cap_e) {
                stack.push(Move::new(to - 9, to, Piece::Pawn, MK_CAPTURE));
            }
            let pcap_w = ((promo_pawns & NOT_FILE_A) << 7) & them_occ;
            for to in BitIter(pcap_w) {
                push_promotions(stack, to - 7, to, true);
            }
            let pcap_e = ((promo_pawns & NOT_FILE_H) << 9) & them_occ;
            for to in BitIter(pcap_e) {
                push_promotions(stack, to - 9, to, true);
            }
            if pos.ep_sq != NO_EP {
                let ep_sq = pos.ep_sq as usize;
                let attackers = PAWN_ATTACKS[64 + ep_sq] & pawns;
                for from in BitIter(attackers) {
                    stack.push(Move::new(from, ep_sq, Piece::Pawn, MK_EP_CAPTURE));
                }
            }
        }
        Color::Black => {
            let promo_pawns = pawns & RANK_2;
            let non_promo = pawns & !RANK_2;

            let single = (non_promo >> 8) & empty;
            for to in BitIter(single) {
                stack.push(Move::new(to + 8, to, Piece::Pawn, MK_QUIET));
            }
            let double = (((non_promo & RANK_7) >> 8) & empty) >> 8 & empty;
            for to in BitIter(double) {
                stack.push(Move::new(to + 16, to, Piece::Pawn, MK_DOUBLE_PAWN));
            }
            let promo_push = (promo_pawns >> 8) & empty;
            for to in BitIter(promo_push) {
                push_promotions(stack, to + 8, to, false);
            }
            let cap_e = ((non_promo & NOT_FILE_H) >> 7) & them_occ;
            for to in BitIter(cap_e) {
                stack.push(Move::new(to + 7, to, Piece::Pawn, MK_CAPTURE));
            }
            let cap_w = ((non_promo & NOT_FILE_A) >> 9) & them_occ;
            for to in BitIter(cap_w) {
                stack.push(Move::new(to + 9, to, Piece::Pawn, MK_CAPTURE));
            }
            let pcap_e = ((promo_pawns & NOT_FILE_H) >> 7) & them_occ;
            for to in BitIter(pcap_e) {
                push_promotions(stack, to + 7, to, true);
            }
            let pcap_w = ((promo_pawns & NOT_FILE_A) >> 9) & them_occ;
            for to in BitIter(pcap_w) {
                push_promotions(stack, to + 9, to, true);
            }
            if pos.ep_sq != NO_EP {
                let ep_sq = pos.ep_sq as usize;
                let attackers = PAWN_ATTACKS[ep_sq] & pawns;
                for from in BitIter(attackers) {
                    stack.push(Move::new(from, ep_sq, Piece::Pawn, MK_EP_CAPTURE));
                }
            }
        }
    }

    // 2. Knights
    let knights = pos.piece_bb(us, Piece::Knight);
    for from in BitIter(knights) {
        let targets = KNIGHT_ATTACKS[from] & !us_occ;
        for to in BitIter(targets & empty) {
            stack.push(Move::new(from, to, Piece::Knight, MK_QUIET));
        }
        for to in BitIter(targets & them_occ) {
            stack.push(Move::new(from, to, Piece::Knight, MK_CAPTURE));
        }
    }

    // 3. Bishops
    let bishops = pos.piece_bb(us, Piece::Bishop);
    for from in BitIter(bishops) {
        let targets = bishop_attacks(from, pos.occ_all) & !us_occ;
        for to in BitIter(targets & empty) {
            stack.push(Move::new(from, to, Piece::Bishop, MK_QUIET));
        }
        for to in BitIter(targets & them_occ) {
            stack.push(Move::new(from, to, Piece::Bishop, MK_CAPTURE));
        }
    }

    // 4. Rooks
    let rooks = pos.piece_bb(us, Piece::Rook);
    for from in BitIter(rooks) {
        let targets = rook_attacks(from, pos.occ_all) & !us_occ;
        for to in BitIter(targets & empty) {
            stack.push(Move::new(from, to, Piece::Rook, MK_QUIET));
        }
        for to in BitIter(targets & them_occ) {
            stack.push(Move::new(from, to, Piece::Rook, MK_CAPTURE));
        }
    }

    // 5. Queens
    let queens = pos.piece_bb(us, Piece::Queen);
    for from in BitIter(queens) {
        let targets = queen_attacks(from, pos.occ_all) & !us_occ;
        for to in BitIter(targets & empty) {
            stack.push(Move::new(from, to, Piece::Queen, MK_QUIET));
        }
        for to in BitIter(targets & them_occ) {
            stack.push(Move::new(from, to, Piece::Queen, MK_CAPTURE));
        }
    }

    // 6. King + Castling
    let ksq = pos.king_sq(us);
    let targets = KING_ATTACKS[ksq] & !us_occ;
    for to in BitIter(targets & empty) {
        stack.push(Move::new(ksq, to, Piece::King, MK_QUIET));
    }
    for to in BitIter(targets & them_occ) {
        stack.push(Move::new(ksq, to, Piece::King, MK_CAPTURE));
    }

    match us {
        Color::White => {
            if (pos.castling & CASTLE_WK) != 0
                && (pos.occ_all & (sq_bb(5) | sq_bb(6))) == 0
                && !pos.is_square_attacked(4, Color::Black)
                && !pos.is_square_attacked(5, Color::Black)
                && !pos.is_square_attacked(6, Color::Black)
            {
                stack.push(Move::new(4, 6, Piece::King, MK_KING_CASTLE));
            }
            if (pos.castling & CASTLE_WQ) != 0
                && (pos.occ_all & (sq_bb(1) | sq_bb(2) | sq_bb(3))) == 0
                && !pos.is_square_attacked(4, Color::Black)
                && !pos.is_square_attacked(3, Color::Black)
                && !pos.is_square_attacked(2, Color::Black)
            {
                stack.push(Move::new(4, 2, Piece::King, MK_QUEEN_CASTLE));
            }
        }
        Color::Black => {
            if (pos.castling & CASTLE_BK) != 0
                && (pos.occ_all & (sq_bb(61) | sq_bb(62))) == 0
                && !pos.is_square_attacked(60, Color::White)
                && !pos.is_square_attacked(61, Color::White)
                && !pos.is_square_attacked(62, Color::White)
            {
                stack.push(Move::new(60, 62, Piece::King, MK_KING_CASTLE));
            }
            if (pos.castling & CASTLE_BQ) != 0
                && (pos.occ_all & (sq_bb(57) | sq_bb(58) | sq_bb(59))) == 0
                && !pos.is_square_attacked(60, Color::White)
                && !pos.is_square_attacked(59, Color::White)
                && !pos.is_square_attacked(58, Color::White)
            {
                stack.push(Move::new(60, 58, Piece::King, MK_QUEEN_CASTLE));
            }
        }
    }
}
