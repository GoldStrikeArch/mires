#![forbid(unsafe_code)]

//! Chess board state, FEN parsing/serialization, attack queries, packed `Move(u32)`,
//! and exact reversible `make_move` / `unmake_move` with incremental Zobrist hashing.

use crate::bitboard::{
    diag_slider_attacks_sq, file_of, make_sq, ortho_slider_attacks_sq, parse_sq, rank_of, sq_bb,
    sq_name, KING_ATTACKS, KNIGHT_ATTACKS, PAWN_ATTACKS,
};
use crate::zobrist::ZOBRIST;

pub const CASTLE_WK: u8 = 0b0001;
pub const CASTLE_WQ: u8 = 0b0010;
pub const CASTLE_BK: u8 = 0b0100;
pub const CASTLE_BQ: u8 = 0b1000;

pub const NO_EP: u8 = 0xFF;
pub const NO_PIECE: u8 = 0;

const fn compute_castling_mask() -> [u8; 64] {
    let mut m = [0x0Fu8; 64];
    m[0] &= !CASTLE_WQ; // a1
    m[4] &= !(CASTLE_WK | CASTLE_WQ); // e1
    m[7] &= !CASTLE_WK; // h1
    m[56] &= !CASTLE_BQ; // a8
    m[60] &= !(CASTLE_BK | CASTLE_BQ); // e8
    m[63] &= !CASTLE_BK; // h8
    m
}

static CASTLING_MASK: [u8; 64] = compute_castling_mask();

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Color {
    White = 0,
    Black = 1,
}

impl Color {
    #[inline]
    pub const fn flip(self) -> Color {
        match self {
            Color::White => Color::Black,
            Color::Black => Color::White,
        }
    }

    #[inline]
    pub const fn idx(self) -> usize {
        self as usize
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Piece {
    Pawn = 0,
    Knight = 1,
    Bishop = 2,
    Rook = 3,
    Queen = 4,
    King = 5,
}

impl Piece {
    #[inline]
    pub const fn idx(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn from_idx(i: usize) -> Piece {
        match i {
            0 => Piece::Pawn,
            1 => Piece::Knight,
            2 => Piece::Bishop,
            3 => Piece::Rook,
            4 => Piece::Queen,
            _ => Piece::King,
        }
    }

    pub const fn promo_char(self) -> char {
        match self {
            Piece::Knight => 'n',
            Piece::Bishop => 'b',
            Piece::Rook => 'r',
            Piece::Queen => 'q',
            Piece::Pawn => 'p',
            Piece::King => 'k',
        }
    }
}

#[inline]
const fn encode_board_cell(color: Color, piece: Piece) -> u8 {
    ((color as u8) << 3) | ((piece as u8) + 1)
}

#[inline]
const fn decode_board_cell(cell: u8) -> Option<(Color, Piece)> {
    if cell == NO_PIECE {
        return None;
    }
    let color = if (cell & 8) == 0 {
        Color::White
    } else {
        Color::Black
    };
    let piece = Piece::from_idx(((cell & 7) - 1) as usize);
    Some((color, piece))
}

#[inline]
const fn piece_slot(color: Color, piece: Piece) -> usize {
    color.idx() * 6 + piece.idx()
}

pub const MK_QUIET: u32 = 0;
pub const MK_DOUBLE_PAWN: u32 = 1;
pub const MK_KING_CASTLE: u32 = 2;
pub const MK_QUEEN_CASTLE: u32 = 3;
pub const MK_CAPTURE: u32 = 4;
pub const MK_EP_CAPTURE: u32 = 5;
pub const MK_PROMO_KNIGHT: u32 = 8;
pub const MK_PROMO_BISHOP: u32 = 9;
pub const MK_PROMO_ROOK: u32 = 10;
pub const MK_PROMO_QUEEN: u32 = 11;
pub const MK_PROMO_CAP_KNIGHT: u32 = 12;
pub const MK_PROMO_CAP_BISHOP: u32 = 13;
pub const MK_PROMO_CAP_ROOK: u32 = 14;
pub const MK_PROMO_CAP_QUEEN: u32 = 15;

/// Packed 32-bit move: `from[0..6] | to[6..12] | piece[12..15] | kind[16..20]`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Move(pub u32);

impl Move {
    pub const NULL: Move = Move(0);

    #[inline]
    pub const fn new(from: usize, to: usize, piece: Piece, kind: u32) -> Self {
        Self((from as u32) | ((to as u32) << 6) | ((piece as u32) << 12) | (kind << 16))
    }

    #[inline]
    pub const fn from_sq(self) -> usize {
        (self.0 & 63) as usize
    }

    #[inline]
    pub const fn to_sq(self) -> usize {
        ((self.0 >> 6) & 63) as usize
    }

    #[inline]
    pub const fn piece(self) -> Piece {
        Piece::from_idx(((self.0 >> 12) & 7) as usize)
    }

    #[inline]
    pub const fn kind(self) -> u32 {
        (self.0 >> 16) & 15
    }

    #[inline]
    pub const fn is_capture(self) -> bool {
        (self.kind() & 4) != 0
    }

    #[inline]
    pub const fn is_promotion(self) -> bool {
        (self.kind() & 8) != 0
    }

    #[inline]
    pub const fn is_castle(self) -> bool {
        let k = self.kind();
        k == MK_KING_CASTLE || k == MK_QUEEN_CASTLE
    }

    #[inline]
    pub const fn is_ep(self) -> bool {
        self.kind() == MK_EP_CAPTURE
    }

    #[inline]
    pub const fn promo_piece(self) -> Piece {
        match self.kind() & 3 {
            0 => Piece::Knight,
            1 => Piece::Bishop,
            2 => Piece::Rook,
            _ => Piece::Queen,
        }
    }

    pub fn to_uci(self) -> String {
        let f = sq_name(self.from_sq());
        let t = sq_name(self.to_sq());
        let mut s = String::with_capacity(5);
        s.push(f[0] as char);
        s.push(f[1] as char);
        s.push(t[0] as char);
        s.push(t[1] as char);
        if self.is_promotion() {
            s.push(self.promo_piece().promo_char());
        }
        s
    }
}

#[derive(Copy, Clone, Debug)]
pub struct Undo {
    pub captured_piece: u8, // 0 = none, 1..=6 = Piece::idx() + 1
    pub castling: u8,
    pub ep_sq: u8, // NO_EP (0xFF) if none
    pub halfmove: u16,
    pub hash: u64,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct SideBitboards {
    pub pawns: u64,
    pub knights: u64,
    pub bishops: u64,
    pub rooks: u64,
    pub queens: u64,
    pub kings: u64,
}

impl SideBitboards {
    #[inline]
    pub const fn get(&self, piece: Piece) -> u64 {
        match piece {
            Piece::Pawn => self.pawns,
            Piece::Knight => self.knights,
            Piece::Bishop => self.bishops,
            Piece::Rook => self.rooks,
            Piece::Queen => self.queens,
            Piece::King => self.kings,
        }
    }

    #[inline]
    pub fn get_mut(&mut self, piece: Piece) -> &mut u64 {
        match piece {
            Piece::Pawn => &mut self.pawns,
            Piece::Knight => &mut self.knights,
            Piece::Bishop => &mut self.bishops,
            Piece::Rook => &mut self.rooks,
            Piece::Queen => &mut self.queens,
            Piece::King => &mut self.kings,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Position {
    pub white: SideBitboards,
    pub black: SideBitboards,
    pub occ_white: u64,
    pub occ_black: u64,
    pub occ_all: u64,
    pub board: [u8; 64],
    pub side: Color,
    pub castling: u8,
    pub ep_sq: u8,
    pub halfmove: u16,
    pub fullmove: u16,
    pub hash: u64,
}

impl Position {
    pub fn empty() -> Self {
        Self {
            white: SideBitboards::default(),
            black: SideBitboards::default(),
            occ_white: 0,
            occ_black: 0,
            occ_all: 0,
            board: [NO_PIECE; 64],
            side: Color::White,
            castling: 0,
            ep_sq: NO_EP,
            halfmove: 0,
            fullmove: 1,
            hash: 0,
        }
    }

    #[inline]
    pub const fn side_bbs(&self, color: Color) -> &SideBitboards {
        match color {
            Color::White => &self.white,
            Color::Black => &self.black,
        }
    }

    #[inline]
    pub fn side_bbs_mut(&mut self, color: Color) -> &mut SideBitboards {
        match color {
            Color::White => &mut self.white,
            Color::Black => &mut self.black,
        }
    }

    #[inline]
    pub const fn occ(&self, color: Color) -> u64 {
        match color {
            Color::White => self.occ_white,
            Color::Black => self.occ_black,
        }
    }

    #[inline]
    pub fn piece_bb(&self, color: Color, piece: Piece) -> u64 {
        self.side_bbs(color).get(piece)
    }

    pub fn from_fen(fen: &str) -> Result<Self, String> {
        let parts: Vec<&str> = fen.split_whitespace().collect();
        if parts.len() < 4 || parts.len() > 6 {
            return Err(format!("FEN expects 4..=6 fields, got {}", parts.len()));
        }

        let mut pos = Position::empty();
        let ranks: Vec<&str> = parts[0].split('/').collect();
        if ranks.len() != 8 {
            return Err(format!("FEN board expects 8 ranks, got {}", ranks.len()));
        }

        for (r_idx, rank_str) in ranks.iter().enumerate() {
            let rank = 7 - r_idx;
            let mut file = 0usize;
            for ch in rank_str.chars() {
                if let Some(digit) = ch.to_digit(10) {
                    if !(1..=8).contains(&digit) {
                        return Err(format!("invalid empty run '{ch}' in FEN"));
                    }
                    file += digit as usize;
                } else {
                    if file >= 8 {
                        return Err(format!("rank {rank} overflows 8 files"));
                    }
                    let (color, piece) = match ch {
                        'P' => (Color::White, Piece::Pawn),
                        'N' => (Color::White, Piece::Knight),
                        'B' => (Color::White, Piece::Bishop),
                        'R' => (Color::White, Piece::Rook),
                        'Q' => (Color::White, Piece::Queen),
                        'K' => (Color::White, Piece::King),
                        'p' => (Color::Black, Piece::Pawn),
                        'n' => (Color::Black, Piece::Knight),
                        'b' => (Color::Black, Piece::Bishop),
                        'r' => (Color::Black, Piece::Rook),
                        'q' => (Color::Black, Piece::Queen),
                        'k' => (Color::Black, Piece::King),
                        _ => return Err(format!("unexpected FEN piece char '{ch}'")),
                    };
                    pos.put_piece_no_hash(color, piece, make_sq(file, rank));
                    file += 1;
                }
            }
            if file != 8 {
                return Err(format!("rank {rank} has {file} squares instead of 8"));
            }
        }

        pos.side = match parts[1] {
            "w" => Color::White,
            "b" => Color::Black,
            other => return Err(format!("invalid side to move '{other}'")),
        };

        if parts[2] != "-" {
            for ch in parts[2].chars() {
                match ch {
                    'K' => pos.castling |= CASTLE_WK,
                    'Q' => pos.castling |= CASTLE_WQ,
                    'k' => pos.castling |= CASTLE_BK,
                    'q' => pos.castling |= CASTLE_BQ,
                    _ => return Err(format!("invalid castling char '{ch}'")),
                }
            }
        }

        if parts[3] != "-" {
            pos.ep_sq = parse_sq(parts[3])? as u8;
        }

        if parts.len() >= 5 {
            pos.halfmove = parts[4]
                .parse::<u16>()
                .map_err(|e| format!("invalid halfmove clock: {e}"))?;
        }
        if parts.len() >= 6 {
            pos.fullmove = parts[5]
                .parse::<u16>()
                .map_err(|e| format!("invalid fullmove number: {e}"))?;
        }

        pos.hash = pos.compute_hash();
        pos.assert_invariants();
        Ok(pos)
    }

    pub fn to_fen(&self) -> String {
        let mut s = String::new();
        for rank in (0..8).rev() {
            let mut empty = 0u8;
            for file in 0..8 {
                let sq = make_sq(file, rank);
                if let Some((c, p)) = decode_board_cell(self.board[sq]) {
                    if empty > 0 {
                        s.push((b'0' + empty) as char);
                        empty = 0;
                    }
                    let ch = match (c, p) {
                        (Color::White, Piece::Pawn) => 'P',
                        (Color::White, Piece::Knight) => 'N',
                        (Color::White, Piece::Bishop) => 'B',
                        (Color::White, Piece::Rook) => 'R',
                        (Color::White, Piece::Queen) => 'Q',
                        (Color::White, Piece::King) => 'K',
                        (Color::Black, Piece::Pawn) => 'p',
                        (Color::Black, Piece::Knight) => 'n',
                        (Color::Black, Piece::Bishop) => 'b',
                        (Color::Black, Piece::Rook) => 'r',
                        (Color::Black, Piece::Queen) => 'q',
                        (Color::Black, Piece::King) => 'k',
                    };
                    s.push(ch);
                } else {
                    empty += 1;
                }
            }
            if empty > 0 {
                s.push((b'0' + empty) as char);
            }
            if rank > 0 {
                s.push('/');
            }
        }

        s.push(' ');
        s.push(match self.side {
            Color::White => 'w',
            Color::Black => 'b',
        });

        s.push(' ');
        if self.castling == 0 {
            s.push('-');
        } else {
            if (self.castling & CASTLE_WK) != 0 {
                s.push('K');
            }
            if (self.castling & CASTLE_WQ) != 0 {
                s.push('Q');
            }
            if (self.castling & CASTLE_BK) != 0 {
                s.push('k');
            }
            if (self.castling & CASTLE_BQ) != 0 {
                s.push('q');
            }
        }

        s.push(' ');
        if self.ep_sq != NO_EP {
            let n = sq_name(self.ep_sq as usize);
            s.push(n[0] as char);
            s.push(n[1] as char);
        } else {
            s.push('-');
        }

        s.push_str(&format!(" {} {}", self.halfmove, self.fullmove));
        s
    }

    pub fn compute_hash(&self) -> u64 {
        let mut h = 0u64;
        for sq in 0..64 {
            if let Some((c, p)) = decode_board_cell(self.board[sq]) {
                h ^= ZOBRIST.piece_sq[piece_slot(c, p) * 64 + sq];
            }
        }
        if self.side == Color::Black {
            h ^= ZOBRIST.side_to_move;
        }
        h ^= ZOBRIST.castling[self.castling as usize];
        if self.ep_sq != NO_EP {
            h ^= ZOBRIST.ep_file[file_of(self.ep_sq as usize)];
        }
        h
    }

    pub fn assert_invariants(&self) {
        let mut occ_w = 0u64;
        let mut occ_b = 0u64;
        for p_idx in 0..6 {
            let p = Piece::from_idx(p_idx);
            let wb = self.white.get(p);
            let bb = self.black.get(p);
            assert_eq!(occ_w & wb, 0, "overlapping white pieces");
            assert_eq!(occ_b & bb, 0, "overlapping black pieces");
            occ_w |= wb;
            occ_b |= bb;
        }
        assert_eq!(occ_w & occ_b, 0, "overlapping white and black bitboards");
        assert_eq!(occ_w, self.occ_white, "white occupancy mismatch");
        assert_eq!(occ_b, self.occ_black, "black occupancy mismatch");
        assert_eq!(occ_w | occ_b, self.occ_all, "all occupancy mismatch");
        assert_eq!(self.white.kings.count_ones(), 1, "white king count");
        assert_eq!(self.black.kings.count_ones(), 1, "black king count");
        for sq in 0..64 {
            let bb = sq_bb(sq);
            match decode_board_cell(self.board[sq]) {
                Some((c, p)) => {
                    assert_ne!(self.piece_bb(c, p) & bb, 0, "board/bitboard mismatch");
                }
                None => {
                    assert_eq!(
                        self.occ_all & bb,
                        0,
                        "empty board square occupied in bitboard"
                    );
                }
            }
        }
        assert_eq!(
            self.hash,
            self.compute_hash(),
            "incremental Zobrist hash diverged from full recomputation"
        );
    }

    #[inline]
    fn put_piece_no_hash(&mut self, color: Color, piece: Piece, sq: usize) {
        self.put_piece_raw(color, piece, sq);
    }

    #[inline]
    fn put_piece_raw(&mut self, color: Color, piece: Piece, sq: usize) {
        let bb = sq_bb(sq);
        *self.side_bbs_mut(color).get_mut(piece) |= bb;
        match color {
            Color::White => self.occ_white |= bb,
            Color::Black => self.occ_black |= bb,
        }
        self.occ_all |= bb;
        self.board[sq] = encode_board_cell(color, piece);
    }

    #[inline]
    fn remove_piece_raw(&mut self, color: Color, piece: Piece, sq: usize) {
        let bb = sq_bb(sq);
        *self.side_bbs_mut(color).get_mut(piece) &= !bb;
        match color {
            Color::White => self.occ_white &= !bb,
            Color::Black => self.occ_black &= !bb,
        }
        self.occ_all &= !bb;
        self.board[sq] = NO_PIECE;
    }

    #[inline]
    fn move_piece_raw(&mut self, color: Color, piece: Piece, from: usize, to: usize) {
        let from_to = sq_bb(from) | sq_bb(to);
        *self.side_bbs_mut(color).get_mut(piece) ^= from_to;
        match color {
            Color::White => self.occ_white ^= from_to,
            Color::Black => self.occ_black ^= from_to,
        }
        self.occ_all ^= from_to;
        self.board[from] = NO_PIECE;
        self.board[to] = encode_board_cell(color, piece);
    }

    #[inline]
    fn put_piece(&mut self, color: Color, piece: Piece, sq: usize) {
        self.put_piece_raw(color, piece, sq);
        self.hash ^= ZOBRIST.piece_sq[piece_slot(color, piece) * 64 + sq];
    }

    #[inline]
    fn remove_piece(&mut self, color: Color, piece: Piece, sq: usize) {
        self.remove_piece_raw(color, piece, sq);
        self.hash ^= ZOBRIST.piece_sq[piece_slot(color, piece) * 64 + sq];
    }

    #[inline]
    fn move_piece(&mut self, color: Color, piece: Piece, from: usize, to: usize) {
        self.move_piece_raw(color, piece, from, to);
        let zbase = piece_slot(color, piece) * 64;
        self.hash ^= ZOBRIST.piece_sq[zbase + from] ^ ZOBRIST.piece_sq[zbase + to];
    }

    #[inline]
    pub fn king_sq(&self, color: Color) -> usize {
        let bb = match color {
            Color::White => self.white.kings,
            Color::Black => self.black.kings,
        };
        bb.trailing_zeros() as usize
    }

    #[inline]
    pub fn is_square_attacked(&self, sq: usize, by: Color) -> bool {
        let opp_base = by.flip().idx() * 64;
        let bbs = self.side_bbs(by);
        if (PAWN_ATTACKS[opp_base + sq] & bbs.pawns) != 0 {
            return true;
        }
        if (KNIGHT_ATTACKS[sq] & bbs.knights) != 0 {
            return true;
        }
        if (KING_ATTACKS[sq] & bbs.kings) != 0 {
            return true;
        }
        let diag = bbs.bishops | bbs.queens;
        if diag != 0 && diag_slider_attacks_sq(sq, self.occ_all, diag) {
            return true;
        }
        let ortho = bbs.rooks | bbs.queens;
        ortho != 0 && ortho_slider_attacks_sq(sq, self.occ_all, ortho)
    }

    #[inline]
    pub fn in_check(&self, color: Color) -> bool {
        self.is_square_attacked(self.king_sq(color), color.flip())
    }

    #[inline]
    pub fn make_move(&mut self, mv: Move) -> (Undo, bool) {
        let us = self.side;
        let them = us.flip();
        let from = mv.from_sq();
        let to = mv.to_sq();
        let piece = mv.piece();
        let kind = mv.kind();

        let prev_castling = self.castling;
        let prev_ep = self.ep_sq;
        let prev_halfmove = self.halfmove;
        let prev_hash = self.hash;

        if prev_ep != NO_EP {
            self.hash ^= ZOBRIST.ep_file[file_of(prev_ep as usize)];
            self.ep_sq = NO_EP;
        }
        self.hash ^= ZOBRIST.castling[prev_castling as usize];

        let mut captured_piece = 0u8;
        match kind {
            MK_QUIET => {
                self.move_piece(us, piece, from, to);
            }
            MK_DOUBLE_PAWN => {
                self.move_piece(us, Piece::Pawn, from, to);
                let ep = match us {
                    Color::White => (from + 8) as u8,
                    Color::Black => (from - 8) as u8,
                };
                self.ep_sq = ep;
                self.hash ^= ZOBRIST.ep_file[file_of(ep as usize)];
            }
            MK_KING_CASTLE => {
                self.move_piece(us, Piece::King, from, to);
                match us {
                    Color::White => self.move_piece(us, Piece::Rook, 7, 5),
                    Color::Black => self.move_piece(us, Piece::Rook, 63, 61),
                }
            }
            MK_QUEEN_CASTLE => {
                self.move_piece(us, Piece::King, from, to);
                match us {
                    Color::White => self.move_piece(us, Piece::Rook, 0, 3),
                    Color::Black => self.move_piece(us, Piece::Rook, 56, 59),
                }
            }
            MK_CAPTURE => {
                let cell = self.board[to];
                let cap_idx = ((cell & 7) - 1) as usize;
                captured_piece = (cap_idx + 1) as u8;
                self.remove_piece(them, Piece::from_idx(cap_idx), to);
                self.move_piece(us, piece, from, to);
            }
            MK_EP_CAPTURE => {
                let cap_sq = match us {
                    Color::White => to - 8,
                    Color::Black => to + 8,
                };
                captured_piece = (Piece::Pawn.idx() + 1) as u8;
                self.remove_piece(them, Piece::Pawn, cap_sq);
                self.move_piece(us, Piece::Pawn, from, to);
            }
            MK_PROMO_KNIGHT | MK_PROMO_BISHOP | MK_PROMO_ROOK | MK_PROMO_QUEEN => {
                self.remove_piece(us, Piece::Pawn, from);
                self.put_piece(us, mv.promo_piece(), to);
            }
            _ => {
                // Promotion capture
                let cell = self.board[to];
                let cap_idx = ((cell & 7) - 1) as usize;
                captured_piece = (cap_idx + 1) as u8;
                self.remove_piece(them, Piece::from_idx(cap_idx), to);
                self.remove_piece(us, Piece::Pawn, from);
                self.put_piece(us, mv.promo_piece(), to);
            }
        }

        self.castling &= CASTLING_MASK[from] & CASTLING_MASK[to];
        self.hash ^= ZOBRIST.castling[self.castling as usize];

        if piece == Piece::Pawn || captured_piece != 0 {
            self.halfmove = 0;
        } else {
            self.halfmove += 1;
        }
        if us == Color::Black {
            self.fullmove += 1;
        }
        self.side = them;
        self.hash ^= ZOBRIST.side_to_move;

        let legal = !self.in_check(us);
        let undo = Undo {
            captured_piece,
            castling: prev_castling,
            ep_sq: prev_ep,
            halfmove: prev_halfmove,
            hash: prev_hash,
        };
        (undo, legal)
    }

    #[inline]
    pub fn unmake_move(&mut self, mv: Move, undo: Undo) {
        let them = self.side;
        let us = them.flip();
        self.side = us;
        if us == Color::Black {
            self.fullmove -= 1;
        }
        self.castling = undo.castling;
        self.ep_sq = undo.ep_sq;
        self.halfmove = undo.halfmove;

        let from = mv.from_sq();
        let to = mv.to_sq();
        let piece = mv.piece();
        let kind = mv.kind();

        match kind {
            MK_QUIET | MK_DOUBLE_PAWN => {
                self.move_piece_raw(us, piece, to, from);
            }
            MK_KING_CASTLE => {
                self.move_piece_raw(us, Piece::King, to, from);
                match us {
                    Color::White => self.move_piece_raw(us, Piece::Rook, 5, 7),
                    Color::Black => self.move_piece_raw(us, Piece::Rook, 61, 63),
                }
            }
            MK_QUEEN_CASTLE => {
                self.move_piece_raw(us, Piece::King, to, from);
                match us {
                    Color::White => self.move_piece_raw(us, Piece::Rook, 3, 0),
                    Color::Black => self.move_piece_raw(us, Piece::Rook, 59, 56),
                }
            }
            MK_CAPTURE => {
                let cap_p = Piece::from_idx((undo.captured_piece - 1) as usize);
                self.move_piece_raw(us, piece, to, from);
                self.put_piece_raw(them, cap_p, to);
            }
            MK_EP_CAPTURE => {
                let cap_sq = match us {
                    Color::White => to - 8,
                    Color::Black => to + 8,
                };
                self.move_piece_raw(us, Piece::Pawn, to, from);
                self.put_piece_raw(them, Piece::Pawn, cap_sq);
            }
            MK_PROMO_KNIGHT | MK_PROMO_BISHOP | MK_PROMO_ROOK | MK_PROMO_QUEEN => {
                self.remove_piece_raw(us, mv.promo_piece(), to);
                self.put_piece_raw(us, Piece::Pawn, from);
            }
            _ => {
                let cap_p = Piece::from_idx((undo.captured_piece - 1) as usize);
                self.remove_piece_raw(us, mv.promo_piece(), to);
                self.put_piece_raw(us, Piece::Pawn, from);
                self.put_piece_raw(them, cap_p, to);
            }
        }

        self.hash = undo.hash;
        debug_assert!(rank_of(from) < 8 && rank_of(to) < 8);
    }
}
