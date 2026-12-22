#![forbid(unsafe_code)]

//! Self-hosting `syn` + `prettyplease` corpus, AST metrics visitor, deterministic
//! hashing, roundtrip/idempotence verification, and line-by-line reporting over
//! `mires`'s own Rust source tree.

use std::fmt::Write as _;
use syn::visit::{self, Visit};

pub struct CorpusFile {
    pub id: &'static str,
    pub path: &'static str,
    pub subsystem: &'static str,
    pub source: &'static str,
}

pub const CORPUS: &[CorpusFile] = &[
    CorpusFile {
        id: "mires_object_ident",
        path: "mires-object/src/ident.rs",
        subsystem: "mires-object",
        source: include_str!("../../../mires-object/src/ident.rs"),
    },
    CorpusFile {
        id: "mires_object_manifest",
        path: "mires-object/src/manifest.rs",
        subsystem: "mires-object",
        source: include_str!("../../../mires-object/src/manifest.rs"),
    },
    CorpusFile {
        id: "mires_object_index_vec",
        path: "mires-object/src/index_vec.rs",
        subsystem: "mires-object",
        source: include_str!("../../../mires-object/src/index_vec.rs"),
    },
    CorpusFile {
        id: "mires_object_jir_semantic",
        path: "mires-object/src/jir/semantic/mod.rs",
        subsystem: "mires-object",
        source: include_str!("../../../mires-object/src/jir/semantic/mod.rs"),
    },
    CorpusFile {
        id: "mires_jsast_ptr",
        path: "mires-jsast/src/ptr.rs",
        subsystem: "mires-jsast",
        source: include_str!("../../../mires-jsast/src/ptr.rs"),
    },
    CorpusFile {
        id: "mires_jsast_host",
        path: "mires-jsast/src/host.rs",
        subsystem: "mires-jsast",
        source: include_str!("../../../mires-jsast/src/host.rs"),
    },
    CorpusFile {
        id: "mires_jsast_ast",
        path: "mires-jsast/src/jsast/ast.rs",
        subsystem: "mires-jsast",
        source: include_str!("../../../mires-jsast/src/jsast/ast.rs"),
    },
    CorpusFile {
        id: "structurizer_dom",
        path: "structurizer/src/dom.rs",
        subsystem: "structurizer",
        source: include_str!("../../../structurizer/src/dom.rs"),
    },
    CorpusFile {
        id: "structurizer_region",
        path: "structurizer/src/region.rs",
        subsystem: "structurizer",
        source: include_str!("../../../structurizer/src/region.rs"),
    },
    CorpusFile {
        id: "structurizer_emit",
        path: "structurizer/src/emit.rs",
        subsystem: "structurizer",
        source: include_str!("../../../structurizer/src/emit.rs"),
    },
    CorpusFile {
        id: "mires_interp_lib",
        path: "mires-interp/src/lib.rs",
        subsystem: "mires-interp",
        source: include_str!("../../../mires-interp/src/lib.rs"),
    },
    CorpusFile {
        id: "mires_interp_value",
        path: "mires-interp/src/value.rs",
        subsystem: "mires-interp",
        source: include_str!("../../../mires-interp/src/value.rs"),
    },
    CorpusFile {
        id: "mires_interp_heap",
        path: "mires-interp/src/heap.rs",
        subsystem: "mires-interp",
        source: include_str!("../../../mires-interp/src/heap.rs"),
    },
    CorpusFile {
        id: "mires_std_panic",
        path: "mires-std/src/panic.rs",
        subsystem: "mires-std",
        source: include_str!("../../../mires-std/src/panic.rs"),
    },
    CorpusFile {
        id: "mires_std_time",
        path: "mires-std/src/time.rs",
        subsystem: "mires-std",
        source: include_str!("../../../mires-std/src/time.rs"),
    },
    CorpusFile {
        id: "mires_std_sync_once_lock",
        path: "mires-std/src/sync/once_lock.rs",
        subsystem: "mires-std",
        source: include_str!("../../../mires-std/src/sync/once_lock.rs"),
    },
    CorpusFile {
        id: "fixture_syntax_stress",
        path: "oracle/syn-selfhost/fixtures/syntax_stress.rs",
        subsystem: "fixture",
        source: include_str!("../fixtures/syntax_stress.rs"),
    },
];

pub fn find_corpus_file(id: &str) -> &'static CorpusFile {
    CORPUS
        .iter()
        .find(|entry| entry.id == id)
        .unwrap_or_else(|| panic!("unknown corpus entry id: {id}"))
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AstMetrics {
    pub items: u64,
    pub fns: u64,
    pub structs: u64,
    pub enums: u64,
    pub impls: u64,
    pub traits: u64,
    pub exprs: u64,
    pub pats: u64,
    pub types: u64,
    pub stmts: u64,
    pub attrs: u64,
    pub macros: u64,
}

impl AstMetrics {
    pub fn total_counted(&self) -> u64 {
        self.items
            + self.fns
            + self.structs
            + self.enums
            + self.impls
            + self.traits
            + self.exprs
            + self.pats
            + self.types
            + self.stmts
            + self.attrs
            + self.macros
    }

    pub fn add_assign(&mut self, other: &Self) {
        self.items += other.items;
        self.fns += other.fns;
        self.structs += other.structs;
        self.enums += other.enums;
        self.impls += other.impls;
        self.traits += other.traits;
        self.exprs += other.exprs;
        self.pats += other.pats;
        self.types += other.types;
        self.stmts += other.stmts;
        self.attrs += other.attrs;
        self.macros += other.macros;
    }

    pub fn format_fields(&self) -> String {
        format!(
            "items={}|fns={}|structs={}|enums={}|impls={}|traits={}|exprs={}|pats={}|types={}|stmts={}|attrs={}|macros={}|total={}",
            self.items,
            self.fns,
            self.structs,
            self.enums,
            self.impls,
            self.traits,
            self.exprs,
            self.pats,
            self.types,
            self.stmts,
            self.attrs,
            self.macros,
            self.total_counted(),
        )
    }
}

struct MetricsVisitor {
    metrics: AstMetrics,
}

impl<'ast> Visit<'ast> for MetricsVisitor {
    fn visit_item(&mut self, node: &'ast syn::Item) {
        self.metrics.items += 1;
        visit::visit_item(self, node);
    }

    fn visit_item_fn(&mut self, node: &'ast syn::ItemFn) {
        self.metrics.fns += 1;
        visit::visit_item_fn(self, node);
    }

    fn visit_impl_item_fn(&mut self, node: &'ast syn::ImplItemFn) {
        self.metrics.fns += 1;
        visit::visit_impl_item_fn(self, node);
    }

    fn visit_trait_item_fn(&mut self, node: &'ast syn::TraitItemFn) {
        self.metrics.fns += 1;
        visit::visit_trait_item_fn(self, node);
    }

    fn visit_foreign_item_fn(&mut self, node: &'ast syn::ForeignItemFn) {
        self.metrics.fns += 1;
        visit::visit_foreign_item_fn(self, node);
    }

    fn visit_item_struct(&mut self, node: &'ast syn::ItemStruct) {
        self.metrics.structs += 1;
        visit::visit_item_struct(self, node);
    }

    fn visit_item_enum(&mut self, node: &'ast syn::ItemEnum) {
        self.metrics.enums += 1;
        visit::visit_item_enum(self, node);
    }

    fn visit_item_impl(&mut self, node: &'ast syn::ItemImpl) {
        self.metrics.impls += 1;
        visit::visit_item_impl(self, node);
    }

    fn visit_item_trait(&mut self, node: &'ast syn::ItemTrait) {
        self.metrics.traits += 1;
        visit::visit_item_trait(self, node);
    }

    fn visit_expr(&mut self, node: &'ast syn::Expr) {
        self.metrics.exprs += 1;
        visit::visit_expr(self, node);
    }

    fn visit_pat(&mut self, node: &'ast syn::Pat) {
        self.metrics.pats += 1;
        visit::visit_pat(self, node);
    }

    fn visit_type(&mut self, node: &'ast syn::Type) {
        self.metrics.types += 1;
        visit::visit_type(self, node);
    }

    fn visit_stmt(&mut self, node: &'ast syn::Stmt) {
        self.metrics.stmts += 1;
        visit::visit_stmt(self, node);
    }

    fn visit_attribute(&mut self, node: &'ast syn::Attribute) {
        self.metrics.attrs += 1;
        visit::visit_attribute(self, node);
    }

    fn visit_macro(&mut self, node: &'ast syn::Macro) {
        self.metrics.macros += 1;
        visit::visit_macro(self, node);
    }
}

pub fn collect_metrics(file: &syn::File) -> AstMetrics {
    let mut visitor = MetricsVisitor {
        metrics: AstMetrics::default(),
    };
    visitor.visit_file(file);
    visitor.metrics
}

pub const FNV1A_64_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
pub const FNV1A_64_PRIME: u64 = 0x0000_0100_0000_01b3;

pub fn fnv1a_64_update(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV1A_64_PRIME);
    }
    hash
}

pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    fnv1a_64_update(FNV1A_64_OFFSET_BASIS, bytes)
}

const SHA256_K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity((data.len() + 9 + 63) & !63);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    let mut w = [0u32; 64];
    for block in padded.as_chunks::<64>().0 {
        for (slot, chunk) in w.iter_mut().take(16).zip(block.as_chunks::<4>().0) {
            *slot = u32::from_be_bytes(*chunk);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

pub fn sha256_hex(data: &[u8]) -> String {
    let digest = sha256(data);
    let mut hex = String::with_capacity(64);
    for b in digest {
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

pub struct ChunkDigest {
    pub start_line: usize,
    pub end_line: usize,
    pub line_count: usize,
    pub byte_len: usize,
    pub fnv64: u64,
    pub line_chain: u64,
}

pub struct FileReport {
    pub path: &'static str,
    pub subsystem: &'static str,
    pub src_bytes: usize,
    pub src_lines: usize,
    pub fmt_bytes: usize,
    pub fmt_lines: usize,
    pub src_sha256: String,
    pub fmt_sha256: String,
    pub fmt_fnv64: u64,
    pub parsed_metrics: AstMetrics,
    pub reparsed_metrics: AstMetrics,
    pub direct_ast_eq: bool,
    pub idempotent_ast_eq: bool,
    pub formatted: String,
    pub chunks: Vec<ChunkDigest>,
}

pub const CHUNK_LINE_SIZE: usize = 32;

pub fn analyze_and_verify_file(entry: &CorpusFile) -> FileReport {
    let file = syn::parse_file(entry.source)
        .unwrap_or_else(|err| panic!("syn::parse_file failed on {}: {err}", entry.path));
    let parsed_metrics = collect_metrics(&file);

    let formatted = prettyplease::unparse(&file);
    assert!(
        !formatted.is_empty(),
        "prettyplease::unparse produced empty output for {}",
        entry.path
    );

    let reparsed = syn::parse_file(&formatted).unwrap_or_else(|err| {
        panic!(
            "syn::parse_file failed on prettyplease output for {}: {err}",
            entry.path
        )
    });
    let reparsed_metrics = collect_metrics(&reparsed);

    let formatted_round2 = prettyplease::unparse(&reparsed);
    assert_eq!(
        formatted_round2, formatted,
        "prettyplease::unparse is not idempotent for {}",
        entry.path
    );

    let direct_ast_eq = reparsed == file;
    let idempotent_ast_eq = if direct_ast_eq {
        true
    } else {
        let reparsed_round2 = syn::parse_file(&formatted_round2).unwrap_or_else(|err| {
            panic!("syn::parse_file round2 failed for {}: {err}", entry.path)
        });
        reparsed_round2 == reparsed
    };
    assert!(
        idempotent_ast_eq,
        "reparsed AST failed structural idempotence equality for {}",
        entry.path
    );

    // Core item declarations must survive pretty-printing identically.
    assert_eq!(
        parsed_metrics.fns, reparsed_metrics.fns,
        "fn count drifted across roundtrip for {}",
        entry.path
    );
    assert_eq!(
        parsed_metrics.structs, reparsed_metrics.structs,
        "struct count drifted across roundtrip for {}",
        entry.path
    );
    assert_eq!(
        parsed_metrics.enums, reparsed_metrics.enums,
        "enum count drifted across roundtrip for {}",
        entry.path
    );
    assert_eq!(
        parsed_metrics.impls, reparsed_metrics.impls,
        "impl count drifted across roundtrip for {}",
        entry.path
    );
    assert_eq!(
        parsed_metrics.traits, reparsed_metrics.traits,
        "trait count drifted across roundtrip for {}",
        entry.path
    );

    let src_lines = entry.source.lines().count();
    let fmt_line_vec: Vec<&str> = formatted.lines().collect();
    let fmt_lines = fmt_line_vec.len();

    let mut chunks = Vec::new();
    let mut start = 0usize;
    while start < fmt_line_vec.len() {
        let end = (start + CHUNK_LINE_SIZE).min(fmt_line_vec.len());
        let mut chunk_fnv = FNV1A_64_OFFSET_BASIS;
        let mut line_chain = FNV1A_64_OFFSET_BASIS;
        let mut chunk_bytes = 0usize;
        for (offset, &line) in fmt_line_vec[start..end].iter().enumerate() {
            let line_no = (start + offset + 1) as u64;
            let lb = line.as_bytes();
            chunk_bytes += lb.len() + 1;
            chunk_fnv = fnv1a_64_update(chunk_fnv, lb);
            chunk_fnv = fnv1a_64_update(chunk_fnv, b"\n");

            let line_hash = fnv1a_64(lb);
            line_chain = fnv1a_64_update(line_chain, &line_no.to_le_bytes());
            line_chain = fnv1a_64_update(line_chain, &line_hash.to_le_bytes());
        }
        chunks.push(ChunkDigest {
            start_line: start + 1,
            end_line: end,
            line_count: end - start,
            byte_len: chunk_bytes,
            fnv64: chunk_fnv,
            line_chain,
        });
        start = end;
    }

    FileReport {
        path: entry.path,
        subsystem: entry.subsystem,
        src_bytes: entry.source.len(),
        src_lines,
        fmt_bytes: formatted.len(),
        fmt_lines,
        src_sha256: sha256_hex(entry.source.as_bytes()),
        fmt_sha256: sha256_hex(formatted.as_bytes()),
        fmt_fnv64: fnv1a_64(formatted.as_bytes()),
        parsed_metrics,
        reparsed_metrics,
        direct_ast_eq,
        idempotent_ast_eq,
        formatted,
        chunks,
    }
}

pub fn emit_file_report(report: &FileReport) {
    println!(
        "META|{}|subsystem={}|src_bytes={}|src_lines={}|fmt_bytes={}|fmt_lines={}|src_sha256={}|fmt_sha256={}|fmt_fnv64={:016x}|direct_ast_eq={}|idempotent_ast_eq={}",
        report.path,
        report.subsystem,
        report.src_bytes,
        report.src_lines,
        report.fmt_bytes,
        report.fmt_lines,
        report.src_sha256,
        report.fmt_sha256,
        report.fmt_fnv64,
        report.direct_ast_eq,
        report.idempotent_ast_eq,
    );
    println!(
        "AST|{}|{}",
        report.path,
        report.parsed_metrics.format_fields()
    );
    println!(
        "AST_REPARSED|{}|{}",
        report.path,
        report.reparsed_metrics.format_fields()
    );
    for chunk in &report.chunks {
        println!(
            "CHUNK|{}|{}-{}|lines={}|bytes={}|fnv64={:016x}|line_chain={:016x}",
            report.path,
            chunk.start_line,
            chunk.end_line,
            chunk.line_count,
            chunk.byte_len,
            chunk.fnv64,
            chunk.line_chain,
        );
    }
    for (idx, line) in report.formatted.lines().enumerate() {
        println!("PP|{}|{}|{}", report.path, idx + 1, line);
    }
    println!("END|{}|ok", report.path);
}

pub fn run_and_emit_file(id: &str) -> FileReport {
    let entry = find_corpus_file(id);
    let report = analyze_and_verify_file(entry);
    emit_file_report(&report);
    report
}
