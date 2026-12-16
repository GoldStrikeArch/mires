//! Graphs at the edges of what the input allows.

mod support;

use expect_test::expect;
use structurizer::{structure, Block, BlockId, Cfg, DispatchStats, Options, StructureError, Term};
use support::*;

#[test]
fn single_block() {
    let out = run(vec![ret()]);
    expect![[r#"
        b0;
        return;
    "#]]
    .assert_eq(&out);
}

#[test]
fn empty_statements() {
    let out = run_cfg(cfg_with(vec![("", goto(1)), ("", ret())]));
    expect![[r#"
        ;
        ;
        return;
    "#]]
    .assert_eq(&out);
}

#[test]
fn throwing_and_unreachable_terminators() {
    let out = run(vec![cond("c0", 1, 2), throw(), unreachable()]);
    expect![[r#"
        b0;
        if (c0) {
          b1;
          throw;
        } else {
          b2;
          unreachable;
        }
    "#]]
    .assert_eq(&out);
}

#[test]
fn unreachable_blocks_are_dropped() {
    // Blocks 2 and 3 cannot be reached, and 3 even branches to a block that
    // does not exist in the reachable part.
    let out = run(vec![goto(1), ret(), goto(3), goto(2)]);
    expect![[r#"
        b0;
        b1;
        return;
    "#]]
    .assert_eq(&out);
}

#[test]
fn both_arms_of_a_branch_on_one_block() {
    let out = run(vec![cond("c0", 1, 1), ret()]);
    expect![[r#"
        b0;
        if (c0) {
        }
        b1;
        return;
    "#]]
    .assert_eq(&out);
}

#[test]
fn a_switch_with_no_cases() {
    let out = run(vec![switch("c0", &[], 1), ret()]);
    expect![[r#"
        b0;
        let $t0 = c0;
        b1;
        return;
    "#]]
    .assert_eq(&out);
}

#[test]
fn repeated_case_values_keep_the_first() {
    let out = run(vec![switch("c0", &[(1, 1), (1, 2)], 2), ret(), ret()]);
    expect![[r#"
        b0;
        if (c0 == 1) {
          b1;
          return;
        } else {
          b2;
          return;
        }
    "#]]
    .assert_eq(&out);
}

#[test]
fn a_branch_to_nowhere_is_an_error() {
    let cfg = cfg(vec![goto(7), ret()]);
    let err = structure(cfg, &Options::default()).unwrap_err();
    assert_eq!(
        err,
        StructureError::BlockOutOfRange {
            from: Some(BlockId(0)),
            target: BlockId(7)
        }
    );
    assert_eq!(err.to_string(), "block 0 branches to unknown block 7");
}

#[test]
fn an_empty_body_is_an_error() {
    let cfg: Cfg<S, S> = Cfg {
        entry: BlockId(0),
        blocks: Vec::new(),
    };
    assert_eq!(
        structure(cfg, &Options::default()).unwrap_err(),
        StructureError::EmptyCfg
    );
}

#[test]
fn an_entry_outside_the_body_is_an_error() {
    let mut cfg = cfg(vec![ret()]);
    cfg.entry = BlockId(4);
    assert_eq!(
        structure(cfg, &Options::default()).unwrap_err(),
        StructureError::EmptyCfg
    );
}

/// `n` two armed branches in a row, each joining before the next.
fn diamond_chain(n: u32) -> Cfg<S, S> {
    let mut blocks = Vec::new();
    for i in 0..n {
        let base = i * 3;
        blocks.push(Block {
            stmts: "s",
            term: Term::Cond {
                on: "c",
                then_: BlockId(base + 1),
                else_: BlockId(base + 2),
            },
        });
        blocks.push(Block {
            stmts: "s",
            term: Term::Goto(BlockId(base + 3)),
        });
        blocks.push(Block {
            stmts: "s",
            term: Term::Goto(BlockId(base + 3)),
        });
    }
    blocks.push(Block {
        stmts: "s",
        term: Term::Return,
    });
    Cfg {
        entry: BlockId(0),
        blocks,
    }
}

/// `n` genuinely nested two-armed branches (`if (c) { if (c) { ... } else { s } } else { s }`).
fn nested_branches(n: u32) -> Cfg<S, S> {
    // Layout:
    //   level i in 0..n:
    //     cond_i = 2 * i            : Cond { then: cond_{i+1} (or inner_leaf), else: else_i }
    //     else_i = 2 * i + 1        : Goto(join_i)
    //   inner_leaf = 2 * n          : Goto(join_{n-1})  (or Return when n == 0)
    //   join_{n-1-k} = 2 * n + 1 + k: Goto(join_{n-2-k}), with join_0 = Return
    let mut blocks = Vec::with_capacity((3 * n + 1) as usize);
    let inner_leaf = BlockId(2 * n);
    let join_of = |i: u32| BlockId(2 * n + 1 + (n - 1 - i));
    for i in 0..n {
        let next_then = if i + 1 < n {
            BlockId(2 * (i + 1))
        } else {
            inner_leaf
        };
        blocks.push(Block {
            stmts: "s",
            term: Term::Cond {
                on: "c",
                then_: next_then,
                else_: BlockId(2 * i + 1),
            },
        });
        blocks.push(Block {
            stmts: "s",
            term: Term::Goto(join_of(i)),
        });
    }
    if n == 0 {
        blocks.push(Block {
            stmts: "s",
            term: Term::Return,
        });
    } else {
        blocks.push(Block {
            stmts: "s",
            term: Term::Goto(join_of(n - 1)),
        });
        for k in 0..n {
            let level = n - 1 - k;
            let term = if level == 0 {
                Term::Return
            } else {
                Term::Goto(join_of(level - 1))
            };
            blocks.push(Block { stmts: "s", term });
        }
    }
    Cfg {
        entry: BlockId(0),
        blocks,
    }
}

#[test]
fn deep_nesting_falls_back_instead_of_overflowing() {
    // Sequential diamonds have O(1) nesting depth and must stay structured without fallback.
    let seq = structure(diamond_chain(400), &Options::default()).unwrap();
    assert_eq!(seq.stats.dispatch, DispatchStats::None);

    // Well inside the nesting limit: one region tree, no fallback.
    let out = structure(nested_branches(100), &Options::default()).unwrap();
    assert_eq!(out.stats.dispatch, DispatchStats::None);

    // Past it: the whole body becomes one dispatch loop, whatever its size.
    for n in [400, 1600, 3200] {
        let out = structure(nested_branches(n), &Options::default()).unwrap();
        assert_eq!(out.stats.dispatch, DispatchStats::WholeBody, "{n} branches");
        assert!(!out.stats.irreducible);
    }
}

#[test]
fn long_straight_line_goto_chain_does_not_overflow_small_stack() {
    // Mirrors large unrolled FFT butterflies (`rustfft`, `MIRES-ECO-007`): thousands of
    // straight-line `Goto` blocks must run in O(1) Rust stack without overflowing a small
    // worker-thread stack or falling back to a dispatch loop.
    let handle = std::thread::Builder::new()
        .stack_size(512 * 1024)
        .spawn(|| {
            let n: u32 = 5_000;
            let mut blocks: Vec<Block<&str, &str>> = Vec::with_capacity(n as usize + 1);
            for i in 0..n {
                blocks.push(Block {
                    stmts: "s",
                    term: Term::Goto(BlockId(i + 1)),
                });
            }
            blocks.push(Block {
                stmts: "s",
                term: Term::Return,
            });
            let out = structure(
                Cfg {
                    entry: BlockId(0),
                    blocks,
                },
                &Options::default(),
            )
            .unwrap();
            assert_eq!(out.stats.dispatch, DispatchStats::None);
        })
        .expect("spawn small-stack test thread");
    handle.join().expect("small-stack thread must not overflow");
}
