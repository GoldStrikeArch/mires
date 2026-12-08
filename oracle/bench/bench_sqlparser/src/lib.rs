#![cfg_attr(not(all(target_arch = "wasm32", not(mires))), forbid(unsafe_code))]

use sqlparser::ast::{
    FromTable, Query, SetExpr, Statement, TableFactor, TableWithJoins, UpdateTableFromKind,
};
use sqlparser::dialect::{Dialect, GenericDialect, PostgreSqlDialect};
use sqlparser::parser::Parser;
use std::hint::black_box;

const PG_SUITE: &str = r#"
WITH RECURSIVE org_tree AS (
    SELECT id, parent_id, dept, name, 0 AS depth
    FROM organizations
    WHERE parent_id IS NULL
    UNION ALL
    SELECT o.id, o.parent_id, o.dept, o.name, t.depth + 1
    FROM organizations o
    INNER JOIN org_tree t ON o.parent_id = t.id
    WHERE t.depth < 8
)
SELECT
    t.dept,
    t.name,
    COUNT(l.id) AS entry_count,
    SUM(l.amount) OVER (
        PARTITION BY t.dept
        ORDER BY l.created_at
        ROWS BETWEEN 3 PRECEDING AND CURRENT ROW
    ) AS rolling_total,
    ROW_NUMBER() OVER (PARTITION BY t.dept ORDER BY l.amount DESC, l.id ASC) AS rank_in_dept,
    CASE
        WHEN SUM(l.amount) >= 10000 THEN 'tier_a'
        WHEN SUM(l.amount) >= 2500 THEN 'tier_b'
        ELSE 'tier_c'
    END AS revenue_tier
FROM org_tree t
INNER JOIN ledger_entries l ON l.org_id = t.id
LEFT JOIN audit_flags f ON f.entry_id = l.id AND f.resolved = FALSE
WHERE l.status = 'posted' AND f.id IS NULL
GROUP BY t.dept, t.name, l.amount, l.created_at, l.id
HAVING COUNT(l.id) >= 1
ORDER BY t.dept ASC, rolling_total DESC
LIMIT 50 OFFSET 10;

CREATE TABLE billing_accounts (
    id BIGINT PRIMARY KEY,
    org_id BIGINT NOT NULL REFERENCES organizations (id),
    account_code VARCHAR(64) NOT NULL UNIQUE,
    currency CHAR(3) NOT NULL DEFAULT 'USD',
    credit_limit NUMERIC(12, 2) NOT NULL DEFAULT 0.00 CHECK (credit_limit >= 0),
    active BOOLEAN NOT NULL DEFAULT TRUE
);

CREATE INDEX idx_billing_org_active ON billing_accounts (org_id, active);

INSERT INTO billing_summary (id, org_id, total_amount, updated_at)
SELECT
    l.org_id,
    l.org_id,
    COALESCE(SUM(l.amount), 0),
    MAX(l.created_at)
FROM ledger_entries l
WHERE l.status = 'posted'
GROUP BY l.org_id
ON CONFLICT (id) DO UPDATE
SET total_amount = EXCLUDED.total_amount, updated_at = EXCLUDED.updated_at
RETURNING id, total_amount;

UPDATE billing_accounts AS b
SET credit_limit = b.credit_limit + s.delta_amount, active = TRUE
FROM staged_adjustments AS s
WHERE b.id = s.account_id AND s.approved = TRUE AND (s.delta_amount > 0 OR b.active = FALSE);

DELETE FROM staged_adjustments
WHERE approved = TRUE AND created_at < '2026-01-01';
"#;

const GENERIC_SUITE: &str = r#"
SELECT
    a.id,
    a.account_code,
    COALESCE(CAST(a.credit_limit * 1.15 - 25.50 AS NUMERIC(12, 2)), 0.00) AS adjusted_limit
FROM billing_accounts a
WHERE a.active = TRUE
  AND EXISTS (
      SELECT 1
      FROM ledger_entries l
      WHERE l.org_id = a.org_id
        AND l.amount > 100
        AND l.status IN (
            SELECT s.code
            FROM valid_statuses s
            WHERE s.enabled = TRUE AND (s.priority >= 2 OR s.is_default = TRUE)
        )
  )
  AND (a.currency = 'USD' OR (a.currency = 'EUR' AND a.credit_limit >= 500.00))
ORDER BY adjusted_limit DESC, a.id ASC;
"#;

#[derive(Default)]
struct AstStats {
    statements: u32,
    queries: u32,
    table_factors: u32,
    joins: u32,
}

fn count_table_factor(tf: &TableFactor, stats: &mut AstStats) {
    stats.table_factors = stats.table_factors.wrapping_add(1);
    match tf {
        TableFactor::Derived { subquery, .. } => count_query(subquery, stats),
        TableFactor::NestedJoin {
            table_with_joins, ..
        } => count_table_with_joins(table_with_joins, stats),
        _ => {}
    }
}

fn count_table_with_joins(twj: &TableWithJoins, stats: &mut AstStats) {
    count_table_factor(&twj.relation, stats);
    for join in &twj.joins {
        stats.joins = stats.joins.wrapping_add(1);
        count_table_factor(&join.relation, stats);
    }
}

fn count_set_expr(expr: &SetExpr, stats: &mut AstStats) {
    match expr {
        SetExpr::Select(sel) => {
            for twj in &sel.from {
                count_table_with_joins(twj, stats);
            }
        }
        SetExpr::Query(q) => count_query(q, stats),
        SetExpr::SetOperation { left, right, .. } => {
            count_set_expr(left, stats);
            count_set_expr(right, stats);
        }
        SetExpr::Insert(stmt)
        | SetExpr::Update(stmt)
        | SetExpr::Delete(stmt)
        | SetExpr::Merge(stmt) => count_statement(stmt, stats),
        _ => {}
    }
}

fn count_query(q: &Query, stats: &mut AstStats) {
    stats.queries = stats.queries.wrapping_add(1);
    if let Some(with) = &q.with {
        for cte in &with.cte_tables {
            count_query(&cte.query, stats);
        }
    }
    count_set_expr(&q.body, stats);
}

fn count_statement(stmt: &Statement, stats: &mut AstStats) {
    stats.statements = stats.statements.wrapping_add(1);
    match stmt {
        Statement::Query(q) => count_query(q, stats),
        Statement::Insert(ins) => {
            if let Some(source) = &ins.source {
                count_query(source, stats);
            }
        }
        Statement::Update(upd) => {
            count_table_with_joins(&upd.table, stats);
            if let Some(from) = &upd.from {
                let tables = match from {
                    UpdateTableFromKind::BeforeSet(t) | UpdateTableFromKind::AfterSet(t) => t,
                };
                for twj in tables {
                    count_table_with_joins(twj, stats);
                }
            }
        }
        Statement::Delete(del) => {
            let tables = match &del.from {
                FromTable::WithFromKeyword(t) | FromTable::WithoutKeyword(t) => t,
            };
            for twj in tables {
                count_table_with_joins(twj, stats);
            }
        }
        _ => {}
    }
}

fn fnv1a_step(mut h: u32, bytes: &[u8]) -> u32 {
    for &b in bytes {
        h ^= u32::from(b);
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

fn parse_and_roundtrip(dialect: &dyn Dialect, sql: &str, h: &mut u32, stats: &mut AstStats) {
    let stmts = Parser::parse_sql(dialect, sql).expect("valid SQL suite");
    let mut rendered = String::with_capacity(sql.len() * 2);
    for (idx, stmt) in stmts.iter().enumerate() {
        count_statement(stmt, stats);
        if idx > 0 {
            rendered.push_str(";\n");
        }
        let s = stmt.to_string();
        *h = fnv1a_step(*h, s.as_bytes());
        rendered.push_str(&s);
    }
    let reparsed = Parser::parse_sql(dialect, &rendered).expect("reparse rendered SQL");
    assert_eq!(stmts, reparsed, "SQL AST round-trip mismatch");
}

pub fn run_once() -> u32 {
    let mut h: u32 = 0x811c_9dc5;
    let mut stats = AstStats::default();

    parse_and_roundtrip(
        &PostgreSqlDialect {},
        black_box(PG_SUITE),
        &mut h,
        &mut stats,
    );
    parse_and_roundtrip(
        &GenericDialect {},
        black_box(GENERIC_SUITE),
        &mut h,
        &mut stats,
    );

    assert_eq!(stats.statements, 7, "expected 7 SQL statements");
    assert!(stats.queries >= 4, "expected CTE + subquery AST nodes");
    assert!(stats.joins >= 3, "expected multi-table joins");

    h = fnv1a_step(h, &stats.statements.to_le_bytes());
    h = fnv1a_step(h, &stats.queries.to_le_bytes());
    h = fnv1a_step(h, &stats.table_factors.to_le_bytes());
    h = fnv1a_step(h, &stats.joins.to_le_bytes());
    h
}

pub fn run_iters(iters: u32) -> u32 {
    let mut acc: u32 = 0;
    for i in 0..iters {
        acc = acc.wrapping_add(run_once() ^ i);
    }
    black_box(acc)
}

#[cfg(mires)]
#[mires::js_export(raw)]
pub fn bench_checksum() -> u32 {
    run_once()
}

#[cfg(mires)]
#[mires::js_export(raw)]
pub fn bench_run(iters: u32) -> u32 {
    run_iters(iters)
}

#[cfg(all(target_arch = "wasm32", not(mires)))]
#[unsafe(no_mangle)]
pub extern "C" fn bench_checksum() -> u32 {
    run_once()
}

#[cfg(all(target_arch = "wasm32", not(mires)))]
#[unsafe(no_mangle)]
pub extern "C" fn bench_run(iters: u32) -> u32 {
    run_iters(iters)
}
