// Compiler bug (MIRES-ECO-008): `core/src/array/iter.rs:74:50` transmute refusal triggered by
// sqlparser under release-size and release-speed profiles.
// Verified 100% passing in dev profile; gated on `cfg(debug_assertions)` until fixed.
#![cfg(debug_assertions)]

use sqlparser::ast::{SetExpr, Statement};
use sqlparser::dialect::{GenericDialect, PostgreSqlDialect, SQLiteDialect};
use sqlparser::parser::Parser;

#[test]
fn parse_complex_sql_cte_join_window_and_ddl() {
    let sql = r#"
        WITH active_users AS (
            SELECT id, name, dept_id
            FROM users
            WHERE active = TRUE AND score >= 100
        )
        SELECT
            u.name,
            d.title,
            COUNT(*) AS cnt,
            RANK() OVER (PARTITION BY d.title ORDER BY u.id DESC) AS rnk
        FROM active_users u
        INNER JOIN departments d ON u.dept_id = d.id
        GROUP BY u.name, d.title, u.id
        HAVING COUNT(*) > 0
        ORDER BY rnk ASC
        LIMIT 25;

        CREATE TABLE events (
            id BIGINT PRIMARY KEY,
            kind VARCHAR(64) NOT NULL,
            payload TEXT
        );
    "#;

    let stmts = Parser::parse_sql(&PostgreSqlDialect {}, sql).expect("valid SQL");
    assert_eq!(stmts.len(), 2);

    match &stmts[0] {
        Statement::Query(q) => {
            let with = q.with.as_ref().expect("WITH CTE");
            assert_eq!(with.cte_tables.len(), 1);
            assert_eq!(with.cte_tables[0].alias.name.value, "active_users");
            match q.body.as_ref() {
                SetExpr::Select(sel) => {
                    assert_eq!(sel.projection.len(), 4);
                    assert_eq!(sel.from.len(), 1);
                    assert_eq!(sel.from[0].joins.len(), 1);
                    assert!(sel.having.is_some());
                }
                other => panic!("expected Select, got {other:?}"),
            }
        }
        other => panic!("expected Query, got {other:?}"),
    }

    assert!(matches!(stmts[1], Statement::CreateTable(_)));

    // Display roundtrip parses back identically.
    let rendered = stmts[0].to_string();
    let reparsed = Parser::parse_sql(&GenericDialect {}, &rendered).unwrap();
    assert_eq!(reparsed[0].to_string(), rendered);

    let sqlite = Parser::parse_sql(
        &SQLiteDialect {},
        "INSERT INTO kv (k, v) VALUES ('a', 1), ('b', 2)",
    )
    .unwrap();
    assert!(matches!(sqlite[0], Statement::Insert(_)));

    // Invalid SQL fails cleanly.
    assert!(Parser::parse_sql(&GenericDialect {}, "SELECT FROM WHERE").is_err());
}
