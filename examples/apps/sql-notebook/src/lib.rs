#![forbid(unsafe_code)]

//! Local-First SQL & CSV Analytics Engine (`sql-notebook`).
//!
//! Combines `sqlparser` + `csv` + `rust_decimal` + `chrono` + `serde` + `serde_json` + `mires`
//! under `#![forbid(unsafe_code)]` to stress large AST enums, exact 128-bit `Decimal` arithmetic,
//! RFC-3339 & `%r` `chrono` formatting, `HashMap` grouping, and bulk `Vec<Row>` JS FFI marshaling.

mod engine;

use std::fmt::Write as _;

use chrono::{TimeZone, Utc};
use mires::prelude::*;
use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};

pub use engine::{CellValue, QueryAstMeta, QueryResult, QuerySummary};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[js_export(rename_all = "camelCase")]
pub struct SuiteQueryDigest {
    pub label: String,
    pub output_rows: u32,
    pub filtered_rows: u32,
    pub total_net_revenue: String,
    pub checksum: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[js_export(rename_all = "camelCase")]
pub struct NotebookSuiteReport {
    pub row_count: u32,
    pub query_digests: Vec<SuiteQueryDigest>,
    pub wide_scan_rows: Vec<Vec<CellValue>>,
    pub master_digest: String,
}

/// Generates a deterministic SaaS ledger CSV with UTF-8 account names, exact `Decimal` amounts,
/// tax rates, discounts, and RFC-3339 UTC timestamps across 2025-2026.
#[js_export(rename_all = "camelCase")]
pub fn generate_sample_csv(row_count: u32) -> String {
    const ACCOUNTS: [&str; 8] = [
        "Acme, North",
        "Café Müller",
        "東京ラボ",
        "Helios Cloud",
        "Nordic Data \"AB\"",
        "Solstice AI",
        "Vanguard Ops",
        "Zephyr Labs",
    ];
    const REGIONS: [&str; 6] = [
        "us-east",
        "us-west",
        "eu-central",
        "eu-north",
        "ap-northeast",
        "sa-east",
    ];
    const TIERS: [&str; 4] = ["starter", "growth", "scale", "enterprise"];

    let mut out = String::with_capacity((row_count as usize) * 96 + 128);
    out.push_str("id,account,region,tier,amount,tax_rate,discount,quantity,created_at,refunded\n");

    let base_ts: i64 = 1_735_689_600; // 2025-01-01T00:00:00Z
    for i in 0..row_count {
        let id = i64::from(i) + 1;
        let account = ACCOUNTS[(i as usize * 3 + 1) % ACCOUNTS.len()];
        let region = REGIONS[(i as usize * 5 + 2) % REGIONS.len()];
        let tier = TIERS[(i as usize * 7 + (i as usize / 11)) % TIERS.len()];

        // Deterministic exact Decimal values via integer mantissa scaling.
        let cents: i64 = 2_500 + ((i64::from(i) * 7_919 + 1_337) % 98_500);
        let amount = Decimal::new(cents, 2);
        let tax_bps: i64 = match region {
            "eu-central" | "eu-north" => 1_900 + (i64::from(i) % 3) * 100,
            "ap-northeast" => 1_000,
            "sa-east" => 1_500,
            _ => 725 + (i64::from(i) % 4) * 50,
        };
        let tax_rate = Decimal::new(tax_bps, 4);
        let disc_bps: i64 = match tier {
            "enterprise" => 1_500,
            "scale" => 1_000,
            "growth" => 500,
            _ => 0,
        };
        let discount = Decimal::new(disc_bps, 4);
        let quantity = 1 + ((i64::from(i) * 13 + 3) % 25);
        let ts_secs = base_ts + i64::from(i) * 127_381; // spans ~350+ days across 2025-2026
        let dt = Utc
            .timestamp_opt(ts_secs, 0)
            .single()
            .expect("valid timestamp");
        let refunded = (i % 17) == 0;

        let escaped_account = escape_csv_field(account);
        let _ = writeln!(
            out,
            "{id},{escaped_account},{region},{tier},{amount},{tax_rate},{discount},{quantity},{},{refunded}",
            dt.to_rfc3339()
        );
    }

    out
}

fn escape_csv_field(field: &str) -> String {
    if field.contains(',') || field.contains('"') || field.contains('\n') {
        let mut s = String::with_capacity(field.len() + 4);
        s.push('"');
        for ch in field.chars() {
            if ch == '"' {
                s.push_str("\"\"");
            } else {
                s.push(ch);
            }
        }
        s.push('"');
        s
    } else {
        field.to_owned()
    }
}

/// Parses CSV rows and executes a SQL query using `sqlparser`, `rust_decimal`, and `chrono`.
#[js_export(rename_all = "camelCase")]
pub fn run_sql_query(csv_data: &str, sql: &str) -> Result<QueryResult, JsError> {
    let rows = engine::parse_ledger_csv(csv_data)?;
    engine::execute_query(&rows, sql)
}

/// Executes a 5-query analytical benchmark suite over 240 rows and returns a bit-stable digest
/// plus a 200+-row scan payload marshaled across `#[js_export]`.
#[js_export(rename_all = "camelCase")]
pub fn run_benchmark_suite() -> Result<NotebookSuiteReport, JsError> {
    let row_count = 240u32;
    let csv_data = generate_sample_csv(row_count);
    let rows = engine::parse_ledger_csv(&csv_data)?;

    let queries: [(&str, &str); 5] = [
        (
            "regional_revenue_rollup",
            "SELECT region, COUNT(*) AS order_cnt, SUM(amount * (1 - discount) * (1 + tax_rate)) AS net_rev, AVG(amount) AS avg_amt, MIN(amount) AS min_amt, MAX(amount) AS max_amt \
             FROM orders \
             WHERE refunded = false AND amount >= 100.00 \
             GROUP BY region \
             ORDER BY net_rev DESC, region ASC \
             LIMIT 6",
        ),
        (
            "tier_having_filter",
            "SELECT tier, region, COUNT(id) AS n, ROUND(AVG(amount * quantity), 2) AS avg_gross \
             FROM orders \
             WHERE NOT refunded AND tier IN ('growth', 'scale', 'enterprise') \
             GROUP BY tier, region \
             HAVING COUNT(id) >= 4 AND SUM(amount) > 1500 \
             ORDER BY avg_gross DESC, tier ASC, region ASC \
             LIMIT 12",
        ),
        (
            "q2_q3_window_like",
            "SELECT id, UPPER(account) AS acct_upper, YEAR(created_at) AS yr, MONTH(created_at) AS mo, ROUND(amount * (1 - discount), 2) AS disc_amt, created_at \
             FROM orders \
             WHERE created_at BETWEEN '2025-04-01T00:00:00+00:00' AND '2025-10-01T00:00:00+00:00' \
               AND (account LIKE '%Labs%' OR account LIKE '%Café%' OR account LIKE '%東京%' OR quantity >= 18) \
             ORDER BY disc_amt DESC, id ASC \
             LIMIT 25 OFFSET 2",
        ),
        (
            "global_aggregates",
            "SELECT COUNT(*) AS total_orders, SUM(quantity) AS units, SUM(amount) AS gross, MIN(created_at) AS first_ts, MAX(created_at) AS last_ts \
             FROM orders \
             WHERE refunded = false",
        ),
        (
            "wide_220_row_scan",
            "SELECT id, account, region, tier, ROUND(amount * (1 - discount) * (1 + tax_rate), 4) AS net_amount, quantity, created_at, refunded \
             FROM orders \
             WHERE refunded = false \
             ORDER BY id ASC \
             LIMIT 225",
        ),
    ];

    let mut digests = Vec::with_capacity(queries.len());
    let mut wide_scan_rows = Vec::new();
    let mut master_buf = String::new();

    for (label, sql) in queries {
        let res = engine::execute_query(&rows, sql)?;
        let _ = writeln!(
            master_buf,
            "{label}|{}|{}|{}|{}",
            res.summary.output_rows,
            res.summary.filtered_rows,
            res.summary.total_net_revenue,
            res.checksum
        );
        digests.push(SuiteQueryDigest {
            label: label.to_owned(),
            output_rows: res.summary.output_rows,
            filtered_rows: res.summary.filtered_rows,
            total_net_revenue: res.summary.total_net_revenue,
            checksum: res.checksum,
        });
        if label == "wide_220_row_scan" {
            wide_scan_rows = res.rows;
        }
    }

    let master_digest = engine::fnv1a_64_hex(master_buf.as_bytes());
    Ok(NotebookSuiteReport {
        row_count,
        query_digests: digests,
        wide_scan_rows,
        master_digest,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_csv_with_unicode_quotes_and_exact_decimals() {
        let csv = generate_sample_csv(240);
        let parsed = engine::parse_ledger_csv(&csv).expect("sample csv must parse");
        assert_eq!(parsed.len(), 240);
        assert!(parsed.iter().any(|r| r.account == "Café Müller"));
        assert!(parsed.iter().any(|r| r.account == "東京ラボ"));
        assert!(parsed.iter().any(|r| r.account == "Nordic Data \"AB\""));
        assert!(parsed.iter().any(|r| r.account == "Acme, North"));
    }

    #[test]
    fn executes_groupby_having_orderby_limit_and_chrono_ampm() {
        let csv = generate_sample_csv(240);
        let res = run_sql_query(
            &csv,
            "SELECT region, COUNT(*) AS cnt, SUM(amount) AS gross, AVG(amount) AS avg_amt \
             FROM orders \
             WHERE refunded = false \
             GROUP BY region \
             ORDER BY gross DESC \
             LIMIT 4",
        )
        .expect("query must succeed");

        assert_eq!(res.columns, vec!["region", "cnt", "gross", "avg_amt"]);
        assert_eq!(res.rows.len(), 4);
        assert_eq!(res.ast.statement_kind, "Query");
        assert_eq!(res.ast.table_name, "orders");
        assert!(res.ast.has_where);
        assert!(res.ast.has_aggregates);
        assert_eq!(res.ast.group_by_count, 1);
        assert_eq!(res.ast.limit, Some(4));
        assert!(
            res.summary.latest_ampm.contains("AM") || res.summary.latest_ampm.contains("PM"),
            "expected chrono %r AM/PM format, got {}",
            res.summary.latest_ampm
        );
    }

    #[test]
    fn rejects_invalid_sql_and_unknown_table() {
        let csv = generate_sample_csv(10);
        assert!(run_sql_query(&csv, "SELECT FROM ???").is_err());
        assert!(run_sql_query(&csv, "SELECT * FROM missing_tbl").is_err());
        assert!(run_sql_query(&csv, "DELETE FROM orders").is_err());
    }

    #[test]
    fn benchmark_suite_is_deterministic_and_marshals_over_200_rows() {
        let r1 = run_benchmark_suite().expect("suite 1");
        let r2 = run_benchmark_suite().expect("suite 2");
        assert_eq!(r1, r2);
        assert_eq!(r1.query_digests.len(), 5);
        assert!(
            r1.wide_scan_rows.len() > 200,
            "expected >200 rows in wide scan, got {}",
            r1.wide_scan_rows.len()
        );
        println!("SQL_NOTEBOOK_DIGEST={}", r1.master_digest);
    }
}
