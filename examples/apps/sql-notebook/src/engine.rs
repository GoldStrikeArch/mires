#![forbid(unsafe_code)]

use std::cmp::Ordering;
use std::collections::HashMap;
use std::str::FromStr;

use chrono::{DateTime, Datelike, Timelike, Utc};
use mires::prelude::*;
use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};
use sqlparser::ast::{
    BinaryOperator, Expr, Function, FunctionArg, FunctionArgExpr, FunctionArguments, GroupByExpr,
    InTarget, LimitClause, OrderByKind, OrderBySort, Query, Select, SelectItem, SetExpr, Statement,
    TableFactor, UnaryOperator, Value,
};
use sqlparser::dialect::GenericDialect;
use sqlparser::parser::Parser;

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct LedgerRow {
    pub id: i64,
    pub account: String,
    pub region: String,
    pub tier: String,
    pub amount: Decimal,
    pub tax_rate: Decimal,
    pub discount: Decimal,
    pub quantity: i64,
    pub created_at: DateTime<Utc>,
    pub refunded: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum EvalVal {
    Null,
    Int(i64),
    Dec(Decimal),
    Text(String),
    Bool(bool),
    Timestamp(DateTime<Utc>),
}

impl EvalVal {
    pub fn to_decimal(&self) -> Option<Decimal> {
        match self {
            Self::Int(v) => Some(Decimal::from(*v)),
            Self::Dec(d) => Some(*d),
            Self::Text(s) => Decimal::from_str(s.trim()).ok(),
            _ => None,
        }
    }

    pub fn to_timestamp(&self) -> Option<DateTime<Utc>> {
        match self {
            Self::Timestamp(dt) => Some(*dt),
            Self::Text(s) => DateTime::parse_from_rfc3339(s.trim())
                .ok()
                .map(|dt| dt.with_timezone(&Utc)),
            _ => None,
        }
    }

    pub fn to_bool(&self) -> bool {
        match self {
            Self::Bool(b) => *b,
            Self::Int(v) => *v != 0,
            Self::Dec(d) => !d.is_zero(),
            Self::Text(s) => !s.is_empty(),
            Self::Timestamp(_) => true,
            Self::Null => false,
        }
    }

    pub fn canonical_text(&self) -> String {
        match self {
            Self::Null => String::from("NULL"),
            Self::Int(v) => v.to_string(),
            Self::Dec(d) => d.normalize().to_string(),
            Self::Text(s) => s.clone(),
            Self::Bool(b) => b.to_string(),
            Self::Timestamp(dt) => dt.to_rfc3339(),
        }
    }

    pub fn cmp_sql(&self, other: &Self) -> Ordering {
        match (self, other) {
            (Self::Null, Self::Null) => Ordering::Equal,
            (Self::Null, _) => Ordering::Less,
            (_, Self::Null) => Ordering::Greater,
            (Self::Int(a), Self::Int(b)) => a.cmp(b),
            (Self::Dec(a), Self::Dec(b)) => a.cmp(b),
            (Self::Int(a), Self::Dec(b)) => Decimal::from(*a).cmp(b),
            (Self::Dec(a), Self::Int(b)) => a.cmp(&Decimal::from(*b)),
            (Self::Bool(a), Self::Bool(b)) => a.cmp(b),
            (Self::Timestamp(a), Self::Timestamp(b)) => a.cmp(b),
            (Self::Timestamp(a), Self::Text(b)) => match DateTime::parse_from_rfc3339(b) {
                Ok(dt) => a.cmp(&dt.with_timezone(&Utc)),
                Err(_) => a.to_rfc3339().cmp(b),
            },
            (Self::Text(a), Self::Timestamp(b)) => match DateTime::parse_from_rfc3339(a) {
                Ok(dt) => dt.with_timezone(&Utc).cmp(b),
                Err(_) => a.cmp(&b.to_rfc3339()),
            },
            (Self::Text(a), Self::Text(b)) => a.cmp(b),
            _ => self.canonical_text().cmp(&other.canonical_text()),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[js_export(tag = "kind", rename_all = "camelCase")]
pub enum CellValue {
    Null,
    Int { value: i64 },
    Decimal { value: String },
    Text { value: String },
    Bool { value: bool },
    Timestamp { rfc3339: String },
}

impl From<&EvalVal> for CellValue {
    fn from(val: &EvalVal) -> Self {
        match val {
            EvalVal::Null => Self::Null,
            EvalVal::Int(v) => Self::Int { value: *v },
            EvalVal::Dec(d) => Self::Decimal {
                value: d.round_dp(4).normalize().to_string(),
            },
            EvalVal::Text(s) => Self::Text { value: s.clone() },
            EvalVal::Bool(b) => Self::Bool { value: *b },
            EvalVal::Timestamp(dt) => Self::Timestamp {
                rfc3339: dt.to_rfc3339(),
            },
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[js_export(rename_all = "camelCase")]
pub struct QueryAstMeta {
    pub statement_kind: String,
    pub table_name: String,
    pub projection_count: u32,
    pub has_where: bool,
    pub has_having: bool,
    pub group_by_count: u32,
    pub order_by_count: u32,
    pub limit: Option<u32>,
    pub offset: u32,
    pub has_aggregates: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[js_export(rename_all = "camelCase")]
pub struct QuerySummary {
    pub input_rows: u32,
    pub filtered_rows: u32,
    pub output_rows: u32,
    pub total_net_revenue: String,
    pub earliest_utc: String,
    pub latest_ampm: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[js_export(rename_all = "camelCase")]
pub struct QueryResult {
    pub columns: Vec<String>,
    pub rows: Vec<Vec<CellValue>>,
    pub summary: QuerySummary,
    pub ast: QueryAstMeta,
    pub json_report: String,
    pub checksum: String,
}

pub fn parse_ledger_csv(csv_data: &str) -> Result<Vec<LedgerRow>, JsError> {
    let mut reader = csv::ReaderBuilder::new()
        .has_headers(true)
        .trim(csv::Trim::Fields)
        .from_reader(csv_data.as_bytes());
    let mut rows = Vec::new();
    for (idx, record) in reader.deserialize::<LedgerRow>().enumerate() {
        let row = record.map_err(|e| JsError::new(format!("csv row {}: {e}", idx + 1)))?;
        rows.push(row);
    }
    Ok(rows)
}

pub fn execute_query(rows: &[LedgerRow], sql: &str) -> Result<QueryResult, JsError> {
    let dialect = GenericDialect {};
    let statements = Parser::parse_sql(&dialect, sql)
        .map_err(|e| JsError::new(format!("sql parse error: {e}")))?;
    if statements.len() != 1 {
        return Err(JsError::new(format!(
            "expected exactly 1 SQL statement, got {}",
            statements.len()
        )));
    }
    let stmt = &statements[0];
    let statement_kind = describe_statement_kind(stmt).to_owned();
    let Statement::Query(query) = stmt else {
        return Err(JsError::new(format!(
            "unsupported SQL statement kind: {statement_kind}"
        )));
    };

    eval_query_ast(rows, query, statement_kind)
}

fn describe_statement_kind(stmt: &Statement) -> &'static str {
    match stmt {
        Statement::Query(_) => "Query",
        Statement::Insert(_) => "Insert",
        Statement::Update(_) => "Update",
        Statement::Delete(_) => "Delete",
        Statement::CreateTable(_) => "CreateTable",
        Statement::CreateView(_) => "CreateView",
        Statement::CreateIndex(_) => "CreateIndex",
        Statement::AlterTable(_) => "AlterTable",
        Statement::Drop { .. } => "Drop",
        Statement::Explain { .. } => "Explain",
        Statement::ShowTables { .. } => "ShowTables",
        Statement::StartTransaction { .. } => "StartTransaction",
        Statement::Commit { .. } => "Commit",
        Statement::Rollback { .. } => "Rollback",
        _ => "Other",
    }
}

fn eval_query_ast(
    all_rows: &[LedgerRow],
    query: &Query,
    statement_kind: String,
) -> Result<QueryResult, JsError> {
    let SetExpr::Select(select) = query.body.as_ref() else {
        return Err(JsError::new("only SELECT queries are supported"));
    };

    let table_name = extract_table_name(select)?;
    if !table_name.eq_ignore_ascii_case("orders") {
        return Err(JsError::new(format!(
            "unknown table `{table_name}` (expected `orders`)"
        )));
    }

    // 1. Filter WHERE
    let mut filtered: Vec<&LedgerRow> = Vec::with_capacity(all_rows.len());
    for row in all_rows {
        let keep = match &select.selection {
            Some(pred) => eval_row_expr(pred, row)?.to_bool(),
            None => true,
        };
        if keep {
            filtered.push(row);
        }
    }

    // 2. Inspect GROUP BY + aggregates
    let group_exprs: Vec<&Expr> = match &select.group_by {
        GroupByExpr::Expressions(exprs, _) => exprs.iter().collect(),
        GroupByExpr::All(_) => Vec::new(),
    };

    let has_aggregates = select.projection.iter().any(|item| match item {
        SelectItem::UnnamedExpr(e) | SelectItem::ExprWithAlias { expr: e, .. } => {
            expr_contains_aggregate(e)
        }
        _ => false,
    }) || select.having.as_ref().is_some_and(expr_contains_aggregate);

    let (columns, mut eval_rows) = if !group_exprs.is_empty() || has_aggregates {
        eval_grouped(select, &filtered, &group_exprs)?
    } else {
        eval_projected(select, &filtered)?
    };

    // 3. ORDER BY
    let order_exprs = match &query.order_by {
        Some(ob) => match &ob.kind {
            OrderByKind::Expressions(list) => list.as_slice(),
            OrderByKind::All(_) => &[],
        },
        None => &[],
    };

    if !order_exprs.is_empty() {
        let col_index: HashMap<String, usize> = columns
            .iter()
            .enumerate()
            .map(|(i, c)| (c.to_ascii_lowercase(), i))
            .collect();

        // Precompute sort keys so comparator is infallible and deterministic.
        let mut keyed: Vec<(Vec<(EvalVal, bool)>, Vec<EvalVal>)> =
            Vec::with_capacity(eval_rows.len());
        for (row_idx, row_vals) in eval_rows.into_iter().enumerate() {
            let mut keys = Vec::with_capacity(order_exprs.len());
            for oe in order_exprs {
                let desc = matches!(oe.options.sort, Some(OrderBySort::Desc));
                let val = resolve_order_key(&oe.expr, &col_index, &row_vals, &filtered, row_idx)?;
                keys.push((val, desc));
            }
            keyed.push((keys, row_vals));
        }

        keyed.sort_by(|(ka, ra), (kb, rb)| {
            for ((va, desc), (vb, _)) in ka.iter().zip(kb.iter()) {
                let ord = va.cmp_sql(vb);
                let dir = if *desc { ord.reverse() } else { ord };
                if dir != Ordering::Equal {
                    return dir;
                }
            }
            // Deterministic tie-breaker across all output columns.
            for (va, vb) in ra.iter().zip(rb.iter()) {
                let ord = va.cmp_sql(vb);
                if ord != Ordering::Equal {
                    return ord;
                }
            }
            Ordering::Equal
        });

        eval_rows = keyed.into_iter().map(|(_, r)| r).collect();
    } else if !group_exprs.is_empty() {
        // Ensure deterministic row order for un-ordered GROUP BY queries across HashMap seeds.
        eval_rows.sort_by(|a, b| {
            for (va, vb) in a.iter().zip(b.iter()) {
                let ord = va.cmp_sql(vb);
                if ord != Ordering::Equal {
                    return ord;
                }
            }
            Ordering::Equal
        });
    }

    // 4. LIMIT & OFFSET
    let (limit_opt, offset_val) = extract_limit_offset(query)?;
    if offset_val > 0 {
        if offset_val >= eval_rows.len() {
            eval_rows.clear();
        } else {
            eval_rows = eval_rows.split_off(offset_val);
        }
    }
    if let Some(lim) = limit_opt {
        eval_rows.truncate(lim);
    }

    // 5. Summary stats using exact 128-bit Decimal & chrono formatting (including `%r` nested statics)
    let mut total_net = Decimal::ZERO;
    let mut earliest: Option<DateTime<Utc>> = None;
    let mut latest: Option<DateTime<Utc>> = None;
    for r in &filtered {
        let net = r.amount * (Decimal::ONE - r.discount) * (Decimal::ONE + r.tax_rate);
        total_net += net;
        earliest = Some(match earliest {
            Some(prev) => prev.min(r.created_at),
            None => r.created_at,
        });
        latest = Some(match latest {
            Some(prev) => prev.max(r.created_at),
            None => r.created_at,
        });
    }

    let earliest_utc = earliest
        .map(|dt| dt.to_rfc3339())
        .unwrap_or_else(|| String::from("none"));
    // Exercises chrono's `%r` AM/PM strftime formatter backed by nested static `T_FMT_AMPM`.
    let latest_ampm = latest
        .map(|dt| dt.format("%r %Y-%m-%d").to_string())
        .unwrap_or_else(|| String::from("none"));

    let summary = QuerySummary {
        input_rows: all_rows.len() as u32,
        filtered_rows: filtered.len() as u32,
        output_rows: eval_rows.len() as u32,
        total_net_revenue: total_net.round_dp(4).normalize().to_string(),
        earliest_utc,
        latest_ampm,
    };

    let ast = QueryAstMeta {
        statement_kind,
        table_name,
        projection_count: select.projection.len() as u32,
        has_where: select.selection.is_some(),
        has_having: select.having.is_some(),
        group_by_count: group_exprs.len() as u32,
        order_by_count: order_exprs.len() as u32,
        limit: limit_opt.map(|n| n as u32),
        offset: offset_val as u32,
        has_aggregates,
    };

    let out_rows: Vec<Vec<CellValue>> = eval_rows
        .iter()
        .map(|row| row.iter().map(CellValue::from).collect())
        .collect();

    #[derive(Serialize)]
    struct CanonicalReport<'a> {
        columns: &'a [String],
        rows: &'a [Vec<CellValue>],
        summary: &'a QuerySummary,
        ast: &'a QueryAstMeta,
    }

    let json_report = serde_json::to_string(&CanonicalReport {
        columns: &columns,
        rows: &out_rows,
        summary: &summary,
        ast: &ast,
    })
    .map_err(|e| JsError::new(format!("serde_json encode error: {e}")))?;

    let checksum = fnv1a_64_hex(json_report.as_bytes());

    Ok(QueryResult {
        columns,
        rows: out_rows,
        summary,
        ast,
        json_report,
        checksum,
    })
}

fn extract_table_name(select: &Select) -> Result<String, JsError> {
    let Some(first_from) = select.from.first() else {
        return Err(JsError::new("SELECT query requires a FROM table"));
    };
    match &first_from.relation {
        TableFactor::Table { name, .. } => Ok(name.to_string()),
        other => Err(JsError::new(format!("unsupported FROM target: {other}"))),
    }
}

fn extract_limit_offset(query: &Query) -> Result<(Option<usize>, usize), JsError> {
    let Some(clause) = &query.limit_clause else {
        return Ok((None, 0));
    };
    match clause {
        LimitClause::LimitOffset { limit, offset, .. } => {
            let lim = match limit {
                Some(e) => Some(eval_const_usize(e)?),
                None => None,
            };
            let off = match offset {
                Some(o) => eval_const_usize(&o.value)?,
                None => 0,
            };
            Ok((lim, off))
        }
        LimitClause::OffsetCommaLimit { offset, limit } => {
            Ok((Some(eval_const_usize(limit)?), eval_const_usize(offset)?))
        }
    }
}

fn eval_const_usize(expr: &Expr) -> Result<usize, JsError> {
    match expr {
        Expr::Value(v) => match &v.value {
            Value::Number(n, _) => n
                .parse::<usize>()
                .map_err(|e| JsError::new(format!("invalid integer `{n}`: {e}"))),
            other => Err(JsError::new(format!(
                "expected integer literal, got {other}"
            ))),
        },
        other => Err(JsError::new(format!(
            "expected integer literal, got {other}"
        ))),
    }
}

fn eval_projected(
    select: &Select,
    rows: &[&LedgerRow],
) -> Result<(Vec<String>, Vec<Vec<EvalVal>>), JsError> {
    let mut columns = Vec::new();
    let mut expanded_wildcard = false;

    for (idx, item) in select.projection.iter().enumerate() {
        match item {
            SelectItem::Wildcard(_) => {
                expanded_wildcard = true;
                for name in [
                    "id",
                    "account",
                    "region",
                    "tier",
                    "amount",
                    "tax_rate",
                    "discount",
                    "quantity",
                    "created_at",
                    "refunded",
                ] {
                    columns.push(name.to_owned());
                }
            }
            SelectItem::UnnamedExpr(e) => columns.push(expr_default_name(e, idx)),
            SelectItem::ExprWithAlias { alias, .. } => columns.push(alias.value.clone()),
            SelectItem::QualifiedWildcard(_, _) | SelectItem::ExprWithAliases { .. } => {
                return Err(JsError::new("unsupported select projection item"));
            }
        }
    }

    let mut out = Vec::with_capacity(rows.len());
    for row in rows {
        let mut vals = Vec::with_capacity(columns.len());
        for item in &select.projection {
            match item {
                SelectItem::Wildcard(_) => {
                    vals.push(EvalVal::Int(row.id));
                    vals.push(EvalVal::Text(row.account.clone()));
                    vals.push(EvalVal::Text(row.region.clone()));
                    vals.push(EvalVal::Text(row.tier.clone()));
                    vals.push(EvalVal::Dec(row.amount));
                    vals.push(EvalVal::Dec(row.tax_rate));
                    vals.push(EvalVal::Dec(row.discount));
                    vals.push(EvalVal::Int(row.quantity));
                    vals.push(EvalVal::Timestamp(row.created_at));
                    vals.push(EvalVal::Bool(row.refunded));
                }
                SelectItem::UnnamedExpr(e) | SelectItem::ExprWithAlias { expr: e, .. } => {
                    vals.push(eval_row_expr(e, row)?);
                }
                SelectItem::QualifiedWildcard(_, _) | SelectItem::ExprWithAliases { .. } => {
                    let _ = expanded_wildcard;
                    return Err(JsError::new("unsupported select projection item"));
                }
            }
        }
        out.push(vals);
    }

    Ok((columns, out))
}

fn eval_grouped(
    select: &Select,
    rows: &[&LedgerRow],
    group_exprs: &[&Expr],
) -> Result<(Vec<String>, Vec<Vec<EvalVal>>), JsError> {
    let mut columns = Vec::with_capacity(select.projection.len());
    for (idx, item) in select.projection.iter().enumerate() {
        match item {
            SelectItem::UnnamedExpr(e) => columns.push(expr_default_name(e, idx)),
            SelectItem::ExprWithAlias { alias, .. } => columns.push(alias.value.clone()),
            _ => return Err(JsError::new("wildcard not allowed in grouped query")),
        }
    }

    let mut groups: HashMap<Vec<EvalVal>, Vec<&LedgerRow>> = HashMap::new();
    if group_exprs.is_empty() {
        groups.insert(Vec::new(), rows.to_vec());
    } else {
        for row in rows {
            let mut key = Vec::with_capacity(group_exprs.len());
            for ge in group_exprs {
                key.push(eval_row_expr(ge, row)?);
            }
            groups.entry(key).or_default().push(*row);
        }
    }

    let mut out = Vec::with_capacity(groups.len());
    for (_key, bucket) in groups {
        if let Some(having) = &select.having {
            if !eval_group_expr(having, &bucket)?.to_bool() {
                continue;
            }
        }
        let mut row_vals = Vec::with_capacity(select.projection.len());
        for item in &select.projection {
            match item {
                SelectItem::UnnamedExpr(e) | SelectItem::ExprWithAlias { expr: e, .. } => {
                    row_vals.push(eval_group_expr(e, &bucket)?);
                }
                _ => return Err(JsError::new("wildcard not allowed in grouped query")),
            }
        }
        out.push(row_vals);
    }

    Ok((columns, out))
}

fn resolve_order_key(
    expr: &Expr,
    col_index: &HashMap<String, usize>,
    projected_row: &[EvalVal],
    filtered: &[&LedgerRow],
    row_idx: usize,
) -> Result<EvalVal, JsError> {
    if let Expr::Identifier(ident) = expr {
        if let Some(&idx) = col_index.get(&ident.value.to_ascii_lowercase()) {
            return Ok(projected_row[idx].clone());
        }
    }
    let key_name = expr.to_string().to_ascii_lowercase();
    if let Some(&idx) = col_index.get(&key_name) {
        return Ok(projected_row[idx].clone());
    }
    if let Some(base_row) = filtered.get(row_idx) {
        return eval_row_expr(expr, base_row);
    }
    Err(JsError::new(format!(
        "ORDER BY expression `{expr}` not found in SELECT projection"
    )))
}

fn expr_default_name(expr: &Expr, idx: usize) -> String {
    match expr {
        Expr::Identifier(ident) => ident.value.clone(),
        Expr::CompoundIdentifier(parts) => parts
            .last()
            .map(|p| p.value.clone())
            .unwrap_or_else(|| format!("col_{idx}")),
        other => other.to_string(),
    }
}

fn expr_contains_aggregate(expr: &Expr) -> bool {
    match expr {
        Expr::Function(f) => {
            let name = f.name.to_string().to_ascii_uppercase();
            if matches!(name.as_str(), "COUNT" | "SUM" | "AVG" | "MIN" | "MAX") {
                return true;
            }
            if let FunctionArguments::List(list) = &f.args {
                list.args.iter().any(|arg| match arg {
                    FunctionArg::Unnamed(FunctionArgExpr::Expr(e))
                    | FunctionArg::Named {
                        arg: FunctionArgExpr::Expr(e),
                        ..
                    } => expr_contains_aggregate(e),
                    _ => false,
                })
            } else {
                false
            }
        }
        Expr::BinaryOp { left, right, .. } => {
            expr_contains_aggregate(left) || expr_contains_aggregate(right)
        }
        Expr::UnaryOp { expr, .. } | Expr::Nested(expr) => expr_contains_aggregate(expr),
        _ => false,
    }
}

fn eval_group_expr(expr: &Expr, bucket: &[&LedgerRow]) -> Result<EvalVal, JsError> {
    match expr {
        Expr::Function(func) if is_aggregate_name(func) => eval_aggregate_func(func, bucket),
        Expr::BinaryOp { left, op, right } => {
            let lv = eval_group_expr(left, bucket)?;
            let rv = eval_group_expr(right, bucket)?;
            apply_binary_op(&lv, op, &rv)
        }
        Expr::UnaryOp { op, expr } => {
            let v = eval_group_expr(expr, bucket)?;
            apply_unary_op(op, &v)
        }
        Expr::Nested(inner) => eval_group_expr(inner, bucket),
        Expr::Function(func) => {
            let args = extract_func_args(func)?;
            let mut vals = Vec::with_capacity(args.len());
            for a in args {
                vals.push(eval_group_expr(a, bucket)?);
            }
            apply_scalar_func(&func.name.to_string(), &vals)
        }
        other => {
            let Some(first) = bucket.first() else {
                return Ok(EvalVal::Null);
            };
            eval_row_expr(other, first)
        }
    }
}

fn is_aggregate_name(func: &Function) -> bool {
    let name = func.name.to_string().to_ascii_uppercase();
    matches!(name.as_str(), "COUNT" | "SUM" | "AVG" | "MIN" | "MAX")
}

fn eval_aggregate_func(func: &Function, bucket: &[&LedgerRow]) -> Result<EvalVal, JsError> {
    let name = func.name.to_string().to_ascii_uppercase();
    let arg_list = match &func.args {
        FunctionArguments::List(list) => &list.args,
        _ => {
            return Err(JsError::new(format!(
                "aggregate `{name}` requires argument list"
            )))
        }
    };

    if name == "COUNT" {
        if arg_list.len() == 1 {
            if matches!(arg_list[0], FunctionArg::Unnamed(FunctionArgExpr::Wildcard)) {
                return Ok(EvalVal::Int(bucket.len() as i64));
            }
        }
        let expr = extract_single_arg_expr(&name, arg_list)?;
        let mut count = 0i64;
        for row in bucket {
            if !matches!(eval_row_expr(expr, row)?, EvalVal::Null) {
                count += 1;
            }
        }
        return Ok(EvalVal::Int(count));
    }

    let expr = extract_single_arg_expr(&name, arg_list)?;
    match name.as_str() {
        "SUM" => {
            let mut sum = Decimal::ZERO;
            let mut any = false;
            for row in bucket {
                let v = eval_row_expr(expr, row)?;
                if let Some(d) = v.to_decimal() {
                    sum += d;
                    any = true;
                }
            }
            Ok(if any {
                EvalVal::Dec(sum)
            } else {
                EvalVal::Null
            })
        }
        "AVG" => {
            let mut sum = Decimal::ZERO;
            let mut count = 0i64;
            for row in bucket {
                let v = eval_row_expr(expr, row)?;
                if let Some(d) = v.to_decimal() {
                    sum += d;
                    count += 1;
                }
            }
            if count == 0 {
                Ok(EvalVal::Null)
            } else {
                Ok(EvalVal::Dec((sum / Decimal::from(count)).round_dp(4)))
            }
        }
        "MIN" | "MAX" => {
            let mut best: Option<EvalVal> = None;
            for row in bucket {
                let v = eval_row_expr(expr, row)?;
                if matches!(v, EvalVal::Null) {
                    continue;
                }
                best = Some(match best {
                    None => v,
                    Some(cur) => {
                        let cmp = v.cmp_sql(&cur);
                        if (name == "MIN" && cmp == Ordering::Less)
                            || (name == "MAX" && cmp == Ordering::Greater)
                        {
                            v
                        } else {
                            cur
                        }
                    }
                });
            }
            Ok(best.unwrap_or(EvalVal::Null))
        }
        _ => Err(JsError::new(format!("unsupported aggregate `{name}`"))),
    }
}

fn extract_single_arg_expr<'a>(name: &str, args: &'a [FunctionArg]) -> Result<&'a Expr, JsError> {
    if args.len() != 1 {
        return Err(JsError::new(format!(
            "`{name}` expects 1 argument, got {}",
            args.len()
        )));
    }
    match &args[0] {
        FunctionArg::Unnamed(FunctionArgExpr::Expr(e))
        | FunctionArg::Named {
            arg: FunctionArgExpr::Expr(e),
            ..
        } => Ok(e),
        _ => Err(JsError::new(format!(
            "`{name}` argument must be an expression"
        ))),
    }
}

fn extract_func_args(func: &Function) -> Result<Vec<&Expr>, JsError> {
    match &func.args {
        FunctionArguments::List(list) => {
            let mut out = Vec::with_capacity(list.args.len());
            for arg in &list.args {
                match arg {
                    FunctionArg::Unnamed(FunctionArgExpr::Expr(e))
                    | FunctionArg::Named {
                        arg: FunctionArgExpr::Expr(e),
                        ..
                    } => out.push(e),
                    _ => return Err(JsError::new("unsupported wildcard in scalar function")),
                }
            }
            Ok(out)
        }
        FunctionArguments::None => Ok(Vec::new()),
        FunctionArguments::Subquery(_) => {
            Err(JsError::new("subquery function argument not supported"))
        }
    }
}

fn eval_row_expr(expr: &Expr, row: &LedgerRow) -> Result<EvalVal, JsError> {
    match expr {
        Expr::Identifier(ident) => eval_column(&ident.value, row),
        Expr::CompoundIdentifier(parts) => {
            let col = parts
                .last()
                .ok_or_else(|| JsError::new("empty compound identifier"))?;
            eval_column(&col.value, row)
        }
        Expr::Value(val) => eval_literal(&val.value),
        Expr::Nested(inner) => eval_row_expr(inner, row),
        Expr::UnaryOp { op, expr } => {
            let v = eval_row_expr(expr, row)?;
            apply_unary_op(op, &v)
        }
        Expr::BinaryOp { left, op, right } => {
            // Short-circuit boolean operators for SQL semantics.
            if matches!(op, BinaryOperator::And) {
                let lv = eval_row_expr(left, row)?;
                if !lv.to_bool() {
                    return Ok(EvalVal::Bool(false));
                }
                let rv = eval_row_expr(right, row)?;
                return Ok(EvalVal::Bool(rv.to_bool()));
            }
            if matches!(op, BinaryOperator::Or) {
                let lv = eval_row_expr(left, row)?;
                if lv.to_bool() {
                    return Ok(EvalVal::Bool(true));
                }
                let rv = eval_row_expr(right, row)?;
                return Ok(EvalVal::Bool(rv.to_bool()));
            }
            let lv = eval_row_expr(left, row)?;
            let rv = eval_row_expr(right, row)?;
            apply_binary_op(&lv, op, &rv)
        }
        Expr::Between {
            expr,
            negated,
            low,
            high,
        } => {
            let v = eval_row_expr(expr, row)?;
            let lo = eval_row_expr(low, row)?;
            let hi = eval_row_expr(high, row)?;
            let inside = v.cmp_sql(&lo) != Ordering::Less && v.cmp_sql(&hi) != Ordering::Greater;
            Ok(EvalVal::Bool(if *negated { !inside } else { inside }))
        }
        Expr::In {
            expr,
            target: InTarget::List(list),
            negated,
            ..
        } => {
            let target = eval_row_expr(expr, row)?;
            let mut matched = false;
            for item in list {
                let candidate = eval_row_expr(item, row)?;
                if target.cmp_sql(&candidate) == Ordering::Equal {
                    matched = true;
                    break;
                }
            }
            Ok(EvalVal::Bool(if *negated { !matched } else { matched }))
        }
        Expr::Like {
            negated,
            expr,
            pattern,
            ..
        } => {
            let text = eval_row_expr(expr, row)?.canonical_text();
            let pat = eval_row_expr(pattern, row)?.canonical_text();
            let m = sql_like_match(&text, &pat);
            Ok(EvalVal::Bool(if *negated { !m } else { m }))
        }
        Expr::IsNull(inner) => Ok(EvalVal::Bool(matches!(
            eval_row_expr(inner, row)?,
            EvalVal::Null
        ))),
        Expr::IsNotNull(inner) => Ok(EvalVal::Bool(!matches!(
            eval_row_expr(inner, row)?,
            EvalVal::Null
        ))),
        Expr::Function(func) => {
            let args = extract_func_args(func)?;
            let mut vals = Vec::with_capacity(args.len());
            for a in args {
                vals.push(eval_row_expr(a, row)?);
            }
            apply_scalar_func(&func.name.to_string(), &vals)
        }
        other => Err(JsError::new(format!("unsupported SQL expression: {other}"))),
    }
}

fn eval_column(name: &str, row: &LedgerRow) -> Result<EvalVal, JsError> {
    match name.to_ascii_lowercase().as_str() {
        "id" => Ok(EvalVal::Int(row.id)),
        "account" => Ok(EvalVal::Text(row.account.clone())),
        "region" => Ok(EvalVal::Text(row.region.clone())),
        "tier" => Ok(EvalVal::Text(row.tier.clone())),
        "amount" => Ok(EvalVal::Dec(row.amount)),
        "tax_rate" => Ok(EvalVal::Dec(row.tax_rate)),
        "discount" => Ok(EvalVal::Dec(row.discount)),
        "quantity" => Ok(EvalVal::Int(row.quantity)),
        "created_at" => Ok(EvalVal::Timestamp(row.created_at)),
        "refunded" => Ok(EvalVal::Bool(row.refunded)),
        other => Err(JsError::new(format!("unknown column `{other}`"))),
    }
}

fn eval_literal(val: &Value) -> Result<EvalVal, JsError> {
    match val {
        Value::Number(s, _) => {
            if let Ok(i) = s.parse::<i64>() {
                Ok(EvalVal::Int(i))
            } else {
                let d = Decimal::from_str(s)
                    .map_err(|e| JsError::new(format!("invalid numeric literal `{s}`: {e}")))?;
                Ok(EvalVal::Dec(d))
            }
        }
        Value::SingleQuotedString(s) | Value::DoubleQuotedString(s) => Ok(EvalVal::Text(s.clone())),
        Value::Boolean(b) => Ok(EvalVal::Bool(*b)),
        Value::Null => Ok(EvalVal::Null),
        other => Err(JsError::new(format!("unsupported SQL literal: {other}"))),
    }
}

fn apply_unary_op(op: &UnaryOperator, v: &EvalVal) -> Result<EvalVal, JsError> {
    match op {
        UnaryOperator::Not => Ok(EvalVal::Bool(!v.to_bool())),
        UnaryOperator::Minus => match v {
            EvalVal::Int(i) => Ok(EvalVal::Int(-i)),
            EvalVal::Dec(d) => Ok(EvalVal::Dec(-*d)),
            _ => Err(JsError::new("unary minus requires numeric operand")),
        },
        UnaryOperator::Plus => Ok(v.clone()),
        other => Err(JsError::new(format!("unsupported unary operator: {other}"))),
    }
}

fn apply_binary_op(lv: &EvalVal, op: &BinaryOperator, rv: &EvalVal) -> Result<EvalVal, JsError> {
    match op {
        BinaryOperator::Eq => Ok(EvalVal::Bool(lv.cmp_sql(rv) == Ordering::Equal)),
        BinaryOperator::NotEq => Ok(EvalVal::Bool(lv.cmp_sql(rv) != Ordering::Equal)),
        BinaryOperator::Lt => Ok(EvalVal::Bool(lv.cmp_sql(rv) == Ordering::Less)),
        BinaryOperator::LtEq => Ok(EvalVal::Bool(lv.cmp_sql(rv) != Ordering::Greater)),
        BinaryOperator::Gt => Ok(EvalVal::Bool(lv.cmp_sql(rv) == Ordering::Greater)),
        BinaryOperator::GtEq => Ok(EvalVal::Bool(lv.cmp_sql(rv) != Ordering::Less)),
        BinaryOperator::And => Ok(EvalVal::Bool(lv.to_bool() && rv.to_bool())),
        BinaryOperator::Or => Ok(EvalVal::Bool(lv.to_bool() || rv.to_bool())),
        BinaryOperator::Plus
        | BinaryOperator::Minus
        | BinaryOperator::Multiply
        | BinaryOperator::Divide => {
            let a = lv
                .to_decimal()
                .ok_or_else(|| JsError::new("arithmetic left operand must be numeric"))?;
            let b = rv
                .to_decimal()
                .ok_or_else(|| JsError::new("arithmetic right operand must be numeric"))?;
            let res = match op {
                BinaryOperator::Plus => a + b,
                BinaryOperator::Minus => a - b,
                BinaryOperator::Multiply => a * b,
                BinaryOperator::Divide => {
                    if b.is_zero() {
                        return Ok(EvalVal::Null);
                    }
                    (a / b).round_dp(6)
                }
                _ => unreachable!(),
            };
            Ok(EvalVal::Dec(res))
        }
        other => Err(JsError::new(format!(
            "unsupported binary operator: {other}"
        ))),
    }
}

fn apply_scalar_func(raw_name: &str, args: &[EvalVal]) -> Result<EvalVal, JsError> {
    let name = raw_name.to_ascii_uppercase();
    match name.as_str() {
        "UPPER" => {
            let first = args
                .first()
                .ok_or_else(|| JsError::new("UPPER expects 1 argument"))?;
            Ok(EvalVal::Text(first.canonical_text().to_uppercase()))
        }
        "LOWER" => {
            let first = args
                .first()
                .ok_or_else(|| JsError::new("LOWER expects 1 argument"))?;
            Ok(EvalVal::Text(first.canonical_text().to_lowercase()))
        }
        "ROUND" => {
            let val = args
                .first()
                .and_then(EvalVal::to_decimal)
                .ok_or_else(|| JsError::new("ROUND expects numeric first argument"))?;
            let dp = match args.get(1) {
                Some(EvalVal::Int(n)) if *n >= 0 => *n as u32,
                _ => 2,
            };
            Ok(EvalVal::Dec(val.round_dp(dp)))
        }
        "YEAR" => {
            let dt = args
                .first()
                .and_then(EvalVal::to_timestamp)
                .ok_or_else(|| JsError::new("YEAR expects timestamp argument"))?;
            Ok(EvalVal::Int(i64::from(dt.year())))
        }
        "MONTH" => {
            let dt = args
                .first()
                .and_then(EvalVal::to_timestamp)
                .ok_or_else(|| JsError::new("MONTH expects timestamp argument"))?;
            Ok(EvalVal::Int(i64::from(dt.month())))
        }
        "HOUR" => {
            let dt = args
                .first()
                .and_then(EvalVal::to_timestamp)
                .ok_or_else(|| JsError::new("HOUR expects timestamp argument"))?;
            Ok(EvalVal::Int(i64::from(dt.hour())))
        }
        other => Err(JsError::new(format!(
            "unsupported scalar function `{other}`"
        ))),
    }
}

fn sql_like_match(text: &str, pattern: &str) -> bool {
    let t: Vec<char> = text.chars().collect();
    let p: Vec<char> = pattern.chars().collect();
    let (mut ti, mut pi) = (0usize, 0usize);
    let (mut star_pi, mut star_ti) = (None, 0usize);
    while ti < t.len() {
        if pi < p.len() && (p[pi] == '_' || p[pi] == t[ti]) {
            ti += 1;
            pi += 1;
        } else if pi < p.len() && p[pi] == '%' {
            star_pi = Some(pi);
            pi += 1;
            star_ti = ti;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '%' {
        pi += 1;
    }
    pi == p.len()
}

pub fn fnv1a_64_hex(bytes: &[u8]) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}
