use winnow::ascii::{dec_int, multispace0, multispace1};
use winnow::combinator::{alt, delimited, separated};
use winnow::prelude::*;
use winnow::token::take_while;

#[derive(Debug, PartialEq)]
enum SExpr {
    Int(i64),
    Sym(String),
    List(Vec<SExpr>),
}

fn parse_sym(input: &mut &str) -> winnow::Result<SExpr> {
    let s = take_while(1.., |c: char| {
        c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '*' | '/' | '_' | '?')
    })
    .parse_next(input)?;
    Ok(SExpr::Sym(s.to_owned()))
}

fn parse_int(input: &mut &str) -> winnow::Result<SExpr> {
    let n: i64 = dec_int.parse_next(input)?;
    Ok(SExpr::Int(n))
}

fn parse_list(input: &mut &str) -> winnow::Result<SExpr> {
    let elems: Vec<SExpr> = delimited(
        ('(', multispace0),
        separated(0.., parse_atom_or_list, multispace1),
        (multispace0, ')'),
    )
    .parse_next(input)?;
    Ok(SExpr::List(elems))
}

fn parse_atom_or_list(input: &mut &str) -> winnow::Result<SExpr> {
    alt((parse_list, parse_int, parse_sym)).parse_next(input)
}

fn parse_sexpr(input: &mut &str) -> winnow::Result<SExpr> {
    delimited(multispace0, parse_atom_or_list, multispace0).parse_next(input)
}

fn eval(expr: &SExpr) -> i64 {
    match expr {
        SExpr::Int(n) => *n,
        SExpr::List(items) => match &items[0] {
            SExpr::Sym(op) if op == "+" => items[1..].iter().map(eval).sum(),
            SExpr::Sym(op) if op == "*" => items[1..].iter().map(eval).product(),
            SExpr::Sym(op) if op == "-" => eval(&items[1]) - eval(&items[2]),
            other => panic!("unexpected op {other:?}"),
        },
        other => panic!("unexpected expr {other:?}"),
    }
}

#[test]
fn winnow_sexpr_parser_and_evaluator() {
    let parsed = parse_sexpr.parse("(+ (* 3 4) (- 20 5) -2)").unwrap();
    assert_eq!(eval(&parsed), 25);

    let nested = parse_sexpr.parse("(define (square x) (* x x))").unwrap();
    assert_eq!(
        nested,
        SExpr::List(vec![
            SExpr::Sym("define".into()),
            SExpr::List(vec![SExpr::Sym("square".into()), SExpr::Sym("x".into())]),
            SExpr::List(vec![
                SExpr::Sym("*".into()),
                SExpr::Sym("x".into()),
                SExpr::Sym("x".into())
            ]),
        ])
    );

    assert!(parse_sexpr.parse("(+ 1 2").is_err());
}
