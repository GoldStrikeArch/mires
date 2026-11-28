use nom::bytes::complete::{tag, take_while1};
use nom::character::complete::{char, digit1, multispace0};
use nom::combinator::map_res;
use nom::multi::separated_list0;
use nom::sequence::{delimited, separated_pair};
use nom::IResult;

fn parse_kv(input: &str) -> IResult<&str, (&str, i32)> {
    separated_pair(
        take_while1(|c: char| c.is_ascii_alphanumeric() || c == '_'),
        delimited(multispace0, char('='), multispace0),
        map_res(digit1, str::parse::<i32>),
    )
    .parse(input)
}

use nom::Parser;

#[test]
fn parse_structured_kv_list() {
    let (rest, header) = tag::<_, _, nom::error::Error<&str>>("cfg:").parse("cfg:a=1, b = 22, foo_bar=333!").unwrap();
    assert_eq!(header, "cfg:");
    let (rem, items) = separated_list0(delimited(multispace0, char(','), multispace0), parse_kv)
        .parse(rest)
        .unwrap();
    assert_eq!(rem, "!");
    assert_eq!(items, vec![("a", 1), ("b", 22), ("foo_bar", 333)]);
}
