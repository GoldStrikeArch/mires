//! fractional-indexing 3.2: strings that sort between two others. A key is an integer part, whose
//! first character gives its length, and a fraction.

const DIGITS: &[u8; 62] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
const SMALLEST_INTEGER: &str = "A00000000000000000000000000";

#[derive(Debug)]
#[expect(
    dead_code,
    reason = "for Debug; the caller only needs to know that there is no key"
)]
pub struct InvalidKey(String);

type Result<T> = std::result::Result<T, InvalidKey>;

fn invalid<T>(message: String) -> Result<T> {
    Err(InvalidKey(message))
}

fn digit_of(text: &str) -> Result<usize> {
    let digit = text.bytes().next();
    match DIGITS.iter().position(|&other| Some(other) == digit) {
        Some(value) => Ok(value),
        None => invalid(format!("invalid digit in {text}")),
    }
}

fn digit(value: usize) -> char {
    char::from(DIGITS[value])
}

/// A fraction between two fractions; without `b`, between `a` and 1.
fn midpoint(a: &str, b: Option<&str>) -> Result<String> {
    if let Some(b) = b {
        if a >= b {
            return invalid(format!("{a} >= {b}"));
        }
        if b.ends_with('0') {
            return invalid("trailing zero".to_owned());
        }
    }
    if a.ends_with('0') {
        return invalid("trailing zero".to_owned());
    }
    if let Some(b) = b {
        // `a` counts as followed by zeros.
        let padded = a.bytes().chain(std::iter::repeat(b'0'));
        let common = b.bytes().zip(padded).take_while(|(x, y)| x == y).count();
        if common > 0 {
            let rest = midpoint(a.get(common..).unwrap_or(""), Some(&b[common..]))?;
            return Ok(format!("{}{rest}", &b[..common]));
        }
    }
    let digit_a = if a.is_empty() { 0 } else { digit_of(a)? };
    let digit_b = b.map_or(Ok(DIGITS.len()), digit_of)?;
    if digit_b - digit_a > 1 {
        // Half is rounded up.
        return Ok(digit((digit_a + digit_b + 1) / 2).to_string());
    }
    match b {
        Some(b) if b.len() > 1 => Ok(b[..1].to_owned()),
        _ => {
            let rest = midpoint(a.get(1..).unwrap_or(""), None)?;
            Ok(format!("{}{rest}", digit(digit_a)))
        }
    }
}

fn integer_length(key: &str) -> Result<usize> {
    match key.bytes().next() {
        Some(head @ b'a'..=b'z') => Ok(usize::from(head - b'a') + 2),
        Some(head @ b'A'..=b'Z') => Ok(usize::from(b'Z' - head) + 2),
        _ => invalid(format!("invalid order key head: {key}")),
    }
}

/// The integer part and the fraction.
fn split(key: &str) -> Result<(&str, &str)> {
    match key.split_at_checked(integer_length(key)?) {
        Some(parts) => Ok(parts),
        None => invalid(format!("invalid order key: {key}")),
    }
}

fn validate(key: &str) -> Result<()> {
    let (_, fraction) = split(key)?;
    if key == SMALLEST_INTEGER || fraction.ends_with('0') {
        return invalid(format!("invalid order key: {key}"));
    }
    Ok(())
}

/// The next integer, or `None` after the largest one.
fn increment(integer: &str) -> Result<Option<String>> {
    let (head, rest) = integer.split_at(1);
    let mut digits: Vec<char> = rest.chars().collect();
    for i in (0..digits.len()).rev() {
        let value = digit_of(&rest[i..])? + 1;
        if value < DIGITS.len() {
            digits[i] = digit(value);
            return Ok(Some(head.chars().chain(digits).collect()));
        }
        digits[i] = '0';
    }
    let head = integer.as_bytes()[0];
    match head {
        b'Z' => return Ok(Some("a0".to_owned())),
        b'z' => return Ok(None),
        b'a'..=b'y' => digits.push('0'),
        _ => {
            digits.pop();
        }
    }
    Ok(Some(
        std::iter::once(char::from(head + 1))
            .chain(digits)
            .collect(),
    ))
}

/// The integer before, or `None` before the smallest one.
fn decrement(integer: &str) -> Result<Option<String>> {
    let (head, rest) = integer.split_at(1);
    let mut digits: Vec<char> = rest.chars().collect();
    for i in (0..digits.len()).rev() {
        match digit_of(&rest[i..])? {
            0 => digits[i] = digit(DIGITS.len() - 1),
            value => {
                digits[i] = digit(value - 1);
                return Ok(Some(head.chars().chain(digits).collect()));
            }
        }
    }
    let largest = digit(DIGITS.len() - 1);
    let head = integer.as_bytes()[0];
    match head {
        b'a' => return Ok(Some(format!("Z{largest}"))),
        b'A' => return Ok(None),
        b'B'..=b'Z' => digits.push(largest),
        _ => {
            digits.pop();
        }
    }
    Ok(Some(
        std::iter::once(char::from(head - 1))
            .chain(digits)
            .collect(),
    ))
}

/// `generateKeyBetween`: without a bound, the key is open on that side.
fn between(a: Option<&str>, b: Option<&str>) -> Result<String> {
    a.map_or(Ok(()), validate)?;
    b.map_or(Ok(()), validate)?;
    match (a, b) {
        (None, None) => Ok("a0".to_owned()),
        (None, Some(b)) => {
            let (integer, fraction) = split(b)?;
            if integer == SMALLEST_INTEGER {
                Ok(integer.to_owned() + &midpoint("", Some(fraction))?)
            } else if integer < b {
                Ok(integer.to_owned())
            } else {
                decrement(integer)?.map_or_else(|| invalid("cannot decrement any more".into()), Ok)
            }
        }
        (Some(a), None) => {
            let (integer, fraction) = split(a)?;
            match increment(integer)? {
                Some(key) => Ok(key),
                None => Ok(integer.to_owned() + &midpoint(fraction, None)?),
            }
        }
        (Some(a), Some(b)) => {
            if a >= b {
                return invalid(format!("{a} >= {b}"));
            }
            let (integer_a, fraction_a) = split(a)?;
            let (integer_b, fraction_b) = split(b)?;
            if integer_a == integer_b {
                return Ok(integer_a.to_owned() + &midpoint(fraction_a, Some(fraction_b))?);
            }
            match increment(integer_a)? {
                Some(key) if *key < *b => Ok(key),
                Some(_) => Ok(integer_a.to_owned() + &midpoint(fraction_a, None)?),
                None => invalid("cannot increment any more".to_owned()),
            }
        }
    }
}

/// `generateNKeysBetween`: `count` keys in order.
pub fn many_between(a: Option<&str>, b: Option<&str>, count: usize) -> Result<Vec<String>> {
    if count == 0 {
        return Ok(Vec::new());
    }
    let key = between(a, b)?;
    if count == 1 {
        return Ok(vec![key]);
    }
    match (a, b) {
        (_, None) => {
            let mut keys = vec![key];
            for i in 0..count - 1 {
                keys.push(between(Some(&keys[i]), None)?);
            }
            Ok(keys)
        }
        (None, Some(_)) => {
            let mut keys = vec![key];
            for i in 0..count - 1 {
                keys.push(between(None, Some(&keys[i]))?);
            }
            keys.reverse();
            Ok(keys)
        }
        (Some(_), Some(_)) => {
            let middle = count / 2;
            let mut keys = many_between(a, Some(&key), middle)?;
            let after = many_between(Some(&key), b, count - middle - 1)?;
            keys.push(key);
            keys.extend(after);
            Ok(keys)
        }
    }
}
