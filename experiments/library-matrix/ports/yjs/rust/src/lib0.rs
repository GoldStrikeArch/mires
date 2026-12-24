//! The parts of lib0/encoding and lib0/decoding that update format V1 uses, and the format's own
//! fields (UpdateEncoderV1, UpdateDecoderV1) on the same objects.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::structs::Id;
use crate::value::Value;

pub struct Encoder {
    cpos: usize,
    cbuf: Vec<u8>,
    bufs: Vec<Vec<u8>>,
}

impl Encoder {
    pub fn new() -> Self {
        Self {
            cpos: 0,
            cbuf: vec![0; 100],
            bufs: Vec::new(),
        }
    }

    pub fn into_bytes(self) -> Vec<u8> {
        let length = self.bufs.iter().map(Vec::len).sum::<usize>() + self.cpos;
        let mut bytes = Vec::with_capacity(length);
        for buf in &self.bufs {
            bytes.extend_from_slice(buf);
        }
        bytes.extend_from_slice(&self.cbuf[..self.cpos]);
        bytes
    }

    fn next_buffer(&mut self, length: usize) {
        let full = core::mem::replace(&mut self.cbuf, vec![0; length]);
        self.bufs.push(full);
        self.cpos = 0;
    }

    pub fn write(&mut self, byte: u8) {
        if self.cpos == self.cbuf.len() {
            self.next_buffer(self.cbuf.len() * 2);
        }
        self.cbuf[self.cpos] = byte;
        self.cpos += 1;
    }

    /// verifyLen and writeOnDataView: the bytes stay together in one buffer.
    fn write_together(&mut self, bytes: &[u8]) {
        let buffer_length = self.cbuf.len();
        if buffer_length - self.cpos < bytes.len() {
            self.cbuf.truncate(self.cpos);
            self.next_buffer(buffer_length.max(bytes.len()) * 2);
        }
        let end = self.cpos + bytes.len();
        self.cbuf[self.cpos..end].copy_from_slice(bytes);
        self.cpos = end;
    }

    pub fn write_var_uint(&mut self, mut number: u32) {
        while number > 0x7f {
            self.write(0x80 | (0x7f & number) as u8);
            number >>= 7;
        }
        self.write((0x7f & number) as u8);
    }

    /// `value` is an integer of at most 31 bits, or negative zero, whose sign is kept.
    fn write_var_int(&mut self, value: f64) {
        let mut number = value.abs() as u32;
        let more = if number > 0x3f { 0x80 } else { 0 };
        let sign = if value.is_sign_negative() { 0x40 } else { 0 };
        self.write(more | sign | (0x3f & number) as u8);
        number >>= 6;
        while number > 0 {
            let more = if number > 0x7f { 0x80 } else { 0 };
            self.write(more | (0x7f & number) as u8);
            number >>= 7;
        }
    }

    /// Copies the bytes of a Rust string, which is UTF-8 already.
    pub fn write_var_string(&mut self, string: &str) {
        let bytes = string.as_bytes();
        self.write_var_uint(bytes.len() as u32);
        if bytes.len() < 10_000 {
            for &byte in bytes {
                self.write(byte);
            }
            return;
        }
        let (left, right) = bytes.split_at(bytes.len().min(self.cbuf.len() - self.cpos));
        self.cbuf[self.cpos..self.cpos + left.len()].copy_from_slice(left);
        self.cpos += left.len();
        if !right.is_empty() {
            self.next_buffer((self.cbuf.len() * 2).max(right.len()));
            self.cbuf[..right.len()].copy_from_slice(right);
            self.cpos = right.len();
        }
    }

    pub fn write_any(&mut self, data: &Value) {
        match data {
            Value::String(string) => {
                self.write(119);
                self.write_var_string(string);
            }
            Value::Number(number) => {
                let number = *number;
                if number.abs() <= f64::from(i32::MAX) && number.floor() == number {
                    self.write(125);
                    self.write_var_int(number);
                } else if f64::from(number as f32) == number {
                    self.write(124);
                    self.write_together(&(number as f32).to_be_bytes());
                } else {
                    self.write(123);
                    self.write_together(&number.to_be_bytes());
                }
            }
            Value::Null => self.write(126),
            Value::Array(items) => {
                self.write(117);
                self.write_var_uint(items.len() as u32);
                for item in items {
                    self.write_any(item);
                }
            }
            Value::Object(entries) => {
                self.write(118);
                self.write_var_uint(entries.len() as u32);
                for (key, value) in entries {
                    self.write_var_string(key);
                    self.write_any(value);
                }
            }
            Value::Bool(true) => self.write(120),
            Value::Bool(false) => self.write(121),
            Value::Undefined => self.write(127),
        }
    }

    pub fn write_id(&mut self, id: Id) {
        self.write_var_uint(id.client);
        self.write_var_uint(id.clock);
    }

    pub fn write_parent_info(&mut self, is_root_key: bool) {
        self.write_var_uint(u32::from(is_root_key));
    }
}

/// Reading past the end of the bytes panics.
pub struct Decoder<'a> {
    bytes: &'a [u8],
    position: usize,
}

impl<'a> Decoder<'a> {
    pub fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, position: 0 }
    }

    pub fn read_uint8(&mut self) -> u8 {
        let byte = self.bytes[self.position];
        self.position += 1;
        byte
    }

    /// Every number of the format is below 2^31 here.
    pub fn read_var_uint(&mut self) -> u32 {
        let mut r = self.read_uint8();
        let mut number = u32::from(r & 0x7f);
        let mut shift = 7;
        while r >= 0x80 {
            r = self.read_uint8();
            number |= u32::from(r & 0x7f) << shift;
            shift += 7;
        }
        number
    }

    fn read_var_int(&mut self) -> f64 {
        let mut r = self.read_uint8();
        let mut number = u32::from(r & 0x3f);
        let mut shift = 6;
        let sign = if r & 0x40 > 0 { -1.0 } else { 1.0 };
        while r >= 0x80 {
            r = self.read_uint8();
            number |= u32::from(r & 0x7f) << shift;
            shift += 7;
        }
        sign * f64::from(number)
    }

    fn read(&mut self, length: usize) -> &'a [u8] {
        let start = self.position;
        self.position += length;
        &self.bytes[start..self.position]
    }

    fn read_array<const N: usize>(&mut self) -> [u8; N] {
        self.read(N)
            .try_into()
            .expect("read returns the length it is asked for")
    }

    pub fn read_var_string(&mut self) -> String {
        let length = self.read_var_uint() as usize;
        String::from(core::str::from_utf8(self.read(length)).expect("strings are UTF-8"))
    }

    pub fn read_any(&mut self) -> Value {
        match self.read_uint8() {
            127 => Value::Undefined,
            126 => Value::Null,
            125 => Value::Number(self.read_var_int()),
            124 => Value::Number(f64::from(f32::from_be_bytes(self.read_array()))),
            123 => Value::Number(f64::from_be_bytes(self.read_array())),
            121 => Value::Bool(false),
            120 => Value::Bool(true),
            119 => Value::String(self.read_var_string()),
            118 => {
                let length = self.read_var_uint();
                let mut entries = Vec::new();
                for _ in 0..length {
                    let key = self.read_var_string();
                    entries.push((key, self.read_any()));
                }
                Value::Object(entries)
            }
            117 => {
                let length = self.read_var_uint();
                let mut items = Vec::new();
                for _ in 0..length {
                    items.push(self.read_any());
                }
                Value::Array(items)
            }
            _ => panic!("unexpected type of value"),
        }
    }

    pub fn read_id(&mut self) -> Id {
        let client = self.read_var_uint();
        Id {
            client,
            clock: self.read_var_uint(),
        }
    }

    pub fn read_parent_info(&mut self) -> bool {
        self.read_var_uint() == 1
    }
}
