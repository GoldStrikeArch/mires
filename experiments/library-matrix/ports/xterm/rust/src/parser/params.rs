/// Parameters and sub-parameters kept per sequence; more are ignored.
const MAX_LENGTH: usize = 32;

/// The numeric parameters of a sequence. Values are clamped to the range of `i32`; -1 stands for
/// an empty sub-parameter.
#[derive(Clone, Default)]
pub struct Params {
    params: [i32; MAX_LENGTH],
    length: usize,
    sub_params: [i32; MAX_LENGTH],
    sub_params_length: usize,
    /// Start and end of the sub-parameters of each parameter.
    sub_params_range: [(u8, u8); MAX_LENGTH],
    reject_digits: bool,
    reject_sub_digits: bool,
    digit_is_sub: bool,
}

impl Params {
    /// Zero default mode: the first parameter is 0 until digits arrive.
    pub fn reset(&mut self) {
        self.length = 0;
        self.sub_params_length = 0;
        self.reject_digits = false;
        self.reject_sub_digits = false;
        self.digit_is_sub = false;
        self.add_param(0);
    }

    pub fn len(&self) -> usize {
        self.length
    }

    pub fn get(&self, index: usize) -> i32 {
        self.params[index]
    }

    /// The first parameter, with 0 read as 1.
    pub fn count(&self) -> i32 {
        self.params[0].max(1)
    }

    pub fn sub_params(&self, index: usize) -> &[i32] {
        let (start, end) = self.sub_params_range[index];
        &self.sub_params[usize::from(start)..usize::from(end)]
    }

    pub fn add_param(&mut self, value: i32) {
        self.digit_is_sub = false;
        if self.length >= MAX_LENGTH {
            self.reject_digits = true;
            return;
        }
        let start = self.sub_params_length as u8;
        self.sub_params_range[self.length] = (start, start);
        self.params[self.length] = value;
        self.length += 1;
    }

    pub fn add_sub_param(&mut self, value: i32) {
        self.digit_is_sub = true;
        if self.length == 0 {
            return;
        }
        if self.reject_digits || self.sub_params_length >= MAX_LENGTH {
            self.reject_sub_digits = true;
            return;
        }
        self.sub_params[self.sub_params_length] = value;
        self.sub_params_length += 1;
        self.sub_params_range[self.length - 1].1 += 1;
    }

    pub fn add_digit(&mut self, digit: i32) {
        if self.reject_digits || (self.digit_is_sub && self.reject_sub_digits) {
            return;
        }
        let last = if self.digit_is_sub {
            self.sub_params[..self.sub_params_length].last_mut()
        } else {
            self.params[..self.length].last_mut()
        };
        if let Some(last) = last {
            *last = match *last {
                -1 => digit,
                value => value.saturating_mul(10).saturating_add(digit),
            };
        }
    }
}
