//! Handlers for the two kinds of sequences that carry a string: OSC and DCS.

use std::collections::HashMap;

use super::escape::{DcsHandler, OscHandler};
use super::params::Params;
use crate::buffer::attributes::to_char;
use crate::input::handler::InputHandler;

/// Longer payloads are dropped.
const PAYLOAD_LIMIT: usize = 10_000_000;

/// Collects the payload for one handler.
struct Payload<F> {
    data: String,
    hit_limit: bool,
    handler: F,
}

impl<F: Copy> Payload<F> {
    fn new(handler: F) -> Self {
        Self {
            data: String::new(),
            hit_limit: false,
            handler,
        }
    }

    fn start(&mut self) {
        self.data.clear();
        self.hit_limit = false;
    }

    fn put(&mut self, codepoints: &[u32]) {
        if self.hit_limit {
            return;
        }
        self.data
            .extend(codepoints.iter().map(|&codepoint| to_char(codepoint)));
        if self.data.len() > PAYLOAD_LIMIT {
            self.data.clear();
            self.hit_limit = true;
        }
    }

    /// Runs the handler if the string ended well. Returns whether it handled the sequence.
    fn end(&mut self, success: bool, run: impl FnOnce(F, &str) -> bool) -> bool {
        let handled = !self.hit_limit && success && run(self.handler, &self.data);
        self.start();
        handled
    }
}

/// Newest handler first; the ones after the first that handles the sequence are told it failed.
fn end_all<F: Copy>(
    active: &mut [Payload<F>],
    success: bool,
    mut run: impl FnMut(F, &str) -> bool,
) {
    let mut open = true;
    for payload in active.iter_mut().rev() {
        if payload.end(success && open, &mut run) {
            open = false;
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum OscState {
    Start,
    Id,
    Payload,
    Abort,
}

/// `OSC id ; payload ST`.
pub struct OscParser {
    state: OscState,
    id: Option<u32>,
    handlers: HashMap<u32, Vec<Payload<OscHandler>>>,
}

impl OscParser {
    pub fn new() -> Self {
        Self {
            state: OscState::Start,
            id: None,
            handlers: HashMap::new(),
        }
    }

    pub fn register(&mut self, id: u32, handler: OscHandler) {
        self.handlers
            .entry(id)
            .or_default()
            .push(Payload::new(handler));
    }

    fn active(&mut self) -> &mut [Payload<OscHandler>] {
        self.id
            .and_then(|id| self.handlers.get_mut(&id))
            .map_or(&mut [], Vec::as_mut_slice)
    }

    pub fn reset(&mut self) {
        if self.state == OscState::Payload {
            end_all(self.active(), false, |_, _| false);
        }
        self.id = None;
        self.state = OscState::Start;
    }

    pub fn start(&mut self) {
        self.reset();
        self.state = OscState::Id;
    }

    pub fn put(&mut self, mut codepoints: &[u32]) {
        if self.state == OscState::Abort {
            return;
        }
        if self.state == OscState::Id {
            while let Some((&code, rest)) = codepoints.split_first() {
                codepoints = rest;
                match code {
                    0x3b => {
                        self.state = OscState::Payload;
                        self.active().iter_mut().for_each(Payload::start);
                        break;
                    }
                    0x30..=0x39 => {
                        let id = self.id.unwrap_or(0);
                        self.id = Some(id.saturating_mul(10).saturating_add(code - 0x30));
                    }
                    _ => {
                        self.state = OscState::Abort;
                        return;
                    }
                }
            }
        }
        if self.state == OscState::Payload && !codepoints.is_empty() {
            self.active()
                .iter_mut()
                .for_each(|payload| payload.put(codepoints));
        }
    }

    pub fn end(&mut self, success: bool, terminal: &mut InputHandler) {
        if self.state == OscState::Start {
            return;
        }
        if self.state != OscState::Abort {
            if self.state == OscState::Id {
                self.active().iter_mut().for_each(Payload::start);
            }
            end_all(self.active(), success, |handler, data| {
                handler(terminal, data)
            });
        }
        self.id = None;
        self.state = OscState::Start;
    }
}

/// `DCS params intermediates final payload ST`.
pub struct DcsParser {
    ident: Option<u32>,
    params: Params,
    handlers: HashMap<u32, Vec<Payload<DcsHandler>>>,
}

impl DcsParser {
    pub fn new() -> Self {
        Self {
            ident: None,
            params: Params::default(),
            handlers: HashMap::new(),
        }
    }

    pub fn register(&mut self, ident: u32, handler: DcsHandler) {
        self.handlers
            .entry(ident)
            .or_default()
            .push(Payload::new(handler));
    }

    fn active(&mut self) -> &mut [Payload<DcsHandler>] {
        self.ident
            .and_then(|ident| self.handlers.get_mut(&ident))
            .map_or(&mut [], Vec::as_mut_slice)
    }

    pub fn reset(&mut self) {
        end_all(self.active(), false, |_, _| false);
        self.ident = None;
    }

    pub fn hook(&mut self, ident: u32, params: &Params) {
        self.reset();
        self.ident = Some(ident);
        if !self.active().is_empty() {
            self.params = params.clone();
            self.active().iter_mut().for_each(Payload::start);
        }
    }

    pub fn put(&mut self, codepoints: &[u32]) {
        self.active()
            .iter_mut()
            .for_each(|payload| payload.put(codepoints));
    }

    pub fn unhook(&mut self, success: bool, terminal: &mut InputHandler) {
        let params = std::mem::take(&mut self.params);
        end_all(self.active(), success, |handler, data| {
            handler(terminal, data, &params)
        });
        self.ident = None;
    }
}
