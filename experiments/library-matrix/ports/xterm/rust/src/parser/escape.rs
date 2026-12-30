use std::collections::HashMap;

use super::params::Params;
use super::strings::{DcsParser, OscParser};
use super::table::{Action, State, NON_ASCII_PRINTABLE, VT500_TRANSITION_TABLE};
use crate::input::handler::InputHandler;
use crate::input::unicode::CharProperties;

/// Handlers return whether they handled the sequence; if not, the one registered before is asked.
pub type CsiHandler = fn(&mut InputHandler, &Params) -> bool;
pub type OscHandler = fn(&mut InputHandler, &str) -> bool;
pub type DcsHandler = fn(&mut InputHandler, &str, &Params) -> bool;
pub type ExecuteHandler = fn(&mut InputHandler);

enum EscHandler {
    Terminal(Box<dyn Fn(&mut InputHandler)>),
    /// Resets the terminal and the parser itself.
    FullReset,
}

/// Prefix, intermediates and final byte of a sequence, one byte each.
fn identifier(id: &str) -> u32 {
    id.bytes()
        .fold(0, |ident, byte| (ident << 8) | u32::from(byte))
}

/// Printable characters, which the parser hands over in runs.
fn is_printable(code: u32) -> bool {
    code >= 0x20 && !(0x7f..NON_ASCII_PRINTABLE).contains(&code)
}

/// The end of the run that starts at `start` and whose later items satisfy `belongs`.
fn run_end(data: &[u32], start: usize, belongs: impl Fn(u32) -> bool) -> usize {
    let mut end = start + 1;
    while end < data.len() && belongs(data[end]) {
        end += 1;
    }
    end
}

pub struct EscapeSequenceParser {
    state: State,
    params: Params,
    collect: u32,
    osc: OscParser,
    dcs: DcsParser,
    execute_handlers: HashMap<u32, ExecuteHandler>,
    csi_handlers: HashMap<u32, Vec<CsiHandler>>,
    esc_handlers: HashMap<u32, EscHandler>,
}

impl EscapeSequenceParser {
    pub fn new() -> Self {
        let mut params = Params::default();
        params.reset();
        let mut parser = Self {
            state: State::Ground,
            params,
            collect: 0,
            osc: OscParser::new(),
            dcs: DcsParser::new(),
            execute_handlers: HashMap::new(),
            csi_handlers: HashMap::new(),
            esc_handlers: HashMap::new(),
        };
        // The second half of a string terminator, ESC \.
        parser.on_esc("\\", |_| {});
        parser
    }

    pub fn on_csi(&mut self, id: &str, handler: CsiHandler) {
        self.csi_handlers
            .entry(identifier(id))
            .or_default()
            .push(handler);
    }

    pub fn on_esc(&mut self, id: &str, handler: impl Fn(&mut InputHandler) + 'static) {
        self.esc_handlers
            .insert(identifier(id), EscHandler::Terminal(Box::new(handler)));
    }

    pub fn on_full_reset(&mut self, id: &str) {
        self.esc_handlers
            .insert(identifier(id), EscHandler::FullReset);
    }

    pub fn on_execute(&mut self, code: u8, handler: ExecuteHandler) {
        self.execute_handlers.insert(u32::from(code), handler);
    }

    pub fn on_osc(&mut self, id: u32, handler: OscHandler) {
        self.osc.register(id, handler);
    }

    pub fn on_dcs(&mut self, id: &str, handler: DcsHandler) {
        self.dcs.register(identifier(id), handler);
    }

    fn reset(&mut self) {
        self.osc.reset();
        self.dcs.reset();
        self.clear();
    }

    fn clear(&mut self) {
        self.params.reset();
        self.collect = 0;
    }

    /// Runs the handlers of a control sequence. Unknown sequences are ignored.
    fn dispatch_csi(&mut self, code: u32, terminal: &mut InputHandler) {
        if let Some(handlers) = self.csi_handlers.get(&(self.collect << 8 | code)) {
            for handler in handlers.iter().rev() {
                if handler(terminal, &self.params) {
                    break;
                }
            }
        }
    }

    fn dispatch_esc(&mut self, code: u32, terminal: &mut InputHandler) {
        match self.esc_handlers.get(&(self.collect << 8 | code)) {
            Some(EscHandler::Terminal(handler)) => handler(terminal),
            Some(EscHandler::FullReset) => {
                self.reset();
                terminal.reset();
            }
            None => {}
        }
    }

    pub fn parse(&mut self, data: &[u32], terminal: &mut InputHandler) {
        let table = &*VT500_TRANSITION_TABLE;
        let mut i = 0;
        while i < data.len() {
            let code = data[i];
            let mut end = i + 1;
            let (action, mut next) = table.get(self.state, code);
            match action {
                Action::Print => {
                    end = run_end(data, i, is_printable);
                    terminal.print(&data[i..end]);
                }
                Action::Execute => {
                    if let Some(handler) = self.execute_handlers.get(&code) {
                        handler(terminal);
                    }
                    terminal.preceding = CharProperties::NONE;
                }
                Action::Ignore | Action::Error => {}
                Action::CsiDispatch => {
                    self.dispatch_csi(code, terminal);
                    terminal.preceding = CharProperties::NONE;
                }
                Action::Param => {
                    end = i;
                    while let Some(&code @ 0x30..=0x3b) = data.get(end) {
                        match code {
                            0x3b => self.params.add_param(0),
                            0x3a => self.params.add_sub_param(-1),
                            _ => self.params.add_digit(code as i32 - 0x30),
                        }
                        end += 1;
                    }
                }
                Action::Collect => self.collect = (self.collect << 8) | code,
                Action::EscDispatch => {
                    self.dispatch_esc(code, terminal);
                    terminal.preceding = CharProperties::NONE;
                }
                Action::Clear => self.clear(),
                Action::DcsHook => self.dcs.hook(self.collect << 8 | code, &self.params),
                Action::DcsPut => {
                    // DEL is part of the payload once a run has started.
                    let belongs =
                        |code: u32| !matches!(code, 0x18 | 0x1a | 0x1b | 0x80..NON_ASCII_PRINTABLE);
                    end = run_end(data, i, belongs);
                    self.dcs.put(&data[i..end]);
                }
                Action::DcsUnhook => {
                    self.dcs.unhook(code != 0x18 && code != 0x1a, terminal);
                    if code == 0x1b {
                        next = State::Escape;
                    }
                    self.clear();
                    terminal.preceding = CharProperties::NONE;
                }
                Action::OscStart => self.osc.start(),
                Action::OscPut => {
                    end = run_end(data, i, |code| {
                        code >= 0x20 && !(0x80..NON_ASCII_PRINTABLE).contains(&code)
                    });
                    self.osc.put(&data[i..end]);
                }
                Action::OscEnd => {
                    self.osc.end(code != 0x18 && code != 0x1a, terminal);
                    if code == 0x1b {
                        next = State::Escape;
                    }
                    self.clear();
                    terminal.preceding = CharProperties::NONE;
                }
            }
            self.state = next;
            i = end;
        }
    }
}
