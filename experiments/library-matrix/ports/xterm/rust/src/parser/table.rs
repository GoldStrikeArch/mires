//! The transition table, after <https://vt100.net/emu/dec_ansi_parser>.

use std::ops::Range;
use std::sync::LazyLock;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum State {
    Ground,
    Escape,
    EscapeIntermediate,
    CsiEntry,
    CsiParam,
    CsiIntermediate,
    CsiIgnore,
    SosPmApcString,
    OscString,
    DcsEntry,
    DcsParam,
    DcsIgnore,
    DcsIntermediate,
    DcsPassthrough,
}

const STATES: [State; 14] = [
    State::Ground,
    State::Escape,
    State::EscapeIntermediate,
    State::CsiEntry,
    State::CsiParam,
    State::CsiIntermediate,
    State::CsiIgnore,
    State::SosPmApcString,
    State::OscString,
    State::DcsEntry,
    State::DcsParam,
    State::DcsIgnore,
    State::DcsIntermediate,
    State::DcsPassthrough,
];

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Action {
    Ignore,
    Error,
    Print,
    Execute,
    OscStart,
    OscPut,
    OscEnd,
    CsiDispatch,
    Param,
    Collect,
    EscDispatch,
    Clear,
    DcsHook,
    DcsPut,
    DcsUnhook,
}

const ACTIONS: [Action; 15] = [
    Action::Ignore,
    Action::Error,
    Action::Print,
    Action::Execute,
    Action::OscStart,
    Action::OscPut,
    Action::OscEnd,
    Action::CsiDispatch,
    Action::Param,
    Action::Collect,
    Action::EscDispatch,
    Action::Clear,
    Action::DcsHook,
    Action::DcsPut,
    Action::DcsUnhook,
];

/// Stands for every printable character outside of ASCII.
pub const NON_ASCII_PRINTABLE: u32 = 0xa0;

/// One byte per state and character: the action in the upper four bits, the next state below.
pub struct TransitionTable(Vec<u8>);

impl TransitionTable {
    fn add(&mut self, code: u8, state: State, action: Action, next: State) {
        self.0[(state as usize) << 8 | usize::from(code)] = (action as u8) << 4 | next as u8;
    }

    fn add_many(
        &mut self,
        codes: impl IntoIterator<Item = u8>,
        state: State,
        action: Action,
        next: State,
    ) {
        for code in codes {
            self.add(code, state, action, next);
        }
    }

    pub fn get(&self, state: State, code: u32) -> (Action, State) {
        let code = code.min(NON_ASCII_PRINTABLE);
        let entry = self.0[(state as usize) << 8 | code as usize];
        (
            ACTIONS[usize::from(entry >> 4)],
            STATES[usize::from(entry & 15)],
        )
    }
}

pub static VT500_TRANSITION_TABLE: LazyLock<TransitionTable> = LazyLock::new(|| {
    use Action as A;
    use State as S;

    const PRINTABLES: Range<u8> = 0x20..0x7f;
    const DIGITS: Range<u8> = 0x30..0x3c;
    const PREFIXES: [u8; 4] = [0x3c, 0x3d, 0x3e, 0x3f];
    const INTERMEDIATES: Range<u8> = 0x20..0x30;
    const FINALS: Range<u8> = 0x40..0x7f;
    let executables = || (0x00..0x18).chain([0x19]).chain(0x1c..0x20);

    let mut table = TransitionTable(vec![(A::Error as u8) << 4 | S::Ground as u8; 4095]);
    table.add_many(PRINTABLES, S::Ground, A::Print, S::Ground);
    for state in STATES {
        table.add_many([0x18, 0x1a, 0x99, 0x9a], state, A::Execute, S::Ground);
        table.add_many(0x80..0x90, state, A::Execute, S::Ground);
        table.add_many(0x90..0x98, state, A::Execute, S::Ground);
        table.add(0x9c, state, A::Ignore, S::Ground);
        table.add(0x1b, state, A::Clear, S::Escape);
        table.add(0x9d, state, A::OscStart, S::OscString);
        table.add_many([0x98, 0x9e, 0x9f], state, A::Ignore, S::SosPmApcString);
        table.add(0x9b, state, A::Clear, S::CsiEntry);
        table.add(0x90, state, A::Clear, S::DcsEntry);
    }
    // Executables and DEL.
    table.add_many(executables(), S::Ground, A::Execute, S::Ground);
    table.add_many(executables(), S::Escape, A::Execute, S::Escape);
    table.add(0x7f, S::Escape, A::Ignore, S::Escape);
    table.add_many(executables(), S::OscString, A::Ignore, S::OscString);
    table.add_many(executables(), S::CsiEntry, A::Execute, S::CsiEntry);
    table.add(0x7f, S::CsiEntry, A::Ignore, S::CsiEntry);
    table.add_many(executables(), S::CsiParam, A::Execute, S::CsiParam);
    table.add(0x7f, S::CsiParam, A::Ignore, S::CsiParam);
    table.add_many(executables(), S::CsiIgnore, A::Execute, S::CsiIgnore);
    table.add_many(
        executables(),
        S::CsiIntermediate,
        A::Execute,
        S::CsiIntermediate,
    );
    table.add(0x7f, S::CsiIntermediate, A::Ignore, S::CsiIntermediate);
    table.add_many(
        executables(),
        S::EscapeIntermediate,
        A::Execute,
        S::EscapeIntermediate,
    );
    table.add(
        0x7f,
        S::EscapeIntermediate,
        A::Ignore,
        S::EscapeIntermediate,
    );
    // OSC.
    table.add(0x5d, S::Escape, A::OscStart, S::OscString);
    table.add_many(PRINTABLES, S::OscString, A::OscPut, S::OscString);
    table.add(0x7f, S::OscString, A::OscPut, S::OscString);
    table.add_many(
        [0x9c, 0x1b, 0x18, 0x1a, 0x07],
        S::OscString,
        A::OscEnd,
        S::Ground,
    );
    table.add_many(0x1c..0x20, S::OscString, A::Ignore, S::OscString);
    // SOS, PM and APC do nothing.
    table.add_many([0x58, 0x5e, 0x5f], S::Escape, A::Ignore, S::SosPmApcString);
    table.add_many(PRINTABLES, S::SosPmApcString, A::Ignore, S::SosPmApcString);
    table.add_many(
        executables(),
        S::SosPmApcString,
        A::Ignore,
        S::SosPmApcString,
    );
    table.add(0x9c, S::SosPmApcString, A::Ignore, S::Ground);
    table.add(0x7f, S::SosPmApcString, A::Ignore, S::SosPmApcString);
    // CSI.
    table.add(0x5b, S::Escape, A::Clear, S::CsiEntry);
    table.add_many(FINALS, S::CsiEntry, A::CsiDispatch, S::Ground);
    table.add_many(DIGITS, S::CsiEntry, A::Param, S::CsiParam);
    table.add_many(PREFIXES, S::CsiEntry, A::Collect, S::CsiParam);
    table.add_many(DIGITS, S::CsiParam, A::Param, S::CsiParam);
    table.add_many(FINALS, S::CsiParam, A::CsiDispatch, S::Ground);
    table.add_many(PREFIXES, S::CsiParam, A::Ignore, S::CsiIgnore);
    table.add_many(0x20..0x40, S::CsiIgnore, A::Ignore, S::CsiIgnore);
    table.add(0x7f, S::CsiIgnore, A::Ignore, S::CsiIgnore);
    table.add_many(FINALS, S::CsiIgnore, A::Ignore, S::Ground);
    table.add_many(INTERMEDIATES, S::CsiEntry, A::Collect, S::CsiIntermediate);
    table.add_many(
        INTERMEDIATES,
        S::CsiIntermediate,
        A::Collect,
        S::CsiIntermediate,
    );
    table.add_many(0x30..0x40, S::CsiIntermediate, A::Ignore, S::CsiIgnore);
    table.add_many(FINALS, S::CsiIntermediate, A::CsiDispatch, S::Ground);
    table.add_many(INTERMEDIATES, S::CsiParam, A::Collect, S::CsiIntermediate);
    // ESC.
    table.add_many(INTERMEDIATES, S::Escape, A::Collect, S::EscapeIntermediate);
    table.add_many(
        INTERMEDIATES,
        S::EscapeIntermediate,
        A::Collect,
        S::EscapeIntermediate,
    );
    table.add_many(0x30..0x7f, S::EscapeIntermediate, A::EscDispatch, S::Ground);
    table.add_many(0x30..0x50, S::Escape, A::EscDispatch, S::Ground);
    table.add_many(0x51..0x58, S::Escape, A::EscDispatch, S::Ground);
    table.add_many([0x59, 0x5a, 0x5c], S::Escape, A::EscDispatch, S::Ground);
    table.add_many(0x60..0x7f, S::Escape, A::EscDispatch, S::Ground);
    // DCS.
    table.add(0x50, S::Escape, A::Clear, S::DcsEntry);
    table.add_many(executables(), S::DcsEntry, A::Ignore, S::DcsEntry);
    table.add(0x7f, S::DcsEntry, A::Ignore, S::DcsEntry);
    table.add_many(0x1c..0x20, S::DcsEntry, A::Ignore, S::DcsEntry);
    table.add_many(INTERMEDIATES, S::DcsEntry, A::Collect, S::DcsIntermediate);
    table.add_many(DIGITS, S::DcsEntry, A::Param, S::DcsParam);
    table.add_many(PREFIXES, S::DcsEntry, A::Collect, S::DcsParam);
    table.add_many(executables(), S::DcsIgnore, A::Ignore, S::DcsIgnore);
    table.add_many(0x20..0x80, S::DcsIgnore, A::Ignore, S::DcsIgnore);
    table.add_many(0x1c..0x20, S::DcsIgnore, A::Ignore, S::DcsIgnore);
    table.add_many(executables(), S::DcsParam, A::Ignore, S::DcsParam);
    table.add(0x7f, S::DcsParam, A::Ignore, S::DcsParam);
    table.add_many(0x1c..0x20, S::DcsParam, A::Ignore, S::DcsParam);
    table.add_many(DIGITS, S::DcsParam, A::Param, S::DcsParam);
    table.add_many(PREFIXES, S::DcsParam, A::Ignore, S::DcsIgnore);
    table.add_many(INTERMEDIATES, S::DcsParam, A::Collect, S::DcsIntermediate);
    table.add_many(
        executables(),
        S::DcsIntermediate,
        A::Ignore,
        S::DcsIntermediate,
    );
    table.add(0x7f, S::DcsIntermediate, A::Ignore, S::DcsIntermediate);
    table.add_many(
        0x1c..0x20,
        S::DcsIntermediate,
        A::Ignore,
        S::DcsIntermediate,
    );
    table.add_many(
        INTERMEDIATES,
        S::DcsIntermediate,
        A::Collect,
        S::DcsIntermediate,
    );
    table.add_many(0x30..0x40, S::DcsIntermediate, A::Ignore, S::DcsIgnore);
    table.add_many(FINALS, S::DcsIntermediate, A::DcsHook, S::DcsPassthrough);
    table.add_many(FINALS, S::DcsParam, A::DcsHook, S::DcsPassthrough);
    table.add_many(FINALS, S::DcsEntry, A::DcsHook, S::DcsPassthrough);
    table.add_many(
        executables(),
        S::DcsPassthrough,
        A::DcsPut,
        S::DcsPassthrough,
    );
    table.add_many(PRINTABLES, S::DcsPassthrough, A::DcsPut, S::DcsPassthrough);
    table.add(0x7f, S::DcsPassthrough, A::Ignore, S::DcsPassthrough);
    table.add_many(
        [0x1b, 0x9c, 0x18, 0x1a],
        S::DcsPassthrough,
        A::DcsUnhook,
        S::Ground,
    );
    // Printable characters outside of ASCII.
    const UNICODE: u8 = NON_ASCII_PRINTABLE as u8;
    table.add(UNICODE, S::Ground, A::Print, S::Ground);
    table.add(UNICODE, S::OscString, A::OscPut, S::OscString);
    table.add(UNICODE, S::CsiIgnore, A::Ignore, S::CsiIgnore);
    table.add(UNICODE, S::DcsIgnore, A::Ignore, S::DcsIgnore);
    table.add(UNICODE, S::DcsPassthrough, A::DcsPut, S::DcsPassthrough);
    table
});
