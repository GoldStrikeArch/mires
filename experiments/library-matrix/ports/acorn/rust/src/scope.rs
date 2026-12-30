//! Scopes: the names they declare, and what the scope around the current position permits.

use std::borrow::Cow;
use std::collections::HashMap;

use crate::error::Parse;
use crate::parser::Parser;

pub const SCOPE_TOP: u32 = 1;
pub const SCOPE_FUNCTION: u32 = 2;
pub const SCOPE_ASYNC: u32 = 4;
pub const SCOPE_GENERATOR: u32 = 8;
pub const SCOPE_ARROW: u32 = 16;
pub const SCOPE_SIMPLE_CATCH: u32 = 32;
pub const SCOPE_SUPER: u32 = 64;
pub const SCOPE_DIRECT_SUPER: u32 = 128;
pub const SCOPE_CLASS_STATIC_BLOCK: u32 = 256;
pub const SCOPE_CLASS_FIELD_INIT: u32 = 512;
pub const SCOPE_SWITCH: u32 = 1024;
const SCOPE_VAR: u32 = SCOPE_TOP | SCOPE_FUNCTION | SCOPE_CLASS_STATIC_BLOCK;

pub fn function_flags(is_async: bool, is_generator: bool) -> u32 {
    SCOPE_FUNCTION
        | if is_async { SCOPE_ASYNC } else { 0 }
        | if is_generator { SCOPE_GENERATOR } else { 0 }
}

/// How a name is bound.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Binding {
    Var,
    Lexical,
    Function,
    SimpleCatch,
    /// A function's name as seen inside the function, which declares nothing.
    Outside,
}

pub struct Scope<'a> {
    flags: u32,
    var: Vec<Cow<'a, str>>,
    lexical: Vec<Cow<'a, str>>,
    functions: Vec<Cow<'a, str>>,
}

impl Scope<'_> {
    pub fn new(flags: u32) -> Self {
        Self {
            flags,
            var: Vec::new(),
            lexical: Vec::new(),
            functions: Vec::new(),
        }
    }

    pub fn has(&self, flags: u32) -> bool {
        self.flags & flags != 0
    }
}

/// Exported names that have no declaration yet, with their positions in order of appearance.
#[derive(Default)]
pub struct UndefinedExports<'a> {
    names: HashMap<Cow<'a, str>, (usize, usize)>,
    count: usize,
}

impl<'a> UndefinedExports<'a> {
    fn insert(&mut self, name: Cow<'a, str>, start: usize) {
        let count = self.count;
        self.names.entry(name).or_insert((count, start)).1 = start;
        self.count += 1;
    }

    fn remove(&mut self, name: &str) {
        self.names.remove(name);
    }

    pub fn first(&self) -> Option<(&str, usize)> {
        self.names
            .iter()
            .min_by_key(|(_, &(order, _))| order)
            .map(|(name, &(_, start))| (&**name, start))
    }
}

/// The private names a class body declares, and those it uses.
#[derive(Default)]
pub struct PrivateNames<'a> {
    pub declared: HashMap<Cow<'a, str>, PrivateElement>,
    pub used: Vec<(Cow<'a, str>, usize)>,
}

/// A getter and a setter may share a private name if both or neither are static.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PrivateElement {
    Getter { is_static: bool },
    Setter { is_static: bool },
    Other,
}

impl<'a> Parser<'a> {
    pub fn enter_scope(&mut self, flags: u32) {
        self.scopes.push(Scope::new(flags));
    }

    pub fn exit_scope(&mut self) {
        self.scopes.pop();
    }

    pub fn current_scope(&self) -> &Scope<'a> {
        &self.scopes[self.scopes.len() - 1]
    }

    /// The scope `var` declarations and `await` belong to.
    fn var_scope(&self) -> &Scope<'a> {
        let flags = SCOPE_VAR | SCOPE_CLASS_FIELD_INIT;
        self.scopes
            .iter()
            .rev()
            .find(|scope| scope.has(flags))
            .unwrap_or(&self.scopes[0])
    }

    /// The scope `this` and `super` refer to.
    fn this_scope(&self) -> &Scope<'a> {
        let flags = SCOPE_VAR | SCOPE_CLASS_FIELD_INIT;
        self.scopes
            .iter()
            .rev()
            .find(|scope| scope.has(flags) && !scope.has(SCOPE_ARROW))
            .unwrap_or(&self.scopes[0])
    }

    pub fn in_function(&self) -> bool {
        self.var_scope().has(SCOPE_FUNCTION)
    }

    pub fn in_generator(&self) -> bool {
        self.var_scope().has(SCOPE_GENERATOR)
    }

    pub fn in_async(&self) -> bool {
        self.var_scope().has(SCOPE_ASYNC)
    }

    pub fn in_class_static_block(&self) -> bool {
        self.var_scope().has(SCOPE_CLASS_STATIC_BLOCK)
    }

    pub fn in_class_field_init(&self) -> bool {
        !self.this_scope().has(SCOPE_VAR)
    }

    pub fn can_await(&self) -> bool {
        for scope in self.scopes.iter().rev() {
            if scope.has(SCOPE_CLASS_STATIC_BLOCK | SCOPE_CLASS_FIELD_INIT) {
                return false;
            }
            if scope.has(SCOPE_FUNCTION) {
                return scope.has(SCOPE_ASYNC);
            }
        }
        self.options.in_module && self.options.ecma_version >= 13
    }

    pub fn allow_super(&self) -> bool {
        self.this_scope().has(SCOPE_SUPER)
    }

    pub fn allow_direct_super(&self) -> bool {
        self.this_scope().has(SCOPE_DIRECT_SUPER)
    }

    pub fn allow_new_target(&self) -> bool {
        self.scopes.iter().rev().any(|scope| {
            scope.has(SCOPE_CLASS_STATIC_BLOCK | SCOPE_CLASS_FIELD_INIT)
                || scope.has(SCOPE_FUNCTION) && !scope.has(SCOPE_ARROW)
        })
    }

    pub fn allow_using(&self) -> bool {
        let scope = self.current_scope();
        !scope.has(SCOPE_SWITCH) && (self.options.in_module || !scope.has(SCOPE_TOP))
    }

    fn treats_functions_as_var(&self, scope: &Scope<'a>) -> bool {
        scope.has(SCOPE_FUNCTION) || !self.options.in_module && scope.has(SCOPE_TOP)
    }

    /// How a strict, async or generator function declaration binds its name.
    pub fn strict_function_binding(&self) -> Binding {
        if self.treats_functions_as_var(self.current_scope()) {
            Binding::Var
        } else {
            Binding::Lexical
        }
    }

    pub fn declare_name(&mut self, name: &Cow<'a, str>, binding: Binding, pos: usize) -> Parse<()> {
        let is_redeclared = match binding {
            Binding::Outside => false,
            Binding::Var => self.declare_var(name),
            Binding::Lexical | Binding::SimpleCatch | Binding::Function => {
                self.declare_in_current_scope(name, binding)
            }
        };
        if is_redeclared {
            return self.raise(
                pos,
                &format!("Identifier '{name}' has already been declared"),
            );
        }
        Ok(())
    }

    fn declare_in_current_scope(&mut self, name: &Cow<'a, str>, binding: Binding) -> bool {
        let functions_are_vars = self.treats_functions_as_var(self.current_scope());
        let last = self.scopes.len() - 1;
        let scope = &mut self.scopes[last];
        match binding {
            Binding::Lexical => {
                let is_redeclared = scope.lexical.contains(name)
                    || scope.functions.contains(name)
                    || scope.var.contains(name);
                scope.lexical.push(name.clone());
                if self.options.in_module && scope.has(SCOPE_TOP) {
                    self.undefined_exports.remove(name);
                }
                is_redeclared
            }
            Binding::Function => {
                let is_redeclared =
                    scope.lexical.contains(name) || !functions_are_vars && scope.var.contains(name);
                scope.functions.push(name.clone());
                is_redeclared
            }
            _ => {
                scope.lexical.push(name.clone());
                false
            }
        }
    }

    /// Declares the name in every scope up to the function's.
    fn declare_var(&mut self, name: &Cow<'a, str>) -> bool {
        for index in (0..self.scopes.len()).rev() {
            let functions_are_vars = self.treats_functions_as_var(&self.scopes[index]);
            let scope = &mut self.scopes[index];
            let is_catch_param =
                scope.has(SCOPE_SIMPLE_CATCH) && scope.lexical.first() == Some(name);
            if scope.lexical.contains(name) && !is_catch_param
                || !functions_are_vars && scope.functions.contains(name)
            {
                return true;
            }
            scope.var.push(name.clone());
            if self.options.in_module && scope.has(SCOPE_TOP) {
                self.undefined_exports.remove(name);
            }
            if scope.has(SCOPE_VAR) {
                break;
            }
        }
        false
    }

    /// Notes an export of a name that the module has not declared so far.
    pub fn check_local_export(&mut self, name: &Cow<'a, str>, start: usize) {
        let top = &self.scopes[0];
        if !top.lexical.contains(name) && !top.var.contains(name) {
            self.undefined_exports.insert(name.clone(), start);
        }
    }
}
