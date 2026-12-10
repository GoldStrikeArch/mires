//! Dense function index arena for whole-program interprocedural analyses.
//!
//! Maps a sorted `BTreeMap<JsName, ...>` once into dense [`FuncIdx`] handles backed by
//! [`IndexVec`] and an O(1) `HashMap<&str, FuncIdx>` lookup table. Iteration preserves the
//! deterministic `JsName` ordering with zero `JsName` cloning during fixpoint passes.

use std::borrow::Borrow;
use std::collections::{BTreeMap, HashMap};

use rcgjs_object::index_vec::{Idx, IndexVec};

use crate::item::JsName;
use crate::jir::decline::Decline;
use crate::jir::repr::Func;

/// Dense index of a lowered function inside a [`ProgramIndex`].
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct FuncIdx(pub u32);

impl Idx for FuncIdx {
    fn new(idx: usize) -> Self {
        Self(u32::try_from(idx).expect("FuncIdx overflows u32"))
    }

    fn index(self) -> usize {
        self.0 as usize
    }
}

/// Dense arena of lowered functions in deterministic `JsName` sort order, with O(1) name lookup.
#[derive(Clone, Debug)]
pub struct ProgramIndex<'a> {
    entries: IndexVec<FuncIdx, (&'a JsName, &'a Func)>,
    by_name: HashMap<&'a str, FuncIdx>,
}

impl<'a> ProgramIndex<'a> {
    /// Indexes every `Ok` function from a lane map in deterministic `JsName` order.
    pub fn from_results<F: Borrow<Func>>(funcs: &'a BTreeMap<JsName, Result<F, Decline>>) -> Self {
        let mut entries = IndexVec::with_capacity(funcs.len());
        let mut by_name = HashMap::with_capacity(funcs.len());
        for (name, res) in funcs {
            let Ok(func) = res else { continue };
            let idx = entries.push((name, func.borrow()));
            by_name.insert(name.as_str(), idx);
        }
        Self { entries, by_name }
    }

    /// Indexes every function from a `&BTreeMap<JsName, &Func>` map in deterministic `JsName`
    /// order.
    pub fn from_refs(funcs: &'a BTreeMap<JsName, &'a Func>) -> Self {
        let mut entries = IndexVec::with_capacity(funcs.len());
        let mut by_name = HashMap::with_capacity(funcs.len());
        for (name, &func) in funcs {
            let idx = entries.push((name, func));
            by_name.insert(name.as_str(), idx);
        }
        Self { entries, by_name }
    }

    /// Number of indexed functions.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the index contains no functions.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "standard collection query paired with len()")
    )]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Looks up a function's dense [`FuncIdx`] by its JS link name in O(1).
    pub fn idx_of(&self, name: &str) -> Option<FuncIdx> {
        self.by_name.get(name).copied()
    }

    /// Returns the `(&JsName, &Func)` pair at `idx`.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "shared ProgramIndex entry accessor for whole-program analyses"
        )
    )]
    pub fn get(&self, idx: FuncIdx) -> (&'a JsName, &'a Func) {
        self.entries[idx]
    }

    /// Returns the JS link name of `idx`.
    pub fn name(&self, idx: FuncIdx) -> &'a JsName {
        self.entries[idx].0
    }

    /// Returns the lowered [`Func`] body of `idx`.
    pub fn func(&self, idx: FuncIdx) -> &'a Func {
        self.entries[idx].1
    }

    /// Iterates over `(FuncIdx, &JsName, &Func)` in deterministic `JsName` order.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = (FuncIdx, &'a JsName, &'a Func)> + '_ {
        self.entries
            .iter_enumerated()
            .map(|(idx, &(name, func))| (idx, name, func))
    }

    /// Iterates over all dense indices `FuncIdx(0)..FuncIdx(len)` in deterministic order.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "shared dense function-index iterator for whole-program analyses"
        )
    )]
    pub fn indices(&self) -> impl DoubleEndedIterator<Item = FuncIdx> + ExactSizeIterator {
        (0..self.entries.len()).map(FuncIdx::new)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jir::decline::EncodeDecline;
    use crate::jir::repr::{FuncBuilder, RTerm};
    use crate::jir::semantic::{AbiSignature, DefinitionId, ItemId, Signature, TypeId};

    fn empty_func(hash: u64) -> Func {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: hash,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature::default(),
                arguments: Vec::new(),
                result: TypeId(1),
            },
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        b.finish()
    }

    #[test]
    fn from_results_skips_declined_and_preserves_sorted_order() {
        let mut funcs = BTreeMap::new();
        funcs.insert(JsName::new("zeta".to_owned()), Ok(empty_func(3)));
        funcs.insert(
            JsName::new("declined".to_owned()),
            Err(Decline::Encode(EncodeDecline::ThreadLocal)),
        );
        funcs.insert(JsName::new("alpha".to_owned()), Ok(empty_func(1)));
        funcs.insert(JsName::new("mid".to_owned()), Ok(empty_func(2)));

        let index = ProgramIndex::from_results(&funcs);
        assert_eq!(index.len(), 3);
        assert!(!index.is_empty());
        assert_eq!(index.idx_of("alpha"), Some(FuncIdx(0)));
        assert_eq!(index.idx_of("mid"), Some(FuncIdx(1)));
        assert_eq!(index.idx_of("zeta"), Some(FuncIdx(2)));
        assert_eq!(index.idx_of("declined"), None);
        assert_eq!(index.idx_of("missing"), None);

        let ordered: Vec<(FuncIdx, &str, u64)> = index
            .iter()
            .map(|(idx, name, func)| (idx, name.as_str(), func.item.definition.local_hash))
            .collect();
        assert_eq!(
            ordered,
            vec![
                (FuncIdx(0), "alpha", 1),
                (FuncIdx(1), "mid", 2),
                (FuncIdx(2), "zeta", 3),
            ]
        );
        assert_eq!(index.name(FuncIdx(1)).as_str(), "mid");
        assert_eq!(index.func(FuncIdx(2)).item.definition.local_hash, 3);
    }

    #[test]
    fn from_refs_indexes_borrowed_funcs() {
        let f1 = empty_func(10);
        let f2 = empty_func(20);
        let mut map = BTreeMap::new();
        map.insert(JsName::new("b".to_owned()), &f2);
        map.insert(JsName::new("a".to_owned()), &f1);

        let index = ProgramIndex::from_refs(&map);
        assert_eq!(index.len(), 2);
        assert_eq!(index.idx_of("a"), Some(FuncIdx(0)));
        assert_eq!(index.idx_of("b"), Some(FuncIdx(1)));
        assert_eq!(index.get(FuncIdx(0)).0.as_str(), "a");
        assert_eq!(
            index.indices().collect::<Vec<_>>(),
            vec![FuncIdx(0), FuncIdx(1)]
        );
    }
}
