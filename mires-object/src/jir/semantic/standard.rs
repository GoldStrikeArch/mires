//! Standard-library operation identities recognized across `backend/` and `mires-link/`.

use serde::{Deserialize, Serialize};

/// Standard-library operation families eligible for native representation analysis.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub enum StandardOperation {
    /// Append-only: postcard serializes this enum by index.
    VecNew,
    VecWithCapacity,
    VecLen,
    VecCapacity,
    VecPush,
    VecClear,
    VecReserve,
    VecAsSlice,
    VecAsMutSlice,
    VecPop,
    VecIsEmpty,
    VecRemove,
    VecIndex,
    VecIndexMut,
    VecDrop,
    StringNew,
    StringWithCapacity,
    StringLen,
    StringCapacity,
    StringPush,
    StringPushStr,
    StringClear,
    StringAsStr,
    StringDrop,
    SliceSwap,
    StringFmtWriteStr,
    StringFmtWriteChar,
    StringFmtWriteFmt,
    F64SpecToString,
    IntToString,
    BoolToString,
    CharToString,
    /// `Argument::new_display` for a proven default-Display primitive, `&str`, `String`, or `f64`.
    FormatArgumentNewDisplay,
    /// `Arguments::new` for a compiler-generated `format_args!` template.
    FormatArgsNew,
    /// The exact `fn(Arguments) -> String` that owns a formatted result.
    FormatArgsToString,
    /// Compiler-generated drop glue for a default-allocator `Box<T>`.
    BoxDrop,
    // `str` call-site identities tagged by the producer for direct ByteStr lowering.
    /// `str::len`.
    StrLen,
    /// `str::is_char_boundary`.
    StrIsCharBoundary,
    /// `str::starts_with` with a `&str` or `char` pattern.
    StrStartsWith,
    /// `str::ends_with` with a `&str` or `char` pattern.
    StrEndsWith,
    /// `str::find` with a `&str` or `char` pattern.
    StrFind,
    /// `str::rfind` with a `&str` or `char` pattern.
    StrRFind,
    /// `str::contains` with a `&str` or `char` pattern.
    StrContains,
    /// `<str as Index<I>>::index` for `I` one of `Range`, `RangeFrom`, `RangeTo`, `RangeFull`
    /// of `usize`.
    StrIndex,
    /// `<str as PartialEq>::eq`.
    StrEq,
    /// `<str as Ord>::cmp`.
    StrCmp,
    /// `str::strip_prefix` with a `&str` or `char` pattern.
    StrStripPrefix,
    /// `str::strip_suffix` with a `&str` or `char` pattern.
    StrStripSuffix,
    /// `str::trim`.
    StrTrim,
    /// `str::trim_start`.
    StrTrimStart,
    /// `str::trim_end`.
    StrTrimEnd,
    /// `str::get` with `Range`, `RangeFrom`, `RangeTo`, or `RangeFull` of `usize`.
    StrGet,
    /// `<str as PartialOrd>::partial_cmp`.
    StrPartialCmp,
    /// `str::is_ascii`.
    StrIsAscii,
    /// `str::is_ascii` delegates to the byte-slice method.
    SliceIsAscii,
    /// `Argument::new_lower_hex` for a proven integer type.
    FormatArgumentNewLowerHex,
    /// `Argument::new_upper_hex` for a proven integer type.
    FormatArgumentNewUpperHex,
    /// `<f64 as core::str::FromStr>::from_str`.
    F64FromStr,
    /// `<f32 as core::str::FromStr>::from_str`.
    F32FromStr,
    /// `core::slice::sort::{stable,unstable}::sort` (`mires_slice_{stable,unstable}_sort`).
    SliceSort,
    /// `core::slice::sort::shared::mires_sort_cmp` (`mires_slice_sort_cmp`).
    SliceSortCmp,
    /// `alloc::str::to_lowercase` (`mires_str_to_lowercase`).
    StrToLowercase,
    /// `alloc::str::to_uppercase` (`mires_str_to_uppercase`).
    StrToUppercase,
    StrByteAt,
    StrSliceUnchecked,
    /// `Vec::push_mut(&mut self, value: T) -> &mut T`.
    VecPushMut,
    /// `Vec::reserve_exact(&mut self, additional: usize)`.
    VecReserveExact,
    /// `Vec::shrink_to_fit(&mut self)`.
    VecShrinkToFit,
    /// `Vec::truncate(&mut self, len: usize)`.
    VecTruncate,
    /// `Vec::resize(&mut self, new_len: usize, value: T)`.
    VecResize,
    /// `Vec::swap_remove(&mut self, index: usize) -> T`.
    VecSwapRemove,
    /// `alloc::vec::from_elem(elem: T, n: usize) -> Vec<T>`.
    VecFromElem,
    /// `Vec::extend_from_slice(&mut self, other: &[T])`.
    VecExtendFromSlice,
    /// `<Vec<T> as Clone>::clone(&self) -> Vec<T>`.
    VecClone,
    /// `<[T]>::to_vec(&self) -> Vec<T>`.
    SliceToVec,
    /// `<Vec<T> as Index<R>>::index(&self, range: R) -> &[T]` for `Range`/`RangeFrom`/`RangeTo`/`RangeFull` of `usize`.
    VecRangeIndex,
    /// `<Vec<T> as IndexMut<R>>::index_mut(&mut self, range: R) -> &mut [T]` for `Range`/`RangeFrom`/`RangeTo`/`RangeFull` of `usize`.
    VecRangeIndexMut,
    /// `alloc::boxed::box_assume_init_into_vec_unsafe(b: Box<MaybeUninit<[T; N]>>) -> Vec<T>`.
    VecFromBoxArray,
    /// `<&Vec<T> as IntoIterator>::into_iter(&self) -> core::slice::Iter<T>`.
    VecIter,
    /// `<&mut Vec<T> as IntoIterator>::into_iter(&mut self) -> core::slice::IterMut<T>`.
    VecIterMut,
    /// `core::mem::replace(&mut Vec<T>, Vec<T>) -> Vec<T>`.
    VecReplace,
    /// `core::mem::swap(&mut Vec<T>, &mut Vec<T>)`.
    VecMemSwap,
    /// `BTreeMap::new() -> BTreeMap<K, V>` / `<BTreeMap<K, V> as Default>::default()`.
    BTreeMapNew,
    /// `BTreeMap::len(&self) -> usize`.
    BTreeMapLen,
    /// `BTreeMap::is_empty(&self) -> bool`.
    BTreeMapIsEmpty,
    /// `BTreeMap::clear(&mut self)`.
    BTreeMapClear,
    /// `BTreeMap::contains_key<Q>(&self, key: &Q) -> bool`.
    BTreeMapContainsKey,
    /// `BTreeMap::get<Q>(&self, key: &Q) -> Option<&V>`.
    BTreeMapGet,
    /// `BTreeMap::get_mut<Q>(&mut self, key: &Q) -> Option<&mut V>`.
    BTreeMapGetMut,
    /// `BTreeMap::insert(&mut self, key: K, value: V) -> Option<V>`.
    BTreeMapInsert,
    /// `BTreeMap::remove<Q>(&mut self, key: &Q) -> Option<V>`.
    BTreeMapRemove,
    /// `<BTreeMap<K, V> as Drop>::drop(&mut self)`.
    BTreeMapDrop,
    /// `alloc::alloc::mires_typed_alloc<T>(cap: usize, zeroed: bool) -> *mut T`.
    TypedAlloc,
    /// `alloc::alloc::mires_typed_realloc<T>(ptr: *mut T, old_cap: usize, new_cap: usize) -> *mut T`.
    TypedRealloc,
    /// `alloc::alloc::mires_typed_dealloc<T>(ptr: *mut T, cap: usize)`.
    TypedDealloc,
    /// `alloc::alloc::mires_box_new<T>(x: T) -> *mut T`.
    BoxNew,
    /// `alloc::alloc::mires_typed_dealloc_raw(ptr: *mut u8, layout: Layout)`.
    TypedDeallocRaw,
    /// `alloc::string::mires_str_new() -> String`.
    NativeStrNew,
    /// `alloc::string::mires_str_with_capacity(cap: usize) -> String`.
    NativeStrWithCapacity,
    /// `alloc::string::mires_str_from_str(s: &str) -> String`.
    NativeStrFromStr,
    /// `alloc::string::mires_str_as_str(s: &String) -> &str`.
    NativeStrAsStr,
    /// `alloc::string::mires_str_len(s: &String) -> usize`.
    NativeStrLen,
    /// `alloc::string::mires_str_capacity(s: &String) -> usize`.
    NativeStrCapacity,
    /// `alloc::string::mires_str_push_str(s: &mut String, rhs: &str)`.
    NativeStrPushStr,
    /// `alloc::string::mires_str_push(s: &mut String, ch: char)`.
    NativeStrPush,
    /// `alloc::string::mires_str_clear(s: &mut String)`.
    NativeStrClear,
    /// `alloc::string::mires_str_truncate_unchecked(s: &mut String, new_len: usize)`.
    NativeStrTruncate,
    /// `alloc::string::mires_str_reserve(s: &mut String, additional: usize)`.
    NativeStrReserve,
    /// `alloc::string::mires_str_shrink_to(s: &mut String, min_capacity: usize)`.
    NativeStrShrinkTo,
    /// `alloc::string::mires_str_from_vec_unchecked(bytes: Vec<u8>) -> String`.
    NativeStrFromVec,
    /// `alloc::string::mires_str_into_bytes(s: String) -> Vec<u8>`.
    NativeStrIntoBytes,
    /// `alloc::string::mires_str_replace_slice(s: &mut String, start: usize, end: usize, rep: &str)`.
    NativeStrReplaceSlice,
    /// `alloc::string::mires_str_extend_within(s: &mut String, start: usize, end: usize)`.
    NativeStrExtendWithin,
    /// `alloc::string::mires_str_clone_from(dst: &mut String, src: &String)`.
    NativeStrCloneFrom,
    /// `alloc::string::mires_str_to_ascii_lowercase(s: &str) -> String`.
    NativeStrToAsciiLowercase,
    /// `alloc::string::mires_str_to_ascii_uppercase(s: &str) -> String`.
    NativeStrToAsciiUppercase,
    /// `alloc::string::mires_str_repeat(s: &str, n: usize) -> String`.
    NativeStrRepeat,
    /// `core::str::traits::mires_str_eq(a: &str, b: &str) -> bool`.
    BstrEq,
    /// `core::str::traits::mires_str_cmp(a: &str, b: &str) -> Ordering`.
    BstrCmp,
    /// `core::str::pattern::mires_str_starts_with(haystack: &str, needle: &str) -> bool`.
    BstrStartsWith,
    /// `core::str::pattern::mires_str_ends_with(haystack: &str, needle: &str) -> bool`.
    BstrEndsWith,
    /// `core::str::pattern::mires_str_contains(haystack: &str, needle: &str) -> bool`.
    BstrContains,
    /// `core::str::pattern::mires_str_find_char(haystack: &str, start: usize, end: usize, needle: char) -> usize`.
    BstrFindChar,
    /// `core::str::pattern::mires_str_rfind_char(haystack: &str, start: usize, end: usize, needle: char) -> usize`.
    BstrRfindChar,
    /// `core::str::pattern::mires_str_find_str(haystack: &str, start: usize, end: usize, needle: &str) -> usize`.
    BstrFindStr,
    /// `core::str::pattern::mires_str_rfind_str(haystack: &str, start: usize, end: usize, needle: &str) -> usize`.
    BstrRfindStr,
    /// `alloc::rc::mires_rc_alloc_slice<T>(len: usize) -> *mut RcInner<[T]>`.
    RcAllocSlice,
    /// `alloc::sync::mires_arc_alloc_slice<T>(len: usize) -> *mut ArcInner<[T]>`.
    ArcAllocSlice,
    /// `alloc::vec::mires_vec_new<T>() -> Vec<T>`.
    NativeVecNew,
    /// `alloc::vec::mires_vec_with_capacity<T>(cap: usize) -> Vec<T>`.
    NativeVecWithCapacity,
    /// `alloc::vec::mires_vec_from_elem_zeroed<T>(n: usize) -> Vec<T>`.
    NativeVecFromElemZeroed,
    /// `alloc::vec::mires_vec_from_array<T, const N: usize>(arr: [T; N]) -> Vec<T>`.
    NativeVecFromArray,
    /// `alloc::vec::mires_vec_from_raw_parts<T>(ptr: *mut T, len: usize, cap: usize) -> Vec<T>`.
    NativeVecFromRawParts,
    /// `alloc::vec::mires_vec_capacity<T>(v: &Vec<T>) -> usize`.
    NativeVecCapacity,
    /// `alloc::vec::mires_vec_as_ptr<T>(v: &Vec<T>) -> *const T`.
    NativeVecAsPtr,
    /// `alloc::vec::mires_vec_as_mut_ptr<T>(v: &mut Vec<T>) -> *mut T`.
    NativeVecAsMutPtr,
    /// `alloc::vec::mires_vec_as_slice<T>(v: &Vec<T>) -> &[T]`.
    NativeVecAsSlice,
    /// `alloc::vec::mires_vec_as_mut_slice<T>(v: &mut Vec<T>) -> &mut [T]`.
    NativeVecAsMutSlice,
    /// `alloc::vec::mires_vec_reserve<T>(v: &mut Vec<T>, used_len: usize, add: usize)`.
    NativeVecReserve,
    /// `alloc::vec::mires_vec_reserve_exact<T>(v: &mut Vec<T>, used_len: usize, add: usize)`.
    NativeVecReserveExact,
    /// `alloc::vec::mires_vec_try_reserve<T>(v: &mut Vec<T>, used_len: usize, add: usize) -> bool`.
    NativeVecTryReserve,
    /// `alloc::vec::mires_vec_try_reserve_exact<T>(v: &mut Vec<T>, used_len: usize, add: usize) -> bool`.
    NativeVecTryReserveExact,
    /// `alloc::vec::mires_vec_shrink_to<T>(v: &mut Vec<T>, target_cap: usize)`.
    NativeVecShrinkTo,
    /// `alloc::vec::mires_vec_try_shrink_to<T>(v: &mut Vec<T>, target_cap: usize) -> bool`.
    NativeVecTryShrinkTo,
    /// `alloc::vec::mires_vec_grow_one<T>(v: &mut Vec<T>)`.
    NativeVecGrowOne,
    /// `alloc::vec::mires_vec_push<T>(v: &mut Vec<T>, val: T)`.
    NativeVecPush,
    /// `alloc::vec::mires_vec_push_mut<T>(v: &mut Vec<T>, val: T) -> &mut T`.
    NativeVecPushMut,
    /// `alloc::vec::mires_vec_pop<T>(v: &mut Vec<T>) -> Option<T>`.
    NativeVecPop,
    /// `alloc::vec::mires_vec_into_boxed_slice<T>(v: Vec<T>) -> Box<[T]>`.
    NativeVecIntoBoxedSlice,
    /// `BTreeMap::iter(&self) -> btree_map::Iter<'_, K, V>` or
    /// `<&BTreeMap<K, V, A> as IntoIterator>::into_iter(&self) -> btree_map::Iter<'_, K, V>`.
    BTreeMapIter,
    /// `<btree_map::Iter<'_, K, V> as Iterator>::next(&mut self) -> Option<(&K, &V)>`.
    BTreeMapIterNext,
    /// `<btree_map::Iter<'_, K, V> as DoubleEndedIterator>::next_back(&mut self) -> Option<(&K, &V)>`.
    BTreeMapIterNextBack,
    /// `<btree_map::Iter<'_, K, V> as Iterator>::size_hint(&self) -> (usize, Option<usize>)`.
    BTreeMapIterSizeHint,
    /// `<btree_map::Iter<'_, K, V> as ExactSizeIterator>::len(&self) -> usize`.
    BTreeMapIterLen,
    /// `<btree_map::Iter<'_, K, V> as Clone>::clone(&self) -> btree_map::Iter<'_, K, V>`.
    BTreeMapIterClone,
    /// `<btree_map::Iter<'_, K, V> as Default>::default() -> btree_map::Iter<'_, K, V>`.
    BTreeMapIterDefault,
    /// `BTreeMap::keys(&self) -> btree_map::Keys<'_, K, V>`.
    BTreeMapKeys,
    /// `<btree_map::Keys<'_, K, V> as Iterator>::next(&mut self) -> Option<&K>`.
    BTreeMapKeysNext,
    /// `<btree_map::Keys<'_, K, V> as DoubleEndedIterator>::next_back(&mut self) -> Option<&K>`.
    BTreeMapKeysNextBack,
    /// `<btree_map::Keys<'_, K, V> as Iterator>::size_hint(&self) -> (usize, Option<usize>)`.
    BTreeMapKeysSizeHint,
    /// `<btree_map::Keys<'_, K, V> as ExactSizeIterator>::len(&self) -> usize`.
    BTreeMapKeysLen,
    /// `<btree_map::Keys<'_, K, V> as Clone>::clone(&self) -> btree_map::Keys<'_, K, V>`.
    BTreeMapKeysClone,
    /// `<btree_map::Keys<'_, K, V> as Default>::default() -> btree_map::Keys<'_, K, V>`.
    BTreeMapKeysDefault,
    /// `BTreeMap::values(&self) -> btree_map::Values<'_, K, V>`.
    BTreeMapValues,
    /// `<btree_map::Values<'_, K, V> as Iterator>::next(&mut self) -> Option<&V>`.
    BTreeMapValuesNext,
    /// `<btree_map::Values<'_, K, V> as DoubleEndedIterator>::next_back(&mut self) -> Option<&V>`.
    BTreeMapValuesNextBack,
    /// `<btree_map::Values<'_, K, V> as Iterator>::size_hint(&self) -> (usize, Option<usize>)`.
    BTreeMapValuesSizeHint,
    /// `<btree_map::Values<'_, K, V> as ExactSizeIterator>::len(&self) -> usize`.
    BTreeMapValuesLen,
    /// `<btree_map::Values<'_, K, V> as Clone>::clone(&self) -> btree_map::Values<'_, K, V>`.
    BTreeMapValuesClone,
    /// `<btree_map::Values<'_, K, V> as Default>::default() -> btree_map::Values<'_, K, V>`.
    BTreeMapValuesDefault,
    /// `<BTreeMap<K, V, A> as IntoIterator>::into_iter(self) -> btree_map::IntoIter<K, V, A>`.
    BTreeMapIntoIter,
    /// `<btree_map::IntoIter<K, V, A> as Iterator>::next(&mut self) -> Option<(K, V)>`.
    BTreeMapIntoIterNext,
    /// `<btree_map::IntoIter<K, V, A> as DoubleEndedIterator>::next_back(&mut self) -> Option<(K, V)>`.
    BTreeMapIntoIterNextBack,
    /// `<btree_map::IntoIter<K, V, A> as Iterator>::size_hint(&self) -> (usize, Option<usize>)`.
    BTreeMapIntoIterSizeHint,
    /// `<btree_map::IntoIter<K, V, A> as ExactSizeIterator>::len(&self) -> usize`.
    BTreeMapIntoIterLen,
    /// `<btree_map::IntoIter<K, V, A> as Drop>::drop(&mut self)`.
    BTreeMapIntoIterDrop,
    /// `<btree_map::IntoIter<K, V, A> as Default>::default() -> btree_map::IntoIter<K, V, A>`.
    BTreeMapIntoIterDefault,
    /// `<BTreeMap<K, V, A> as Clone>::clone(&self) -> BTreeMap<K, V, A>`.
    BTreeMapClone,
    /// `core::intrinsics::type_id_eq(a: TypeId, b: TypeId) -> bool`.
    TypeIdEq,
    /// `<core::any::TypeId as core::cmp::PartialEq>::eq(&self, &other) -> bool`.
    TypeIdPartialEq,
    /// `<core::any::TypeId as core::cmp::PartialEq>::ne(&self, &other) -> bool`.
    TypeIdPartialNe,
    /// `Rc::new(val) -> Rc<T, Global>` or `Arc::new(val) -> Arc<T, Global>`.
    RcNew,
    /// `<Rc<T, Global> as Clone>::clone` or `<Arc<T, Global> as Clone>::clone`.
    RcClone,
    /// `<Rc<T, Global> as Deref>::deref` / `AsRef::as_ref` / `Borrow::borrow` (and `Arc` equivalents).
    RcDeref,
    /// `<Rc<T, Global> as Drop>::drop` or `<Arc<T, Global> as Drop>::drop`.
    RcDrop,
    /// `RefCell::new(val) -> RefCell<T>`.
    RefCellNew,
    /// `RefCell::borrow(&self) -> Ref<'_, T>`.
    RefCellBorrow,
    /// `RefCell::borrow_mut(&self) -> RefMut<'_, T>`.
    RefCellBorrowMut,
    /// `RefCell::into_inner(self) -> T`.
    RefCellIntoInner,
    /// `RefCell::get_mut(&mut self) -> &mut T`.
    RefCellGetMut,
    /// `RefCell::replace(&self, t: T) -> T`.
    RefCellReplace,
    /// `<Ref<'_, T> as Deref>::deref(&self) -> &T`.
    RefCellRefDeref,
    /// `<RefMut<'_, T> as Deref>::deref(&self) -> &T`.
    RefCellRefMutDeref,
    /// `<RefMut<'_, T> as DerefMut>::deref_mut(&mut self) -> &mut T`.
    RefCellRefMutDerefMut,
    /// `alloc::string::String::from_utf16(v: &[u16]) -> Result<String, FromUtf16Error>`.
    StrFromUtf16,
    /// `core::str::<impl str>::encode_utf16(&self) -> core::str::EncodeUtf16<'_>`.
    StrEncodeUtf16,
    /// `<core::str::EncodeUtf16<'_> as Iterator>::next(&mut self) -> Option<u16>`.
    EncodeUtf16Next,
    /// `<core::str::EncodeUtf16<'_> as Iterator>::size_hint(&self) -> (usize, Option<usize>)`.
    EncodeUtf16SizeHint,
    /// `<core::str::EncodeUtf16<'_> as Iterator>::count(self) -> usize`.
    EncodeUtf16Count,
    /// `<alloc::vec::Vec<u16> as FromIterator<u16>>::from_iter(iter: EncodeUtf16<'_>) -> Vec<u16>`.
    VecFromEncodeUtf16,
    /// `<alloc::vec::Vec<u16> as Extend<u16>>::extend(&mut self, iter: EncodeUtf16<'_>)`.
    VecExtendEncodeUtf16,
    /// `Mutex::new(val) -> Mutex<T>`.
    MutexNew,
    /// `Mutex::lock(&self) -> LockResult<MutexGuard<'_, T>>`.
    MutexLock,
    /// `Mutex::try_lock(&self) -> TryLockResult<MutexGuard<'_, T>>`.
    MutexTryLock,
    /// `Mutex::into_inner(self) -> LockResult<T>`.
    MutexIntoInner,
    /// `Mutex::get_mut(&mut self) -> LockResult<&mut T>`.
    MutexGetMut,
    /// `Mutex::is_poisoned(&self) -> bool`.
    MutexIsPoisoned,
    /// `Mutex::clear_poison(&self)`.
    MutexClearPoison,
    /// `<MutexGuard<'_, T> as Deref>::deref(&self) -> &T`.
    MutexGuardDeref,
    /// `<MutexGuard<'_, T> as DerefMut>::deref_mut(&mut self) -> &mut T`.
    MutexGuardDerefMut,
    /// `RwLock::new(val) -> RwLock<T>`.
    RwLockNew,
    /// `RwLock::read(&self) -> LockResult<RwLockReadGuard<'_, T>>`.
    RwLockRead,
    /// `RwLock::try_read(&self) -> TryLockResult<RwLockReadGuard<'_, T>>`.
    RwLockTryRead,
    /// `RwLock::write(&self) -> LockResult<RwLockWriteGuard<'_, T>>`.
    RwLockWrite,
    /// `RwLock::try_write(&self) -> TryLockResult<RwLockWriteGuard<'_, T>>`.
    RwLockTryWrite,
    /// `RwLock::into_inner(self) -> LockResult<T>`.
    RwLockIntoInner,
    /// `RwLock::get_mut(&mut self) -> LockResult<&mut T>`.
    RwLockGetMut,
    /// `RwLock::is_poisoned(&self) -> bool`.
    RwLockIsPoisoned,
    /// `RwLock::clear_poison(&self)`.
    RwLockClearPoison,
    /// `<RwLockReadGuard<'_, T> as Deref>::deref(&self) -> &T`.
    RwLockReadGuardDeref,
    /// `<RwLockWriteGuard<'_, T> as Deref>::deref(&self) -> &T`.
    RwLockWriteGuardDeref,
    /// `<RwLockWriteGuard<'_, T> as DerefMut>::deref_mut(&mut self) -> &mut T`.
    RwLockWriteGuardDerefMut,
    /// `alloc::string::String::from_utf16_lossy(v: &[u16]) -> String`.
    StrFromUtf16Lossy,
    /// `core::str::<impl str>::eq_ignore_ascii_case(&self, other: &str) -> bool`.
    StrEqIgnoreAsciiCase,
    /// `core::str::<impl str>::trim_ascii(&self) -> &str`.
    StrTrimAscii,
    /// `core::str::<impl str>::trim_ascii_start(&self) -> &str`.
    StrTrimAsciiStart,
    /// `core::str::<impl str>::trim_ascii_end(&self) -> &str`.
    StrTrimAsciiEnd,
    /// `alloc::str::<impl str>::replace(&self, from: &str | char, to: &str) -> String`.
    StrReplace,
    /// `alloc::str::<impl str>::replacen(&self, from: &str | char, to: &str, count: usize) -> String`.
    StrReplacen,
    /// `core::str::<impl str>::split_once(&self, pat: &str | char) -> Option<(&str, &str)>`.
    StrSplitOnce,
    /// `core::str::<impl str>::rsplit_once(&self, pat: &str | char) -> Option<(&str, &str)>`.
    StrRsplitOnce,
    /// `core::str::<impl str>::chars(&self) -> core::str::Chars<'_>`.
    StrChars,
    /// `<core::str::Chars<'_> as Iterator>::next(&mut self) -> Option<char>`.
    CharsNext,
    /// `<core::str::Chars<'_> as DoubleEndedIterator>::next_back(&mut self) -> Option<char>`.
    CharsNextBack,
    /// `<core::str::Chars<'_> as Iterator>::count(self) -> usize`.
    CharsCount,
    /// `core::str::Chars<'_>::as_str(&self) -> &str`.
    CharsAsStr,
    /// `<core::str::Chars<'_> as Iterator>::size_hint(&self) -> (usize, Option<usize>)`.
    CharsSizeHint,
    /// `core::slice::<impl [u8]>::contains(&self, x: &u8) -> bool`.
    SliceContainsU8,
    /// `core::slice::<impl [u8]>::starts_with(&self, needle: &[u8]) -> bool`.
    SliceStartsWithU8,
    /// `core::slice::<impl [u8]>::ends_with(&self, needle: &[u8]) -> bool`.
    SliceEndsWithU8,
    /// `<Rc<[T], Global> as From<Vec<T, Global>>>::from` (and `Arc` equivalent).
    RcFromVec,
    /// `Rc::copy_from_slice(&[T]) -> Rc<[T]>` (and `Arc` equivalent, `T: TrivialClone`).
    RcFromSliceCopy,
    /// `<Rc<T, Global> as From<Box<T, Global>>>::from` (and `Arc` equivalent; sized, `[U]`, or `str`).
    RcFromBox,
    /// `<Rc<str> as From<&str>>::from` (and `Arc` equivalent).
    RcFromStr,
    /// `<Rc<str> as From<String>>::from` (and `Arc` equivalent).
    RcFromString,
    /// Internal `mires_rc_same_alloc` / `mires_arc_same_alloc` reflexive equality fast-path seam.
    RcSameAlloc,
    /// `alloc::string::String::pop(&mut self) -> Option<char>`.
    NativeStrPop,
    /// `core::slice::<impl [T]>::reverse(&mut self)`.
    SliceReverse,
    /// `core::slice::<impl [u16]>::starts_with(&self, needle: &[u16]) -> bool`.
    SliceStartsWithU16,
    /// `core::slice::<impl [u16]>::ends_with(&self, needle: &[u16]) -> bool`.
    SliceEndsWithU16,
    /// `<[u16] as core::cmp::PartialEq<[u16]>>::eq(&self, other: &[u16]) -> bool`.
    SliceEqU16,
    /// `<[u16] as core::cmp::Ord>::cmp(&self, other: &[u16]) -> core::cmp::Ordering`.
    SliceCmpU16,
    /// `<alloc::vec::Vec<u16, Global> as core::iter::Extend<u16>>::extend(&mut self, other: Vec<u16, Global>)`.
    VecExtendFromVec,
    /// `std::panicking::has_custom_hook`.
    PanicHasCustomHook,
    /// `std::panicking::{set_hook, update_hook}`.
    PanicHookInstall,
    /// `core::slice::reverse::revswap`.
    SliceRevSwap,
    /// `core::slice::<impl [T]>::{align_to, align_to_mut}`.
    SliceAlignTo,
    /// `core::slice::cmp` primitive slice compare/cmp.
    SliceCmp,
    /// `core::ptr::swap_nonoverlapping`.
    PtrSwapNonOverlapping,
    /// `<T as core::cmp::PartialOrd>::lt` in `core`.
    PartialOrdLt,
    /// `core::iter::adapters::zip::Zip::new`.
    ZipNew,
    /// `alloc::rc::Rc::ptr_eq` / `alloc::sync::Arc::ptr_eq` (`mires_rc_ptr_eq` / `mires_arc_ptr_eq`).
    RcPtrEq,
    /// `alloc::rc::Rc::strong_count` / `alloc::sync::Arc::strong_count` (Global allocator).
    RcStrongCount,
    /// `alloc::rc::Rc::get_mut` / `alloc::sync::Arc::get_mut` (Global allocator, sized `T`).
    RcGetMut,
    /// `alloc::rc::Rc::make_mut` / `alloc::sync::Arc::make_mut` (Global allocator, sized `T`).
    RcMakeMut,
    /// `alloc::rc::Rc::try_unwrap` / `alloc::sync::Arc::try_unwrap` (Global allocator, sized `T`).
    RcTryUnwrap,
    /// `alloc::vec::Vec::insert`.
    VecInsert,
    /// `alloc::vec::Vec::split_off`.
    VecSplitOff,
    /// `core::cell::Cell::swap`.
    CellSwap,
    /// `alloc::vec::Vec::append`.
    VecAppend,
    /// `core::slice::<impl [T]>::copy_from_slice`.
    SliceCopyFromSlice,
    /// `<Global | &Global as alloc::alloc::ManagedDealloc>::deallocate_managed`.
    ManagedDealloc,
    /// `core::ptr::drop_in_place` (`LangItem::DropInPlace`) call site.
    DropInPlace,
    /// rustc empty allocator-shim stability marker (`NO_ALLOC_SHIM_IS_UNSTABLE`).
    NoAllocShimMarker,
    /// `alloc::rc::mires_rc_new<T>` / `alloc::sync::mires_arc_new<T>`.
    NativeRcNew,
    /// `alloc::rc::mires_rc_clone<T>` / `alloc::sync::mires_arc_clone<T>`.
    NativeRcClone,
    /// `alloc::rc::mires_rc_deref<T>` / `alloc::sync::mires_arc_deref<T>`.
    NativeRcDeref,
    /// `alloc::rc::mires_rc_drop<T>` / `alloc::sync::mires_arc_drop<T>`.
    NativeRcDrop,
    /// `alloc::rc::mires_rc_strong_count<T>` / `alloc::sync::mires_arc_strong_count<T>`.
    NativeRcStrongCount,
    /// `alloc::rc::mires_rc_weak_count<T>` / `alloc::sync::mires_arc_weak_count<T>`.
    NativeRcWeakCount,
    /// `alloc::rc::mires_rc_downgrade<T>` / `alloc::sync::mires_arc_downgrade<T>`.
    NativeRcDowngrade,
    /// `alloc::rc::mires_rc_get_mut_unchecked<T>` / `alloc::sync::mires_arc_get_mut_unchecked<T>`.
    NativeRcGetMutUnchecked,
    /// `alloc::rc::mires_rc_is_unique<T>` / `alloc::sync::mires_arc_is_unique<T>`.
    NativeRcIsUnique,
    /// `alloc::rc::mires_rc_detach_weak<T>` / `alloc::sync::mires_arc_detach_weak<T>`.
    NativeRcDetachWeak,
    /// `alloc::rc::mires_rc_try_take<T>` / `alloc::sync::mires_arc_try_take<T>`.
    NativeRcTryTake,
    /// `alloc::rc::mires_rc_from_vec<T>` / `alloc::sync::mires_arc_from_vec<T>`.
    NativeRcFromVec,
    /// `alloc::rc::mires_rc_from_slice_copy<T>` / `alloc::sync::mires_arc_from_slice_copy<T>`.
    NativeRcFromSliceCopy,
    /// `alloc::rc::mires_rc_from_str` / `alloc::sync::mires_arc_from_str`.
    NativeRcFromStr,
    /// `alloc::rc::mires_rc_from_string` / `alloc::sync::mires_arc_from_string`.
    NativeRcFromString,
    /// `alloc::rc::mires_rc_as_ptr<T>` / `alloc::sync::mires_arc_as_ptr<T>`.
    NativeRcAsPtr,
    /// `alloc::rc::mires_rc_into_raw<T>` / `alloc::sync::mires_arc_into_raw<T>`.
    NativeRcIntoRaw,
    /// `alloc::rc::mires_rc_from_raw<T>` / `alloc::sync::mires_arc_from_raw<T>`.
    NativeRcFromRaw,
    /// `alloc::rc::mires_rc_inc_strong<T>` / `alloc::sync::mires_arc_inc_strong<T>`.
    NativeRcIncStrong,
    /// `alloc::rc::mires_rc_dec_strong<T>` / `alloc::sync::mires_arc_dec_strong<T>`.
    NativeRcDecStrong,
    /// `alloc::rc::mires_rc_new_cyclic_alloc<T>` / `alloc::sync::mires_arc_new_cyclic_alloc<T>`.
    NativeRcNewCyclicAlloc,
    /// `alloc::rc::mires_rc_new_cyclic_init<T>` / `alloc::sync::mires_arc_new_cyclic_init<T>`.
    NativeRcNewCyclicInit,
    /// `alloc::rc::mires_rc_downcast_unchecked<T>` / `alloc::sync::mires_arc_downcast_unchecked<T>`.
    NativeRcDowncastUnchecked,
    /// `alloc::rc::mires_weak_new<T>` / `alloc::sync::mires_arc_weak_new<T>`.
    NativeWeakNew,
    /// `alloc::rc::mires_weak_clone<T>` / `alloc::sync::mires_arc_weak_clone<T>`.
    NativeWeakClone,
    /// `alloc::rc::mires_weak_drop<T>` / `alloc::sync::mires_arc_weak_drop<T>`.
    NativeWeakDrop,
    /// `alloc::rc::mires_weak_upgrade<T>` / `alloc::sync::mires_arc_weak_upgrade<T>`.
    NativeWeakUpgrade,
    /// `alloc::rc::mires_weak_strong_count<T>` / `alloc::sync::mires_arc_weak_strong_count<T>`.
    NativeWeakStrongCount,
    /// `alloc::rc::mires_weak_weak_count<T>` / `alloc::sync::mires_arc_weak_weak_count<T>`.
    NativeWeakWeakCount,
    /// `alloc::rc::mires_weak_ptr_eq<T>` / `alloc::sync::mires_arc_weak_ptr_eq<T>`.
    NativeWeakPtrEq,
    /// `alloc::rc::mires_weak_as_ptr<T>` / `alloc::sync::mires_arc_weak_as_ptr<T>`.
    NativeWeakAsPtr,
    /// `alloc::rc::mires_weak_into_raw<T>` / `alloc::sync::mires_arc_weak_into_raw<T>`.
    NativeWeakIntoRaw,
    /// `alloc::rc::mires_weak_from_raw<T>` / `alloc::sync::mires_arc_weak_from_raw<T>`.
    NativeWeakFromRaw,
}

/// Intrinsics lowered natively by `mires-link` in every profile without ever calling their
/// libcore MIR fallback body. Shared between `backend/` (to omit dead fallback references from
/// object dependency edges) and `mires-link/` reachability analyses.
pub fn intrinsic_never_uses_fallback(name: &str) -> bool {
    matches!(
        name,
        "typed_swap_nonoverlapping"
            | "read_via_copy"
            | "volatile_load"
            | "unaligned_volatile_load"
            | "write_via_move"
            | "volatile_store"
            | "unaligned_volatile_store"
            | "nontemporal_store"
            | "copy"
            | "copy_nonoverlapping"
            | "volatile_copy_memory"
            | "volatile_copy_nonoverlapping_memory"
            | "write_bytes"
            | "volatile_set_memory"
            | "compare_bytes"
            | "raw_eq"
            | "offset"
            | "arith_offset"
            | "ptr_offset_from"
            | "ptr_offset_from_unsigned"
            | "ptr_metadata"
            | "aggregate_raw_ptr"
            | "slice_get_unchecked"
            | "transmute"
            | "transmute_unchecked"
    )
}

impl StandardOperation {
    /// Returns every registered [`StandardOperation`] variant in canonical wire-tag order.
    pub fn iter_all() -> impl Iterator<Item = Self> {
        (0u32..).map_while(|tag| {
            let mut buf = [0u8; 5];
            let encoded = postcard::to_slice(&tag, &mut buf).ok()?;
            postcard::from_bytes::<Self>(encoded).ok()
        })
    }

    /// Whether this is one of the typed-heap `Global` allocation/deallocation hooks.
    pub fn is_typed_heap(self) -> bool {
        matches!(
            self,
            Self::TypedAlloc
                | Self::TypedRealloc
                | Self::TypedDealloc
                | Self::BoxNew
                | Self::TypedDeallocRaw
                | Self::RcAllocSlice
                | Self::ArcAllocSlice
        )
    }

    /// Whether this is one of the native `{ s, cap }` `String` hooks.
    pub fn is_native_string(self) -> bool {
        matches!(
            self,
            Self::NativeStrNew
                | Self::NativeStrWithCapacity
                | Self::NativeStrFromStr
                | Self::NativeStrAsStr
                | Self::NativeStrLen
                | Self::NativeStrCapacity
                | Self::NativeStrPushStr
                | Self::NativeStrPush
                | Self::NativeStrClear
                | Self::NativeStrTruncate
                | Self::NativeStrReserve
                | Self::NativeStrShrinkTo
                | Self::NativeStrFromVec
                | Self::NativeStrIntoBytes
                | Self::NativeStrReplaceSlice
                | Self::NativeStrExtendWithin
                | Self::NativeStrCloneFrom
                | Self::NativeStrToAsciiLowercase
                | Self::NativeStrToAsciiUppercase
                | Self::NativeStrRepeat
                | Self::NativeStrPop
        )
    }

    /// Whether this is one of the universal flat `Vec<T, Global>` hooks.
    pub fn is_native_vec(self) -> bool {
        matches!(
            self,
            Self::NativeVecNew
                | Self::NativeVecWithCapacity
                | Self::NativeVecFromElemZeroed
                | Self::NativeVecFromArray
                | Self::NativeVecFromRawParts
                | Self::NativeVecCapacity
                | Self::NativeVecAsPtr
                | Self::NativeVecAsMutPtr
                | Self::NativeVecAsSlice
                | Self::NativeVecAsMutSlice
                | Self::NativeVecReserve
                | Self::NativeVecReserveExact
                | Self::NativeVecTryReserve
                | Self::NativeVecTryReserveExact
                | Self::NativeVecShrinkTo
                | Self::NativeVecTryShrinkTo
                | Self::NativeVecGrowOne
                | Self::NativeVecPush
                | Self::NativeVecPushMut
                | Self::NativeVecPop
                | Self::NativeVecIntoBoxedSlice
        )
    }

    /// Whether this is one of the native `Rc<T, Global>` / `Arc<T, Global>` hooks.
    #[must_use]
    pub const fn is_native_rc(self) -> bool {
        matches!(
            self,
            Self::NativeRcNew
                | Self::NativeRcClone
                | Self::NativeRcDeref
                | Self::NativeRcDrop
                | Self::NativeRcStrongCount
                | Self::NativeRcWeakCount
                | Self::NativeRcDowngrade
                | Self::NativeRcGetMutUnchecked
                | Self::NativeRcIsUnique
                | Self::NativeRcDetachWeak
                | Self::NativeRcTryTake
                | Self::NativeRcFromVec
                | Self::NativeRcFromSliceCopy
                | Self::NativeRcFromStr
                | Self::NativeRcFromString
                | Self::NativeRcAsPtr
                | Self::NativeRcIntoRaw
                | Self::NativeRcFromRaw
                | Self::NativeRcIncStrong
                | Self::NativeRcDecStrong
                | Self::NativeRcNewCyclicAlloc
                | Self::NativeRcNewCyclicInit
                | Self::NativeRcDowncastUnchecked
        )
    }

    /// Whether this is one of the native `rc::Weak<T, Global>` / `sync::Weak<T, Global>` hooks.
    #[must_use]
    pub const fn is_native_weak(self) -> bool {
        matches!(
            self,
            Self::NativeWeakNew
                | Self::NativeWeakClone
                | Self::NativeWeakDrop
                | Self::NativeWeakUpgrade
                | Self::NativeWeakStrongCount
                | Self::NativeWeakWeakCount
                | Self::NativeWeakPtrEq
                | Self::NativeWeakAsPtr
                | Self::NativeWeakIntoRaw
                | Self::NativeWeakFromRaw
        )
    }

    /// Whether this is either a native `Rc`/`Arc` hook or a native `Weak` hook.
    #[must_use]
    pub const fn is_native_rc_or_weak(self) -> bool {
        self.is_native_rc() || self.is_native_weak()
    }

    /// Whether this is one of the `core::str` host-delegated comparison/search hooks.
    pub fn is_fast_str_op(self) -> bool {
        matches!(
            self,
            Self::BstrEq
                | Self::BstrCmp
                | Self::BstrStartsWith
                | Self::BstrEndsWith
                | Self::BstrContains
                | Self::BstrFindChar
                | Self::BstrRfindChar
                | Self::BstrFindStr
                | Self::BstrRfindStr
        )
    }

    /// Whether this is one of the `str` call-site identities (with `<[u8]>::is_ascii`).
    pub fn is_str(self) -> bool {
        matches!(
            self,
            Self::StrLen
                | Self::StrIsCharBoundary
                | Self::StrStartsWith
                | Self::StrEndsWith
                | Self::StrFind
                | Self::StrRFind
                | Self::StrContains
                | Self::StrIndex
                | Self::StrEq
                | Self::StrCmp
                | Self::StrStripPrefix
                | Self::StrStripSuffix
                | Self::StrTrim
                | Self::StrTrimStart
                | Self::StrTrimEnd
                | Self::StrGet
                | Self::StrPartialCmp
                | Self::StrIsAscii
                | Self::SliceIsAscii
                | Self::StrByteAt
                | Self::StrSliceUnchecked
                | Self::StrEqIgnoreAsciiCase
                | Self::StrTrimAscii
                | Self::StrTrimAsciiStart
                | Self::StrTrimAsciiEnd
                | Self::StrSplitOnce
                | Self::StrRsplitOnce
                | Self::SliceContainsU8
                | Self::SliceStartsWithU8
                | Self::SliceEndsWithU8
        )
    }

    /// Whether this is a direct `BTreeMap<K, V, A>` method/constructor/drop/clone operation.
    pub fn is_btree_map_direct_op(self) -> bool {
        matches!(
            self,
            Self::BTreeMapNew
                | Self::BTreeMapLen
                | Self::BTreeMapIsEmpty
                | Self::BTreeMapClear
                | Self::BTreeMapContainsKey
                | Self::BTreeMapGet
                | Self::BTreeMapGetMut
                | Self::BTreeMapInsert
                | Self::BTreeMapRemove
                | Self::BTreeMapDrop
                | Self::BTreeMapIter
                | Self::BTreeMapKeys
                | Self::BTreeMapValues
                | Self::BTreeMapIntoIter
                | Self::BTreeMapClone
        )
    }

    /// Whether this `BTreeMap` operation produces one of the supported iterator types
    /// (`Iter`, `Keys`, `Values`, `IntoIter`).
    pub fn is_btree_map_iter_producer(self) -> bool {
        matches!(
            self,
            Self::BTreeMapIter | Self::BTreeMapKeys | Self::BTreeMapValues | Self::BTreeMapIntoIter
        )
    }

    /// Whether this is a method/constructor/drop on `btree_map::{Iter, Keys, Values, IntoIter}`.
    pub fn is_btree_map_iter_method(self) -> bool {
        matches!(
            self,
            Self::BTreeMapIterNext
                | Self::BTreeMapIterNextBack
                | Self::BTreeMapIterSizeHint
                | Self::BTreeMapIterLen
                | Self::BTreeMapIterClone
                | Self::BTreeMapIterDefault
                | Self::BTreeMapKeysNext
                | Self::BTreeMapKeysNextBack
                | Self::BTreeMapKeysSizeHint
                | Self::BTreeMapKeysLen
                | Self::BTreeMapKeysClone
                | Self::BTreeMapKeysDefault
                | Self::BTreeMapValuesNext
                | Self::BTreeMapValuesNextBack
                | Self::BTreeMapValuesSizeHint
                | Self::BTreeMapValuesLen
                | Self::BTreeMapValuesClone
                | Self::BTreeMapValuesDefault
                | Self::BTreeMapIntoIterNext
                | Self::BTreeMapIntoIterNextBack
                | Self::BTreeMapIntoIterSizeHint
                | Self::BTreeMapIntoIterLen
                | Self::BTreeMapIntoIterDrop
                | Self::BTreeMapIntoIterDefault
        )
    }

    /// Whether this operation belongs to the native `BTreeMap` family (map or iterator).
    pub fn is_btree_map_op(self) -> bool {
        self.is_btree_map_direct_op() || self.is_btree_map_iter_method()
    }

    /// Whether this operation is one of `core`'s `TypeId` equality helpers (`type_id_eq`,
    /// `<TypeId as PartialEq>::eq`, or `<TypeId as PartialEq>::ne`).
    #[must_use]
    pub const fn is_type_id_cmp(self) -> bool {
        matches!(
            self,
            Self::TypeIdEq | Self::TypeIdPartialEq | Self::TypeIdPartialNe
        )
    }
}
