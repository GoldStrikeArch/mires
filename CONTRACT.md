# Compiler interface contract

Use the generated `.d.mts` for a module's public names and types. This contract covers behavior that a signature cannot express, especially aliasing, failure, and when JavaScript can observe a Rust operation. Private representations may differ between builds.

## JavaScript value representation

### Exports

`#[js_export]` converts arguments and results at the JS boundary. The [marshaling rules](mires-link/src/lower/js/export_boundary/classify.rs) distinguish ordinary exports, checked inputs, and JSON codecs. `#[js_export(unchecked)]` skips input validation but keeps conversion. `#[js_export(raw)]` exposes the internal calling convention and bypasses marshaling.

- The target has 32-bit pointers and pointer-sized integers. Ordinary exports use JS numbers for integers up to 32 bits and `BigInt` for wider integers. An ES2018 syntax target can still require a host with `BigInt`. JSON conversion to a number can lose precision.
- Floating-point operations preserve Rust precision, including rounding to `f32`. JS engines can canonicalize NaN payloads and signs. A Rust `char` crosses as one Unicode scalar, which may take two UTF-16 code units.
- `Option<T>` accepts `null` or `undefined` for `None` and returns `undefined` for `None`. JSON codecs use `null`. This boundary mapping cannot distinguish all nested optional states.
- A top-level `Result<T, E>` returns the converted success value or throws a JS `Error`. An existing `Error` keeps its identity. A structured error becomes the new error's `cause`. Async exports report failure by promise rejection.
- Marshaled exports reject `&mut T` in parameters and return values; pass and return owned values instead, or expose a `#[js_export]` class method with an `&mut self` receiver.
- Standard-library `HashMap` and `HashSet` can be returned anywhere (including nested in structs or collections). Standard-library `HashMap`, `BTreeMap`, `HashSet`, and `BTreeSet` (with default type arguments) also cross marshaled inputs (top-level export parameters and React props, including `Option<...>`) and `BTreeMap`/`BTreeSet` return values (including `Option<...>` / `Result<..., E>`) when named directly; use `mires::collections` or `Vec<(K, V)>` / `Vec<T>` for other nested maps and sets.
- String keys such as `__proto__` must survive as own data properties without modifying the prototype. An inherited property must never supply a missing map entry.

### `str` & byte strings

Rust string lengths and offsets count UTF-8 bytes. For example, `"é"` has Rust length two and JS length one. Converting JS text to Rust replaces lone surrogates with U+FFFD. An internal byte string stores one byte per JS code unit and must be decoded before the host treats it as text.

Mutable string views alias their backing bytes. A subslice retains the original allocation and byte offset when Rust observes pointer identity or distance. Caching a conversion must never let a write change an unrelated equal string. See the [string conversions](runtime/shim/06_utf8_bstr.js).

### Byte buffers

A borrowed slice parameter can use a matching JS typed array directly. Keep the buffer live and respect the borrow for the duration of the call, including reentrant callbacks. A returned `Vec<u8>` or `&[u8]` produces an independent `Uint8Array`. JSON codecs emit ordinary arrays.

[`JsUint8Array`](mires/src/typed_array.rs) is a handle to a host view. `from_slice`, `copy_to_slice`, and `to_vec` copy bytes, so subsequent writes do not cross the boundary. `copy_to_slice` requires an exact length match. The [runtime](runtime/shim/09_host_async.js) reads the view's intrinsic length even if an own property shadows it.

## Pointers & memory model

### References, raw pointers & dereference

- Copying a pointer preserves its target. Offsetting one copy must leave the other unchanged. A slot identifies a place in a buffer or object. Evaluate an effectful expression producing that place once, even when both the buffer and offset are needed.
- Overwriting an owned aggregate through a reference must keep existing aliases valid. Moving a reference, raw pointer, or box into a slot replaces the pointer. Swapping two references must leave their referents untouched. The [move tests](scripts/runtime-moves.test.mjs) exercise this distinction.
- A zero-sized value may occupy no storage. Its initializer, destructor, slice length, and pointer alignment still matter. A zero-length memory operation accesses no storage.

### Addresses

Addresses follow target layout. Adjacent elements differ by the element size in bytes. A field address includes its layout offset, even through nested projections. Wide pointer equality also compares metadata, such as a slice length or vtable. An address comparison alone ignores that metadata.

For object-backed allocations the runtime assigns synthetic addresses. Observing an address with strict provenance does not expose the allocation for recovery from an integer. Exposing a live address can enable recovery. Freeing the allocation ends that association, even if another allocation later receives the same number. The [address tests](scripts/runtime-addr.test.mjs) cover this distinction. The [linear heap](runtime/shim/13_world2_heap.js) uses numeric pointers directly.

### Element offsets

Ordinary slot offsets count elements. A scaled byte offset over wider elements supports byte arithmetic but does not by itself make the storage byte-addressable. A projection to a prefix field retains the containing place for a valid reverse cast. Type erasure must preserve the original stride. [Pointer operations](runtime/shim/03_ptr_ops.js) and [record keys](mires-jsast/src/ptr.rs) define these representations.

A slice, a reference to an array window, and supported byte or scalar views share storage with the original allocation. Writes through one are visible through the others. Scalar views use little-endian byte order. An unsized tail retains its length or vtable when projected, including through a shared allocation with a reference-count header.

### Allocation

A fresh [managed heap block](runtime/shim/08_heap.js) can acquire a typed layout. A zeroed allocation must then yield valid zero representations for that layout. Retyping cannot silently discard existing writes. A header-plus-tail reshape requires unwritten storage. When a cast or access has no supported representation, it must fail before returning a fabricated value.

### Aggregates assembled in place

MIR can initialize a tuple, closure, or coroutine one field at a time. Initialization after a move needs fresh storage so it cannot overwrite the value already moved elsewhere. A fieldless variant of a payload-bearing enum must remain distinguishable from uninitialized storage. Internal enum tags need not equal Rust's numeric discriminants.

### Collections

Rust hash collections use Rust key equality. Host-backed [`mires::collections`](mires/src/collections.rs) restrict keys through `MapKey` because JS maps compare objects by identity. An equal, freshly constructed struct would otherwise miss its entry. Host-backed map iteration snapshots keys in insertion order.

## Host calls and callbacks

### Declared JavaScript interfaces (`js_bindings!`)

`js_bindings!` calls pass arguments with host-boundary conversions and return host values without export marshaling (except `&str`, which converts into the internal string representation). Return host-native primitives, `()`, nullable or fallible wrappers per descriptor, or host handle and `#[js_interface]` types; decode owned Rust values (`String`, `Vec<T>`, `Box<T>`, `BTreeMap<String, V>`, and `#[derive(FromJs)]` structs/enums) from `JsValue` with `FromJs`, or decode arbitrary marshaled values with `marshal_from_js`.

Calls and constructors default to the global scope. Member operations normally take the receiver as the first argument. Module or global declarations can select a different root. A call preserves its receiver and argument count, including an explicit `undefined` for an absent optional value. A nullable binding evaluates the operation once and maps either `null` or `undefined` to `None`. A fallible binding captures a thrown value. The [binding descriptor](mires-marker-abi/src/descriptor.rs) defines the permitted combinations.

### Written JavaScript expressions (`js!{}`)

A block contains one JS expression. Only explicit `#{expr}` holes evaluate Rust. Repeated simple paths may share a capture, but `#{next()} + #{next()}` evaluates both calls. The [macro](mires-macro/src/js_block/mod.rs) validates the expression and captures. The [block codec](mires-marker-abi/src/block.rs) carries them across crates.

### Host callbacks

A callback created in a loop captures that iteration's environment even if the host calls it after the loop ends. A once-only callback stays consumed if the call throws. Reentering a mutable callback during a call is an error. [`JsCallback`](mires/src/callback.rs) marshals arguments and results across this boundary.

### Coroutines & executor

The [future driver](runtime/shim/09_host_async.js) polls immediately, coalesces wakes into microtasks, and prevents overlapping polls. On ordinary completion it drops the future before settling the promise. A terminal poll or drop failure must leave no frame available for another poll.

The promise bridge reads `then` once and calls it with the original receiver. A non-thenable settles in a microtask. Rejection or a throw while subscribing reaches the awaiting Rust code as an error.

## Panic & unwind model

Under `panic=unwind`, Rust panics and host throws follow live cleanup edges. Rust destructors run as the exception leaves each frame. [`catch_unwind`](mires-std/src/panicking.rs) can recover an unwinding Rust panic. When a foreign call can throw across live destructors, use an unwind-capable ABI such as `extern "C-unwind"`. The [backend](backend/src/unwind_check.rs) rejects hazards where rustc omitted required cleanup edges.

Under `panic=abort`, panics bypass cleanup. A host exception can propagate back to JavaScript without running Rust destructors. The [unwind tests](scripts/unwind-mode-check.mjs) check both the thrown object's identity and which guards ran.

In either mode, [runtime aborts](runtime/shim/00_core.js) and recognized JS stack overflows bypass Rust cleanup and `catch_unwind`, even though JS can observe a thrown error. Separate runtime instances in the same realm recognize an abort by object identity. An ordinary host `Error` with a matching message still unwinds.

## React SSR

Exported `#[component]` functions work with framework-managed SSR (`react-dom/server` in Next.js, TanStack Start, React Router, or a host server entry) under default `mires-react` features. Calling `mires_react::render_to_string` or `mires_react::render_to_static_markup` directly from Rust (compiled direct-to-HTML SSR with automatic fallback to `react-dom/server` for unsupported hooks such as `use_id`) is opt-in via `mires-react = { ..., features = ["ssr"] }`, keeping client bundles free of SSR runtime code and hooks inlineable.

## ES modules

Minification preserves public exports and imported names. [Chunking](mires-link/src/link/chunks.rs) keeps entry-specific dependencies out of unrelated entries and gives shared definitions a single owner. Entries produced by one split link share Rust statics, thread-local storage, and runtime allocation and pointer identity (independent compilations in the same realm keep separate statics and heaps). Function declarations can participate in import cycles. A cycle that reads an uninitialized binding is a link error.

Mutually referential [statics](mires-link/src/link/statics.rs) need stable identities before their fields are populated. The linker refuses cycles that cannot be initialized safely, including cycles that would invoke a prototype setter. Unsupported operations recorded as deferred diagnostics fail the link when reachable from an entry. A final failure to lower a required item is a link error.
