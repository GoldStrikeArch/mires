// Negative strict TypeScript tests (`@ts-expect-error`) verifying that invalid FFI usage,
// wrong renamed field names, forged or swapped opaque handles, wrong BigInt/JsFn types,
// skipped methods, and violated chunk isolation ALL fail compilation under `tsc --strict`.

import {
  arrayAndTupleParity,
  bigIntArith,
  boxPrimitivesAndRecord,
  btreemapI32ReturnParity,
  btreemapStrReturnParity,
  btreesetI32Parity,
  btreesetStrParity,
  evalAndRoundtripExpr,
  hashsetStrParity,
  invokeCallbacks,
  jsUint8ArrayTransform,
  Ledger,
  makeMultiplierFn,
  processAction,
  roundtripUser,
  transformOpaqueViaCallback,
  vaultStoreToken,
} from "./ffi_core/ffi_core.mjs";
import type {
  Address,
  ExprTree,
  SessionHandle,
  TagBag,
  TokenHandle,
  TreeNode,
  UserRecord,
  WorkflowAction,
} from "./ffi_core/ffi_core.mjs";

// 1. Snake_case field names must be rejected when `rename_all = "camelCase"` is active.
const badAddr: Address = {
  // @ts-expect-error street_name was renamed to streetName
  street_name: "10 Downing",
  country: "gb",
};
void badAddr;

const badUser: UserRecord = {
  // @ts-expect-error user_id was renamed to userId
  user_id: 1,
  displayName: "Ada",
  type: "admin",
  priority: "High",
  homeAddress: { streetName: "A", country: "gb" },
  tags: [],
  scoreResult: { TAG: "Ok", _0: 1 },
};
void badUser;

// 2. Explicit `#[js_export(rename = "type")]` must reject original Rust name `accountKind`.
const badRenameField: UserRecord = {
  userId: 1,
  displayName: "Ada",
  // @ts-expect-error account_kind was explicitly renamed to `type`
  accountKind: "admin",
  priority: "High",
  homeAddress: { streetName: "A", country: "gb" },
  tags: [],
  scoreResult: { TAG: "Ok", _0: 1 },
};
void badRenameField;

// 3. Invalid enum variant tag & fieldless enum literal & renamed enum struct field.
const badPrioUser: UserRecord = {
  userId: 1,
  displayName: "Ada",
  type: "admin",
  // @ts-expect-error "Urgent" is not a valid Priority variant
  priority: "Urgent",
  homeAddress: { streetName: "A", country: "gb" },
  tags: [],
  scoreResult: { TAG: "Ok", _0: 1 },
};
void roundtripUser(badPrioUser);

// @ts-expect-error "UnknownTag" is not a valid WorkflowAction TAG
const badActionTag: WorkflowAction = { TAG: "UnknownTag" };
void processAction(badActionTag, 2);

const badActionField: WorkflowAction = {
  TAG: "RenameField",
  oldName: "a",
  newName: "b",
  // @ts-expect-error field_key was renamed to `key`
  fieldKey: "k",
};
void badActionField;

// 4. Branded #[js_opaque] handles cannot be forged or swapped!
// @ts-expect-error plain object cannot forge branded TokenHandle
vaultStoreToken({});
// @ts-expect-error raw number cannot forge branded TokenHandle
vaultStoreToken(123);

declare const session: SessionHandle;
declare const token: TokenHandle;
// @ts-expect-error SessionHandle is not assignable to TokenHandle
vaultStoreToken(session);
// @ts-expect-error callback returning SessionHandle cannot satisfy TokenHandle callback
transformOpaqueViaCallback(token, () => session);

// 5. BigInt types must reject plain `number`.
// @ts-expect-error i128/u128 require bigint, not number
bigIntArith(1, 2);

// 6. Wrong JsFn callback signatures must fail.
const mult = makeMultiplierFn(2);
// @ts-expect-error JsFn<(i32,), i32> expects number, not string
mult("bad");
// @ts-expect-error zero_arg callback must return number, not string
invokeCallbacks(1, () => "not-a-number", mult, undefined, []);

// 7. Skipped & non-camelCase class methods must not exist on Ledger.
const ledger = new Ledger("neg", 0);
// @ts-expect-error internalSecret was omitted with #[js_export(skip)]
ledger.internalSecret();
// @ts-expect-error internal_secret was omitted with #[js_export(skip)]
ledger.internal_secret();
// @ts-expect-error snake_case record_entry was renamed to camelCase recordEntry
ledger.record_entry("x", 1);

// 8. Multi-chunk isolation & hidden internal `./shared` subpath.
// @ts-expect-error betaBump is exported by ffi_chunks/beta, NOT ffi_chunks/alpha
import { betaBump as _wrongAlphaImport } from "ffi_chunks/alpha";
// @ts-expect-error alphaPush is exported by ffi_chunks/alpha, NOT ffi_chunks/beta
import { alphaPush as _wrongBetaImport } from "ffi_chunks/beta";
// @ts-expect-error ./shared is an internal chunk and must NOT be exposed in package.json exports
import * as _forbiddenShared from "ffi_chunks/shared";

// 9. Exact .d.mts types for JsUint8Array, fixed arrays [i32; 4], and BTreeMap returns.
// @ts-expect-error JsUint8Array requires Uint8Array, not number
jsUint8ArrayTransform(42);
// @ts-expect-error [i32; 4] requires a 4-tuple, not a 3-tuple
arrayAndTupleParity([1, 2, 3], [1, "x", true]);
// @ts-expect-error BTreeMap<String, i32> returns Record<string, number>, not Map
const _wrongBtreeStr: Map<string, number> = btreemapStrReturnParity({ a: 1 }, "b", 2);
// @ts-expect-error BTreeMap<i32, String> returns Map<number, string>, not Record
const _wrongBtreeI32: Record<string, string> = btreemapI32ReturnParity(new Map([[1, "a"]]));

// 10. Recursive Box<T> ADTs & transparent unboxing type errors.
// @ts-expect-error ExprTree Add variant requires _1: ExprTree, not string
const _badExpr: ExprTree = { TAG: "Add", _0: { TAG: "Lit", _0: 1 }, _1: "not-an-expr" };
void evalAndRoundtripExpr(_badExpr);

const _badTree: TreeNode = {
  label: "r",
  // @ts-expect-error TreeNode.next expects TreeNode | undefined, not number
  next: 42,
  children: [],
};
void _badTree;

// @ts-expect-error Box<i32> unboxes to number, not string
boxPrimitivesAndRecord("not-a-number", "s", {} as UserRecord);

// 11. HashSet<T> & BTreeSet<T> enforce Set<T> (rejecting Array, Map, and wrong element types).
// @ts-expect-error HashSet<String> requires Set<string>, not string[]
hashsetStrParity(["a", "b"], "c");
// @ts-expect-error BTreeSet<String> requires Set<string>, not Map<string, number>
btreesetStrParity(new Map([["a", 1]]), "b");
// @ts-expect-error BTreeSet<i32> requires Set<number>, not Set<string>
btreesetI32Parity(new Set(["not-a-number"]));
// @ts-expect-error TagBag.tags is Set<string>, not string[]
const _badBag: TagBag = { owner: "ada", tags: ["rust"] };

void [
  _wrongAlphaImport,
  _wrongBetaImport,
  _forbiddenShared,
  _wrongBtreeStr,
  _wrongBtreeI32,
  _badBag,
];
