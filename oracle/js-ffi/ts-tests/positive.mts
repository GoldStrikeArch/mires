// Positive strict TypeScript verification for all generated ffi_core and ffi_chunks `.d.mts`
// declarations, including `--npm` package.json subpath exports and `Disposable` compatibility.

import {
  arrayAndTupleParity,
  asyncAwaitJsPromise,
  asyncCallbackThrowAfterAwait,
  asyncCompute,
  asyncConcurrentWorker,
  asyncPanicAfterAwait,
  asyncVoidOk,
  bigIntArith,
  bigIntsParity,
  boxPrimitivesAndRecord,
  btreemapI32InParity,
  btreemapI32ReturnParity,
  btreemapStrInParity,
  btreemapStrReturnParity,
  btreesetI32Parity,
  btreesetStrParity,
  buildTagBag,
  bumpModuleState,
  bytesSliceParity,
  bytesVecParity,
  checkedDivide,
  checkedJsError,
  checkedStructuredError,
  clearDropLog,
  consumeTrackedBox,
  echoHostHandle,
  echoJsValue,
  evalAndRoundtripExpr,
  floatParity,
  hashmapI32Parity,
  hashmapStrParity,
  hashmapStructParity,
  hashsetI32Parity,
  hashsetStrParity,
  invokeCallbacks,
  jsUint8ArrayTransform,
  Ledger,
  makeMultiplierFn,
  optionalTailEcho,
  processAction,
  rawAddU32,
  resetModuleState,
  roundtripEnvelope,
  roundtripTree,
  roundtripUser,
  runGuardedCallback,
  runTryCallback,
  smallIntsParity,
  stringParity,
  strRefParity,
  takeDropLog,
  transformOpaqueViaCallback,
  triggerGuardedPanic,
  vaultClear,
  vaultGetToken,
  vaultStoreToken,
  vecNestedParity,
} from "./ffi_core/ffi_core.mjs";
import type {
  Address,
  AsyncReport,
  BigInts,
  CallbackSummary,
  ExprTree,
  FloatReport,
  HandleEnvelope,
  Priority,
  SessionHandle,
  SmallInts,
  StringReport,
  TagBag,
  TokenHandle,
  TrackedNode,
  TreeNode,
  UserRecord,
  ValidationError,
  WorkflowAction,
} from "./ffi_core/ffi_core.mjs";

// Verify `--npm` package.json "exports" subpath resolution under `--module nodenext`!
import { alphaEchoNode, alphaPush, alphaReset } from "ffi_chunks/alpha";
import type { ChunkNode, SharedSnapshot } from "ffi_chunks/alpha";
import { betaBump, betaSummary, betaTakeDrops } from "ffi_chunks/beta";
import { ChunkCounter } from "ffi_chunks/counter_widget";
import { rpcFetchSummary } from "ffi_chunks/worker_rpc";

// 1. Structs, Enums, Renaming, Discriminated Union Narrowing, Optionals, Raw
const addr: Address = { streetName: "10 Downing", postalCode: "SW1A", country: "gb" };
const addrNoPost: Address = { streetName: "42 Baker", country: "uk" };
const prio: Priority = "High";
const user: UserRecord = {
  userId: 1,
  displayName: "Ada",
  type: "admin",
  priority: prio,
  homeAddress: addr,
  backupAddress: addrNoPost,
  tags: ["rust", "ts"],
  scoreResult: { TAG: "Ok", _0: 99 },
};
const userOut: UserRecord = roundtripUser(user);

const action: WorkflowAction = {
  TAG: "RenameField",
  oldName: "a",
  newName: "b",
  key: "k",
};
const [nextAction, nextBucket]: [WorkflowAction, number] = processAction(action, 2);
switch (nextAction.TAG) {
  case "Idle":
    break;
  case "TagCode": {
    const _code: number = nextAction._0;
    void _code;
    break;
  }
  case "RenameField": {
    const _k: string = nextAction.key;
    const _optNote: string | undefined = nextAction.note;
    void [_k, _optNote];
    break;
  }
  case "Nested": {
    const _u: UserRecord = nextAction._0;
    void _u;
    break;
  }
}

const divRes: number = checkedDivide(10, 2);
const jsErrRes: string = checkedJsError("ok");
const structErrRes: number = checkedStructuredError(200, "ok");
const opt0: string = optionalTailEcho("x");
const opt1: string = optionalTailEcho("x", 1);
const opt2: string = optionalTailEcho("x", 1, false);
const rawSum: number = rawAddU32(1, 2);

// 2. ES6 Class + Disposable + Async Methods
const ledger = new Ledger("ts", 10);
const ledgerDisposable: Disposable = ledger;
const s0: string = ledger.currentSummary();
const s1: number = ledger.recordEntry("a", 5);
const s2: number = ledger.applyWeights({ k: 3 });
const s3: string = ledger.customLabel();
const s4: number = Ledger.combineTotals(1, 2);
const bannerP: Promise<string> = Ledger.fetchBanner("v1");
const finalStr: string = ledger.intoFinalReport();
ledger.free();
ledgerDisposable[Symbol.dispose]();
const seeded: Ledger = Ledger.fromSeed("seed");
const finishP: Promise<string> = seeded.finishAsync("end");

// 3. Opaque Types (branded + explicit)
declare const tok: TokenHandle;
declare const sess: SessionHandle;
const env: HandleEnvelope = {
  primaryToken: tok,
  secondarySession: sess,
  elementRef: { tag: "div" },
  extraTokens: [tok],
};
const envOut: HandleEnvelope = roundtripEnvelope(env);
const slotIdx: number = vaultStoreToken(tok);
const maybeTok: TokenHandle | undefined = vaultGetToken(slotIdx);
vaultClear();
const echoedUnknown: unknown = echoJsValue({ any: true });

// 4. Callbacks & Unwinding
const mult: (x: number) => number = makeMultiplierFn(3);
const cbSummary: CallbackSummary = invokeCallbacks(
  1,
  () => 2,
  mult,
  (x: number, s: string) => x + s.length,
  [(x: number) => x + 1],
);
const cbSummaryNoHook: CallbackSummary = invokeCallbacks(1, () => 2, mult, undefined, []);
const tok2: TokenHandle = transformOpaqueViaCallback(tok, (t: TokenHandle) => t);
const guardedNum: number = runGuardedCallback((x: number) => x);
const triedNum: number = runTryCallback((x: number) => x, 5);
const panicNum: number = triggerGuardedPanic("x");
clearDropLog();
const drops: string[] = takeDropLog();
resetModuleState();
const stateNum: number = bumpModuleState(1);

// 5. Numeric, String, Collection Parity
const smallIn: SmallInts = { vI8: -1, vU8: 1, vI16: -2, vU16: 2, vI32: -3, vU32: 3, ch: "A" };
const [smallOut, smallDigest]: [SmallInts, string] = smallIntsParity(smallIn);
const bigIn: BigInts = { vI64: -1n, vU64: 1n, vI128: -2n, vU128: 2n };
const [bigOut, bigDigest]: [BigInts, string] = bigIntsParity(bigIn);
const [rI128, rU128, rI64, rU64]: [bigint, bigint, bigint, bigint] = bigIntArith(1n, 2n);
const flt: FloatReport = floatParity(1.5, -0.0);
const str1: StringReport = stringParity("hi");
const str2: StringReport = strRefParity("hi");
const [bVec, bLen, bHash]: [Uint8Array, number, number] = bytesVecParity(new Uint8Array([1, 2, 3]));
const [slLen, slHash]: [number, number] = bytesSliceParity(new Uint8Array([1, 2, 3]));
const [nestedOut, nestedSum]: [number[][], bigint] = vecNestedParity([[1, 2]]);
const [hmStrOut, hmStrKeys, hmStrSum]: [Record<string, number>, string[], bigint] =
  hashmapStrParity({ a: 1 }, "b", 2);
const [hmI32Out, hmI32Pairs]: [Map<number, string>, [number, string][]] = hashmapI32Parity(
  new Map([[1, "a"]]),
);
const hmStructOut: Record<string, ValidationError> = hashmapStructParity({}, "k", 400, "bad");
const [btStrOut, btStrSum]: [[string, number][], bigint] = btreemapStrInParity({ a: 1 });
const btI32Out: [number, string][] = btreemapI32InParity(new Map([[1, "a"]]));
const btStrRetOut: Record<string, number> = btreemapStrReturnParity({ a: 1 }, "b", 2);
const btI32RetOut: Map<number, string> = btreemapI32ReturnParity(new Map([[1, "a"]]));
const u8Out: Uint8Array = jsUint8ArrayTransform(new Uint8Array([1, 2, 3]));
const hostOut: unknown = echoHostHandle({ any: "handle" });
const [arr4Out, tupOut]: [[number, number, number, number], [boolean, string, number]] =
  arrayAndTupleParity([1, 2, 3, 4], [7, "x", true]);

// 6. Async / Promise Boundary
const aComp: Promise<AsyncReport> = asyncCompute(1, "ok");
const aCompFail: Promise<AsyncReport> = asyncCompute(1, "ok", true);
const aVoid: Promise<void> = asyncVoidOk("tag");
const aWait: Promise<number> = asyncAwaitJsPromise("t", Promise.resolve(1));
const aConc: Promise<AsyncReport> = asyncConcurrentWorker(0, Promise.resolve(1), 2);
const aPanic: Promise<number> = asyncPanicAfterAwait("p", Promise.resolve(1));
const aCbThrow: Promise<number> = asyncCallbackThrowAfterAwait(
  "c",
  Promise.resolve(1),
  (x: number) => x,
);

// 7. Multi-Chunk Subpath Exports + Disposable Chunked Class
declare const chunkNode: ChunkNode;
alphaReset();
const snap1: SharedSnapshot = alphaPush("boot", 1);
const [echoNode, cNum]: [ChunkNode, number] = alphaEchoNode(chunkNode);
const bumped: number = betaBump(2);
const snap2: SharedSnapshot = betaSummary();
const chunkDrops: string[] = betaTakeDrops();
const cw = new ChunkCounter("cw", 5);
const cwDisp: Disposable = cw;
const [loc, sh]: [number, number] = cw.stepBoth(1);
const desc: string = cw.describe();
cwDisp[Symbol.dispose]();
cw.free();
const rpcP: Promise<string> = rpcFetchSummary("ts");

// 8. Recursive Box<T> ADTs & transparent unboxing
const expr: ExprTree = {
  TAG: "Let",
  name: "x",
  val: { TAG: "Lit", _0: 5 },
  body: {
    TAG: "Add",
    _0: { TAG: "Neg", _0: { TAG: "Var", _0: "x" } },
    _1: { TAG: "Lit", _0: 1 },
  },
};
const [exprVal, exprOut]: [bigint, ExprTree] = evalAndRoundtripExpr(expr);
const tree: TreeNode = {
  label: "r",
  next: { label: "n", children: [] },
  children: [{ label: "c", children: [] }],
};
const [treeCount, treeOut]: [number, TreeNode] = roundtripTree(tree);
const tracked: TrackedNode = { tag: "a", child: { tag: "b" } };
const trackedCount: number = consumeTrackedBox(tracked);
const [bxN, bxS, bxRec]: [number, string, UserRecord] = boxPrimitivesAndRecord(1, "s", user);

// 9. HashSet<T>, BTreeSet<T>, and nested TagBag
const hsStrOut: Set<string> = hashsetStrParity(new Set(["a"]), "b");
const hsI32Out: Set<number> = hashsetI32Parity(new Set([1, 2]));
const btSetStrOut: Set<string> = btreesetStrParity(new Set(["a"]), "b");
const btSetI32Out: Set<number> = btreesetI32Parity(new Set([1, 2]));
const tagBag: TagBag = buildTagBag("ada", ["rust"]);
const tagBagTags: Set<string> = tagBag.tags;

void [
  userOut,
  exprVal,
  exprOut,
  treeCount,
  treeOut,
  trackedCount,
  bxN,
  bxS,
  bxRec,
  hsStrOut,
  hsI32Out,
  btSetStrOut,
  btSetI32Out,
  tagBagTags,
  nextBucket,
  divRes,
  jsErrRes,
  structErrRes,
  opt0,
  opt1,
  opt2,
  rawSum,
  s0,
  s1,
  s2,
  s3,
  s4,
  bannerP,
  finalStr,
  finishP,
  envOut,
  maybeTok,
  echoedUnknown,
  cbSummary,
  cbSummaryNoHook,
  tok2,
  guardedNum,
  triedNum,
  panicNum,
  drops,
  stateNum,
  smallOut,
  smallDigest,
  bigOut,
  bigDigest,
  rI128,
  rU128,
  rI64,
  rU64,
  flt,
  str1,
  str2,
  bVec,
  bLen,
  bHash,
  slLen,
  slHash,
  nestedOut,
  nestedSum,
  hmStrOut,
  hmStrKeys,
  hmStrSum,
  hmI32Out,
  hmI32Pairs,
  hmStructOut,
  btStrOut,
  btStrSum,
  btI32Out,
  btStrRetOut,
  btI32RetOut,
  u8Out,
  hostOut,
  arr4Out,
  tupOut,
  aComp,
  aCompFail,
  aVoid,
  aWait,
  aConc,
  aPanic,
  aCbThrow,
  snap1,
  echoNode,
  cNum,
  bumped,
  snap2,
  chunkDrops,
  loc,
  sh,
  desc,
  rpcP,
];
