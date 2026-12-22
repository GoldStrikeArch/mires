use std::io::Write;
use std::process::{Command, Stdio};

use mires_jsast::jsast;
use mires_runtime::rt_helper::ShimHelper;

use super::super::super::shim_call;
use super::simplify_addr_zero_eq;

fn run_node(tag: &str, script: &str) {
    let mut child = Command::new("node")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("node executable must be available");
    child
        .stdin
        .take()
        .expect("stdin piped")
        .write_all(script.as_bytes())
        .expect("failed to write JS test script to node stdin");
    let out = child
        .wait_with_output()
        .expect("node process must complete");
    assert!(
        out.status.success(),
        "node `{tag}` failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
}

#[test]
fn unmintable_high_addr_short_circuits_live_objects_without_rt_calls() {
    let addr_u32 = jsast::u32_wrap(shim_call(
        ShimHelper::Addr,
        vec![jsast::id("p"), jsast::num(1.0)],
    ));
    let eq_max = simplify_addr_zero_eq(&addr_u32, &jsast::num(f64::from(u32::MAX)))
        .expect("usize::MAX must simplify");
    let eq_max_js = jsast::expr_to_string(&eq_max);
    assert!(
        eq_max_js.contains("__rt.ptr_align_mask(p, 1, 15) === 15"),
        "fallback mask check must remain present for slow-path pointers: {eq_max_js}"
    );
    assert!(
        !eq_max_js.contains("Array.isArray") && !eq_max_js.contains("ArrayBuffer.isView"),
        "live plain-object slots must fast-path without Array.isArray/ArrayBuffer.isView: {eq_max_js}"
    );

    let eq_high_aligned = simplify_addr_zero_eq(&addr_u32, &jsast::num(f64::from(0xFFFF_0010u32)))
        .expect("16-aligned unmintable high address must simplify");
    let eq_high_aligned_js = jsast::expr_to_string(&eq_high_aligned);
    assert!(
        !eq_high_aligned_js.contains("ptr_align_mask"),
        "16-aligned high sentinel needs no align-mask call: {eq_high_aligned_js}"
    );

    let eq_small = simplify_addr_zero_eq(&addr_u32, &jsast::num(8.0))
        .expect("small dangling address must simplify");
    let eq_small_js = jsast::expr_to_string(&eq_small);

    let shim = mires_runtime::runtime_shim::SHIM;
    let script = format!(
        r#"
{shim}
let maskCalls = 0;
let addrCalls = 0;
const origMask = __rt.ptr_align_mask;
const origAddr = __rt.addr;
__rt.ptr_align_mask = (...a) => {{ maskCalls++; return origMask(...a); }};
__rt.addr = (...a) => {{ addrCalls++; return origAddr(...a); }};

const checkMax = (p) => ({eq_max_js});
const checkHighAligned = (p) => ({eq_high_aligned_js});
const checkSmall = (p) => ({eq_small_js});

const liveObj = {{ strong: 1, weak: 1, value: 42 }};
const plainObjSlot = {{ $b: liveObj, $o: 0 }};
const boxedSlot = __rt.box(liveObj);
const vecSlot = {{ $b: [liveObj], $o: 0 }};
const taSlot = {{ $b: new Uint8Array(16), $o: 0 }};

if (checkMax(liveObj) !== false) throw new Error("liveObj must not match MAX");
if (checkMax(plainObjSlot) !== false) throw new Error("plainObjSlot must not match MAX");
if (checkMax(boxedSlot) !== false) throw new Error("boxedSlot must not match MAX");
if (checkMax(vecSlot) !== false) throw new Error("vecSlot must not match MAX");
if (checkMax(taSlot) !== false) throw new Error("taSlot must not match MAX");
if (checkHighAligned(liveObj) !== false) throw new Error("liveObj must not match 0xFFFF0010");
if (checkHighAligned(plainObjSlot) !== false) throw new Error("plainObjSlot must not match 0xFFFF0010");
if (checkHighAligned(taSlot) !== false) throw new Error("taSlot must not match 0xFFFF0010");
if (checkSmall(liveObj) !== false) throw new Error("liveObj must not match 8");
if (maskCalls !== 0 || addrCalls !== 0) {{
  throw new Error(`expected 0 rt calls on live objects/slots, got mask=${{maskCalls}}, addr=${{addrCalls}}`);
}}

// Sentinels and adversarial pointer shapes must remain exact.
if (checkMax(4294967295) !== true) throw new Error("u32::MAX number failed");
if (checkMax(-1) !== true) throw new Error("-1 number failed");
if (checkMax(null) !== false) throw new Error("null failed");
if (checkMax(undefined) !== false) throw new Error("undefined failed");
if (checkMax({{ $b: 4294967295, $o: 0 }}) !== true) throw new Error("numeric-base slot failed");
if (checkMax({{ $pr: 4294967295 }}) !== true) throw new Error("provenance wrapper failed");
if (checkHighAligned({{ $b: 0xFFFF0010, $o: 0 }}) !== true) throw new Error("0xFFFF0010 slot failed");
if (checkSmall(__rt._dangling(8)) !== true) throw new Error("dangling(8) failed");
if (checkSmall(__rt._dangling(8).$b) !== true) throw new Error("dangling(8).$b failed");

// Tagged Proxy/accessor views carrying numeric base or negative offset MUST hit slow path even
// when `Array.isArray(p.$b) === true` and `p.$o === 0`!
const podProxyMax = __rt.pod_view({{ $b: 4294967295, $o: 0 }}, (x) => x, (x) => x);
if (checkMax(podProxyMax) !== true) throw new Error("pod_view Proxy over MAX failed");

// Wrapping negative offset / negative byte offset to 0xFFFF_FFFF must stay exact.
const buf = new Uint8Array(16);
const base = origAddr({{ $b: buf, $o: 0 }}, 1) >>> 0;
if (checkMax({{ $b: buf, $o: -base - 1 }}) !== true) throw new Error("negative-offset wrap failed");
if (checkMax({{ $b: buf, $o: 0, $bo: -base - 1 }}) !== true) throw new Error("negative-$bo wrap failed");
const refuseMax = {{ $b: __rt._unscale_refuse_view(buf, -base - 1, 1), $o: 0 }};
if (checkMax(refuseMax) !== true) throw new Error("unscale_refuse_view wrap failed");
const fieldViewMax = __rt.pod_view({{ $b: buf, $o: "f", $bo: -base - 1 }}, (x) => x, (x) => x);
if (checkMax(fieldViewMax) !== true) throw new Error("pod_view field_view negative $bo wrap failed");

// Verify sound fallback when `_addrNext >= 2^31` reaches high addresses (`0xFFFF_0010`).
__rt._addrNext = 0xFFFF0010;
const topBuf = new Uint8Array(16);
const topSlot = {{ $b: topBuf, $o: 0 }};
if (checkHighAligned(topSlot) !== true) throw new Error("expected high-address fallback match at 0xFFFF0010");

// Verify --polluted-proto safety: polluted `$b`/`$pr` falls through to exact slow path.
__rt._addrNext = 65536;
Object.prototype.$pr = undefined;
Object.prototype.$b = 123;
try {{
  if (checkMax({{ strong: 1 }}) !== false) throw new Error("polluted liveObj returned true");
  if (checkMax(4294967295) !== true) throw new Error("polluted MAX returned false");
}} finally {{
  delete Object.prototype.$pr;
  delete Object.prototype.$b;
}}
"#
    );
    run_node("unmintable_high_addr_short_circuit", &script);
}
