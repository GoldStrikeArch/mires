//! Direct-DOM island runtime for release `mires-react` builds.
//!
//! Linker-classified islands mount a React 19 shell element once and perform subsequent updates
//! directly on real DOM nodes via the universal ES2018 reconciler, hook dispatcher, batched
//! state flusher, and in-place SSR adopter (`dom_recon_rt`).

#[cfg(mires)]
use mires::js_bindings;
#[cfg(not(mires))]
use mires::HostHandle;
use mires::{JsFn, JsValue};

use crate::element::Element;

#[cfg(not(mires))]
#[inline(always)]
fn host_stub_value() -> JsValue {
    HostHandle::__host_stub(0).as_value()
}

// ---------------------------------------------------------------------------------------------
// Capability detection
// ---------------------------------------------------------------------------------------------

/// Returns `true` in release `mires` browser/DOM environments where Direct-DOM islands can mount,
/// and `false` in debug builds, SSR passes, native tests, or non-DOM runtimes.
///
/// Enabling the opt-in `browser-dom-only` Cargo feature asserts a browser DOM environment without
/// SSR so release `mires` builds fold this check to `true` at compile time and dead-code-eliminate
/// VDOM fallbacks.
#[inline(always)]
#[must_use]
pub fn dom_island_available() -> bool {
    #[cfg(all(mires, not(debug_assertions), feature = "browser-dom-only"))]
    {
        true
    }
    #[cfg(all(mires, not(debug_assertions), not(feature = "browser-dom-only")))]
    {
        if crate::ssr::is_ssr_active() {
            return false;
        }
        mires::js_once(|| -> bool {
            mires::js!(
                r#"(function(){var o="object",f="function",d=typeof document===o?document:null;if(!d||typeof d.createElement!==f||typeof d.createTextNode!==f||typeof d.createElementNS!==f)return false;try{var t=d.createElement("template"),c=t&&t.content;return typeof t===o&&typeof c===o&&c!==null&&typeof c.cloneNode===f}catch(e){return false}})()"#
            )
            .is_truthy()
        })
    }
    #[cfg(not(all(mires, not(debug_assertions))))]
    {
        false
    }
}

// ---------------------------------------------------------------------------------------------
// Low-level JS bindings & pure JS runtime helpers (`cfg(mires)` only)
// ---------------------------------------------------------------------------------------------

#[cfg(mires)]
js_bindings! {
    module = "react";

    #[js(call = "useState")]
    fn react_use_state_val(init: JsValue) -> JsValue;
}

#[cfg(mires)]
js_bindings! {
    module = "react-dom";

    #[js(call = "createPortal")]
    fn react_create_portal_raw(children: JsValue, container: JsValue, key: JsValue) -> JsValue;
}

#[cfg(mires)]
js_bindings! {
    #[js(method = "call")]
    fn js_call1(func: JsValue, this_arg: JsValue, a0: JsValue) -> JsValue;

    #[js(method = "call")]
    fn js_call2(func: JsValue, this_arg: JsValue, a0: JsValue, a1: JsValue) -> JsValue;

    #[js(method = "p")]
    fn rt_recon_prepare(
        rt: JsValue,
        ref_obj: JsValue,
        raw_props: JsValue,
        render_fn: JsValue,
        set_shell: JsValue,
        portal_fn: JsValue,
    ) -> JsValue;

    #[js(method = "o")]
    fn rt_recon_output(rt: JsValue, ctrl: JsValue) -> JsValue;
}

/// Pure JS event-batching and event-name mapping singleton (does not touch `document`).
///
/// Method table: `b` begin, `e` end, `en` enqueueReconCtrl, `ev` domEventName.
#[cfg(mires)]
#[inline(always)]
fn batch_rt() -> JsValue {
    mires::js_init(|| {
        mires::js!(
            r#"(function(){
var d=0,f=0,q=[],w=[],m=Object.create(null);
m.onDoubleClick="dblclick";
function dr(){if(f)return;f=1;var a=null,i=0;try{while(q.length>0){a=q;q=w;w=a;for(i=0;i<a.length;i++){var c=a[i];c.q=0;if(c.m&&c.fl)c.fl()}a.length=0;a=null}}finally{if(a!==null){for(var k=i;k<a.length;k++)a[k].q=0;a.length=0}for(var j=0;j<q.length;j++)q[j].q=0;q.length=0;f=0}}
function b(){d++}
function e(){if(--d===0)dr()}
function en(c){if(!c.q){c.q=1;q.push(c);if(d===0&&!f)dr()}}
function ev(el,n){if(n==="onChange"){var t=el.tagName;return t==="SELECT"||(t==="INPUT"&&(el.type==="checkbox"||el.type==="radio"||el.type==="file"))?"change":"input"}var k=m[n];return k!==undefined?k:(m[n]=n.slice(2).toLowerCase())}
return {b:b,e:e,en:en,ev:ev}
})()"#
        )
    })
}

#[cfg(mires)]
#[inline(always)]
fn patch_bool_attr_fn() -> JsValue {
    mires::js_init(|| {
        mires::js!(
            r#"(function(){
var m=Object.create(null),a="disabled checked selected readOnly required multiple hidden open autofocus muted loop controls autoplay noValidate reversed inert default defer async".split(" ");
for(var i=0;i<a.length;i++)m[a[i]]=a[i];
m.readonly="readOnly";m.autoFocus="autofocus";m.autoPlay="autoplay";m.novalidate="noValidate";m.ismap="isMap";m.allowfullscreen="allowFullscreen";
return function(e,n,x){var b=!!x;if(b)e.setAttribute(n,"");else e.removeAttribute(n);var k=m[n];if(k!==undefined&&typeof e[k]==="boolean"&&e[k]!==b)e[k]=b}
})()"#
        )
    })
}

#[cfg(mires)]
#[inline(always)]
fn patch_style_fn() -> JsValue {
    mires::js_init(|| {
        mires::js!(
            r#"(function(){
var u=Object.create(null),a="animationIterationCount aspectRatio borderImageOutset borderImageSlice borderImageWidth boxFlex boxFlexGroup boxOrdinalGroup columnCount columns flex flexGrow flexPositive flexShrink flexNegative flexOrder gridArea gridRow gridRowEnd gridRowSpan gridRowStart gridColumn gridColumnEnd gridColumnSpan gridColumnStart fontWeight lineClamp lineHeight opacity order orphans scale tabSize widows zIndex zoom fillOpacity floodOpacity stopOpacity strokeDasharray strokeDashoffset strokeMiterlimit strokeOpacity strokeWidth".split(" ");
for(var i=0;i<a.length;i++)u[a[i]]=1;
var H=Object.prototype.hasOwnProperty;
function clr(s,k){if(k.indexOf("--")===0)s.removeProperty(k);else s[k==="float"?"cssFloat":k]=""}
return function(e,p,n){var s=e.style,hp=p!==null&&typeof p==="object",hn=n!==null&&typeof n==="object",i,ks,k,v,c,w;if(hp){ks=Object.keys(p);for(i=0;i<ks.length;i++){k=ks[i];if(!hn||!H.call(n,k))clr(s,k)}}if(hn){ks=Object.keys(n);for(i=0;i<ks.length;i++){k=ks[i];v=n[k];if(hp&&H.call(p,k)&&p[k]===v)continue;c=k.indexOf("--")===0;if(v===null||v===undefined||typeof v==="boolean"||v==="")clr(s,k);else{w=typeof v==="number"&&!c&&!u[k]?v+"px":""+v;if(c)s.setProperty(k,w);else s[k==="float"?"cssFloat":k]=w}}}}
})()"#
        )
    })
}

/// Universal Direct-DOM hook dispatcher and reconciler singleton (pure ES2018, zero `document`
/// access at module load time, `Object.prototype`-pollution safe).
///
/// Exposed surface:
/// - `a`: active island/child controller (`null` outside an island render)
/// - `us`, `ur`, `uf`, `um`, `ue`, `ul`, `ux`, `ui`, `c`: hook dispatcher methods
/// - `p`: shell prepare (`rt_recon_prepare`), `o`: shell output (`rt_recon_output`)
#[cfg(mires)]
#[inline(always)]
fn dom_recon_rt() -> JsValue {
    mires::js_init(|| {
        // Defer reading other `js_init` singletons until first runtime `p()` call to avoid any
        // module-load `const` TDZ ordering cycle across hoisted `$mires_init_*` bindings.
        let deps_fn = JsFn::<(), JsValue>::new(|| {
            mires::js_arr3(batch_rt(), patch_bool_attr_fn(), patch_style_fn())
        })
        .as_value();
        let jsx_keyed = JsFn::<(JsValue, JsValue, JsValue), JsValue>::new(
            |tag: JsValue, props: JsValue, key: JsValue| {
                crate::element::raw_jsx_type_keyed(
                    tag,
                    mires::JsObject::from_value_unchecked(props),
                    key,
                )
                .as_value()
            },
        )
        .as_value();
        let factory = mires::js!(
            r#"(function(D,JX){
var H=Object.prototype.hasOwnProperty,ET=Symbol.for("react.transitional.element"),E2=Symbol.for("react.element"),FT=Symbol.for("react.fragment"),PT=Symbol.for("react.provider"),CT=Symbol.for("react.context"),MS=Symbol.for("react.memo_cache_sentinel"),SN="http://www.w3.org/2000/svg",XN="http://www.w3.org/1999/xlink",EH={__html:""},ED=[],FB={},B=null,PB=null,PS=null,iq=0,pg=0;
function mS(s){var o=Object.create(null),a=s.split(" ");for(var i=0;i<a.length;i++)o[a[i]]=1;return o}
var VD=mS("area base br col embed hr img input link meta param source track wbr"),SK=mS("viewBox preserveAspectRatio gradientUnits gradientTransform patternUnits patternContentUnits patternTransform clipPathUnits maskUnits maskContentUnits filterUnits primitiveUnits markerUnits markerWidth markerHeight refX refY stdDeviation baseFrequency numOctaves seed stitchTiles surfaceScale specularConstant specularExponent diffuseConstant kernelMatrix kernelUnitLength targetX targetY edgeMode tableValues pathLength textLength lengthAdjust startOffset spreadMethod systemLanguage requiredExtensions requiredFeatures calcMode keyTimes keySplines keyPoints repeatCount repeatDur attributeName attributeType zoomAndPan viewTarget xChannelSelector yChannelSelector limitingConeAngle pointsAtX pointsAtY pointsAtZ"),EN=mS("draggable spellCheck contentEditable autoCorrect translate"),BO=Object.create(null),HA=Object.create(null),SC=Object.create(null);
(function(){var i,a="disabled selected readOnly readonly required multiple hidden open autoFocus autofocus muted loop controls autoPlay autoplay noValidate novalidate reversed inert default defer async isMap ismap allowFullScreen allowfullscreen playsInline playsinline formNoValidate formnovalidate itemScope itemscope noModule nomodule disablePictureInPicture disableRemotePlayback".split(" "),b="tabIndex tabindex colSpan colspan rowSpan rowspan maxLength maxlength minLength minlength autoComplete autocomplete spellCheck spellcheck contentEditable contenteditable crossOrigin crossorigin noValidate novalidate encType enctype formAction formaction formEncType formenctype formMethod formmethod formTarget formtarget inputMode inputmode enterKeyHint enterkeyhint srcSet srcset srcDoc srcdoc srcLang srclang useMap usemap dateTime datetime accessKey accesskey referrerPolicy referrerpolicy fetchPriority fetchpriority charSet charset httpEquiv http-equiv acceptCharset accept-charset autoCapitalize autocapitalize autoCorrect autocorrect cellPadding cellpadding cellSpacing cellspacing frameBorder frameborder marginHeight marginheight marginWidth marginwidth mediaGroup mediagroup".split(" ");for(i=0;i<a.length;i++)BO[a[i]]=a[i].toLowerCase();for(i=0;i<b.length;i+=2)HA[b[i]]=b[i+1];SC.tabIndex="tabindex";SC.xmlns="xmlns"})();
function eD(){if(B===null){var d=D();B=d[0];PB=d[1];PS=d[2]}}
function inc(v){return v+1}
function dO(n){return (n&&n.ownerDocument)||document}
function gp(o,k){return o!==null&&o!==undefined&&H.call(o,k)?o[k]:undefined}
function iE(v){return v!==null&&typeof v==="object"&&H.call(v,"$$typeof")&&(v.$$typeof===ET||v.$$typeof===E2)}
function iP(t){return t!==null&&typeof t==="object"&&H.call(t,"$$typeof")&&(t.$$typeof===PT||t.$$typeof===CT)}
function iC(t){return typeof t==="function"&&H.call(t,"__mires_dom")&&t.__mires_dom===1}
function gR(e){var r=gp(e.props,"ref");if(r===undefined&&H.call(e,"ref"))r=e.ref;return r===undefined?null:r}
function gK(v){if(iE(v)&&H.call(v,"key")){var k=v.key;if(k!==null&&k!==undefined)return k}return null}
function iK(v,i){var k=gK(v);return k!==null?k:i}
function kA(a){for(var i=0,n=a.length;i<n;i++){var v=a[i];if(v===null||v===undefined||typeof v==="boolean")continue;return gK(v)!==null}return false}
function sA(k){var c=SC[k];return c!==undefined?c:(SC[k]=SK[k]?k:k.replace(/([A-Z])/g,"-$1").toLowerCase())}
function hF(v){var st=[v];while(st.length>0){var x=st.pop();if(x===null||x===undefined||typeof x==="boolean")continue;if(Array.isArray(x)){for(var i=0;i<x.length;i++)st.push(x[i]);continue}if(iE(x)){var t=x.type;if(typeof t==="string"||iC(t))continue;if(t===FT||iP(t)){st.push(gp(x.props,"children"));continue}return true}}return false}
function dE(a,b){if(a===undefined||b===undefined)return false;if(a===null||b===null)return a===b;var n=a.length;if(n!==b.length)return false;for(var i=0;i<n;i++)if(!Object.is(a[i],b[i]))return false;return true}
function uS(c){if(c.sb!==null){c.sb.forEach(function(p){p.subs.delete(c)});c.sb.clear()}}
var rt={a:null,us:us,ur:ur,uf:uf,um:um,ue:ue,ul:ul,ux:ux,ui:ui,c:rc,p:prep,o:out};
function rU(c,fn,p){var pv=rt.a;rt.a=c;c.i=0;c.le.length=0;c.pe.length=0;uS(c);try{return fn(p)}finally{rt.a=pv}}
function us(a){var c=rt.a,i=c.i++,e=c.h[i];if(e===undefined){e=[typeof a==="function"?a():a,null];e[1]=function(x){var n=typeof x==="function"?x(e[0]):x;if(!Object.is(n,e[0])){e[0]=n;if(c.m)B.en(c);else if(c.pe0!==undefined)c.pe0=null}};c.h[i]=e}return e}
function ur(r,a,f){var c=rt.a,i=c.i++,e=c.h[i];if(e===undefined){e=[typeof f==="function"?f(a):a,null,r];e[1]=function(x){var n=e[2](e[0],x);if(!Object.is(n,e[0])){e[0]=n;if(c.m)B.en(c);else if(c.pe0!==undefined)c.pe0=null}};c.h[i]=e}else e[2]=r;return e}
function uf(a){var c=rt.a,i=c.i++,e=c.h[i];if(e===undefined){e={current:a};c.h[i]=e}return e}
function um(f,d){var c=rt.a,i=c.i++,e=c.h[i];if(e===undefined){var v=f();e=[d,v];c.h[i]=e;return v}if(d===undefined||!dE(e[0],d)){e[0]=d;e[1]=f()}return e[1]}
function aE(q,f,d){var c=rt.a,i=c.i++,e=c.h[i];if(e===undefined){e={d:d,f:f,c:null,m:0,k:q};c.h[i]=e;c.ef.push(e);(q?c.pe:c.le).push(e)}else{var pd=e.d;e.d=d;e.f=f;if(!e.m||d===undefined||!dE(pd,d))(q?c.pe:c.le).push(e)}}
function ue(f,d){aE(1,f,d)}
function ul(f,d){aE(0,f,d)}
function ux(x){var g=(x!==null&&typeof x==="object"&&H.call(x,"_context")&&x._context)?x._context:x,c=rt.a,p=c.ctx;while(p!==null){if(p.ctx===g){p.subs.add(c);if(c.sb===null)c.sb=new Set();c.sb.add(p);return p.val}p=p.parent}if(g!==null&&typeof g==="object"){if(H.call(g,"_currentValue")&&g._currentValue!==undefined)return g._currentValue;if(H.call(g,"_defaultValue"))return g._defaultValue}return undefined}
function ui(){var c=rt.a,i=c.i++,e=c.h[i];if(e===undefined){e=":md"+(++iq)+":";c.h[i]=e}return e}
function rc(n){var c=rt.a,i=c.i++,e=c.h[i];if(e===undefined){e=new Array(n).fill(MS);c.h[i]=e}return e}
function rEQ(q){if(q.length===0)return;var l=q.slice();q.length=0;for(var i=0;i<l.length;i++){var e=l[i],cl=e.c;e.c=null;if(typeof cl==="function")cl();e.m=1;var r=e.f();if(typeof r==="function")e.c=r}}
function fAE(R,S){B.b();try{while(R.cle.length>0){var cl=R.cle.slice();R.cle.length=0;for(var i=0;i<cl.length;i++)if(cl[i].m)rEQ(cl[i].le)}if(S.m)rEQ(S.le);while(R.cpe.length>0){var cp=R.cpe.slice();R.cpe.length=0;for(var j=0;j<cp.length;j++)if(cp[j].m)rEQ(cp[j].pe)}if(S.m)rEQ(S.pe)}finally{B.e()}}
function cEF(c){var ef=c.ef;for(var i=0;i<ef.length;i++){var e=ef[i],cl=e.c;e.c=null;e.m=0;if(typeof cl==="function")cl()}c.le.length=0;c.pe.length=0}
function dR(r){if(r.rc!==null){var cl=r.rc;r.rc=null;r.ref=null;cl()}else if(r.ref!==null){var x=r.ref;r.ref=null;if(typeof x==="function")x(null);else if(typeof x==="object")x.current=null}}
function aR(r,x,d){r.ref=x;if(typeof x==="function"){var cl=x(d);if(typeof cl==="function")r.rc=cl}else if(x!==null&&typeof x==="object")x.current=d}
function sS(d,p,m){if(p===null)return;var v=gp(p,"value");if(v!==undefined){var s=v===null?"":(typeof v==="string"?v:""+v);if(d.value!==s)d.value=s}else if(m){var dv=gp(p,"defaultValue");if(dv!==undefined&&dv!==null){var ds=typeof dv==="string"?dv:""+dv;if(d.value!==ds)d.value=ds}}}
function p1(d,k,pv,nv,sv,r,m,np){
if(k==="children"||k==="key"||k==="ref"||k==="suppressHydrationWarning")return;
if(k==="className"||k==="class"){if(nv===undefined||nv===null||nv===false){if(d.hasAttribute("class"))d.removeAttribute("class")}else{var cs=typeof nv==="string"?nv:""+nv;if(sv){if(d.getAttribute("class")!==cs)d.setAttribute("class",cs)}else if(d.className!==cs||(cs===""&&!d.hasAttribute("class")))d.className=cs}return}
if(k==="htmlFor"){if(nv===undefined||nv===null||nv===false){if(d.hasAttribute("for"))d.removeAttribute("for")}else{var fs=nv===true?"":(typeof nv==="string"?nv:""+nv);if(d.getAttribute("for")!==fs)d.setAttribute("for",fs)}return}
if(k==="style"){PS(d,pv,nv);return}
if(k==="dangerouslySetInnerHTML"){var ih=(nv!==null&&nv!==undefined&&typeof nv==="object"&&H.call(nv,"__html")&&nv.__html!==null&&nv.__html!==undefined)?""+nv.__html:"";if(d.innerHTML!==ih)d.innerHTML=ih;return}
if(k==="value"||k==="defaultValue"){var tn=r.tag;if(tn==="input"||tn==="textarea"||tn==="select"){if(k==="value"){if(nv!==undefined){var vs=nv===null?"":(typeof nv==="string"?nv:""+nv);if(d.value!==vs)d.value=vs;if(tn!=="select"&&d.defaultValue!==vs)d.defaultValue=vs}}else if(nv!==undefined&&nv!==null){var dvs=typeof nv==="string"?nv:""+nv;if(tn!=="select"&&d.defaultValue!==dvs)d.defaultValue=dvs;if(m&&gp(np,"value")===undefined&&d.value!==dvs)d.value=dvs}return}}
if((k==="checked"||k==="defaultChecked")&&r.tag==="input"){var cb=!!nv;if(k==="checked"){if(d.checked!==cb)d.checked=cb;if(d.defaultChecked!==cb)d.defaultChecked=cb}else{if(d.defaultChecked!==cb)d.defaultChecked=cb;if(m&&gp(np,"checked")===undefined&&d.checked!==cb)d.checked=cb}return}
if(k.length>2&&k.charCodeAt(0)===111&&k.charCodeAt(1)===110&&k.charCodeAt(2)>=65&&k.charCodeAt(2)<=90){if(typeof nv==="function"){if(r.ev===null)r.ev=Object.create(null);var sl=r.ev[k];if(sl!==undefined)sl.fn=nv;else{var cp=k.length>9&&k.slice(-7)==="Capture",et=B.ev(d,cp?k.slice(0,-7):k),ns={t:et,c:cp,fn:nv,w:null};ns.w=function(ev){var h=ns.fn;if(typeof h==="function"){B.b();try{h(ev)}finally{B.e()}}};d.addEventListener(et,ns.w,cp);r.ev[k]=ns}}else if(r.ev!==null&&r.ev[k]!==undefined){var ol=r.ev[k];d.removeEventListener(ol.t,ol.w,ol.c);delete r.ev[k]}return}
if(k.indexOf("data-")===0||k.indexOf("aria-")===0){if(nv===undefined||nv===null){if(d.hasAttribute(k))d.removeAttribute(k)}else{var ds=typeof nv==="string"?nv:""+nv;if(d.getAttribute(k)!==ds)d.setAttribute(k,ds)}return}
if(!sv&&BO[k]!==undefined){PB(d,BO[k],nv);return}
if(sv&&k==="xlinkHref"){if(nv===undefined||nv===null||nv===false)d.removeAttributeNS(XN,"xlink:href");else d.setAttributeNS(XN,"xlink:href",typeof nv==="string"?nv:""+nv);return}
if(!sv&&EN[k]){var ea=HA[k]||k;if(nv===undefined||nv===null){if(d.hasAttribute(ea))d.removeAttribute(ea)}else{var es=typeof nv==="string"?nv:""+nv;if(d.getAttribute(ea)!==es)d.setAttribute(ea,es)}return}
var an=sv?sA(k):(HA[k]||k);
if(nv===undefined||nv===null||nv===false){if(d.hasAttribute(an))d.removeAttribute(an)}else{var av=nv===true?"":(typeof nv==="string"?nv:""+nv);if(d.getAttribute(an)!==av)d.setAttribute(an,av)}
}
function pP(d,pv,nx,sv,r){
if(pv===nx)return;
var m=pv===null,iI=r.tag==="input",k,a,b;
if(iI){a=gp(pv,"type");b=gp(nx,"type");if(a!==b){p1(d,"type",a,b,sv,r,m,nx);if(r.ev!==null&&r.ev.onChange!==undefined){var nt=B.ev(d,"onChange"),oc=r.ev.onChange;if(nt!==oc.t){d.removeEventListener(oc.t,oc.w,oc.c);oc.t=nt;d.addEventListener(nt,oc.w,oc.c)}}}}
if(!m){for(k in pv){if(!H.call(pv,k)||k==="children"||k==="key"||k==="ref"||k==="suppressHydrationWarning"||(iI&&k==="type"))continue;if(nx===null||!H.call(nx,k)||nx[k]===undefined)p1(d,k,pv[k],undefined,sv,r,false,nx)}}
if(nx!==null){for(k in nx){if(!H.call(nx,k)||k==="children"||k==="key"||k==="ref"||k==="suppressHydrationWarning"||(iI&&k==="type"))continue;b=nx[k];a=m?undefined:(H.call(pv,k)?pv[k]:undefined);if(!m&&a===b&&k!=="value"&&k!=="checked")continue;if(k==="className"&&!sv){if(b===undefined||b===null||b===false){if(d.hasAttribute("class"))d.removeAttribute("class")}else{var cs=typeof b==="string"?b:""+b;if(d.className!==cs||(cs===""&&!d.hasAttribute("class")))d.className=cs}}else p1(d,k,a,b,sv,r,m,nx)}}
}
function aP(R,e,h){if(R.pm===null)R.pm=new Map();var id=++R.pseq,sl={id:id,el:e,host:h};R.pm.set(id,sl);R.pd=1;return sl}
function dP(R,sl){if(R.pm!==null)R.pm.delete(sl.id);R.pd=1}
function rP(c){if(c.pm===null||c.pm.size===0){c.pl=null;return}var a=[];c.pm.forEach(function(sl){a.push(c.pfn(sl.el,sl.host,"p"+sl.id))});c.pl=a}
function fD(r){while(r!==null){var k=r.k;if(k===1||k===2)return r.dom;if(k===0||k===7)return null;if(k===4||k===5){r=r.ch;continue}if(k===6){r=r.ctrl.rec;continue}if(k===3){var it=r.items;for(var i=0,n=it.length;i<n;i++){var d=fD(it[i]);if(d!==null)return d}return null}return null}return null}
function nDL(it,fr,af){for(var i=fr,n=it.length;i<n;i++){var d=fD(it[i]);if(d!==null)return d}return af}
function aDO(r){var c=r;while(c!==null){var u=c.up;if(u===null||u.k===2)return null;if(u.k===3){var d=nDL(u.items,c.idx+1,null);if(d!==null)return d}c=u}return null}
function mvR(p,r,bf){if(r===null)return;var k=r.k;if(k===1||k===2)p.insertBefore(r.dom,bf);else if(k===4||k===5)mvR(p,r.ch,bf);else if(k===6)mvR(p,r.ctrl.rec,bf);else if(k===3){var it=r.items;for(var i=0,n=it.length;i<n;i++)mvR(p,it[i],bf)}}
function umR(p,r,rm,R){
if(r===null)return;var k=r.k;if(k===0)return;
if(k===1){if(rm&&r.dom.parentNode===p)p.removeChild(r.dom);return}
if(k===2){if(r.pt!==null){dP(R,r.pt);r.pt=null}if(r.ch!==null){umR(r.dom,r.ch,0,R);r.ch=null}if(r.ev!==null){var ks=Object.keys(r.ev);for(var i=0;i<ks.length;i++){var sl=r.ev[ks[i]];r.dom.removeEventListener(sl.t,sl.w,sl.c)}r.ev=null}dR(r);if(rm&&r.dom.parentNode===p)p.removeChild(r.dom);return}
if(k===3){var it=r.items;for(var j=0,n=it.length;j<n;j++)umR(p,it[j],rm,R);r.items=[];if(r.keys!==null)r.keys=[];return}
if(k===4){umR(p,r.ch,rm,R);r.ch=null;return}
if(k===5){r.subs.clear();umR(p,r.ch,rm,R);r.ch=null;return}
if(k===6){var cc=r.ctrl;cc.m=0;cc.q=0;uS(cc);if(cc.rec!==null){umR(p,cc.rec,rm,R);cc.rec=null}cEF(cc);return}
if(k===7&&r.pt!==null){dP(R,r.pt);r.pt=null}
}
function mN(rp,v,sv,cx,R,bf,fg){
if(v===null||v===undefined||typeof v==="boolean")return {k:0,el:v,up:null,idx:0};
var tv=typeof v,tg=fg!==null?fg:rp,ins=fg!==null?null:bf;
if(tv==="string"||tv==="number"||tv==="bigint"){var s=tv==="string"?v:""+v,tn=dO(rp).createTextNode(s);tg.insertBefore(tn,ins);return {k:1,el:v,dom:tn,txt:s,up:null,idx:0}}
if(Array.isArray(v)){var ky=kA(v)?1:0,rc={k:3,el:null,keyed:ky,items:[],keys:ky?[]:null,up:null,idx:0};if(ky)pKL(rp,rc,v,sv,cx,R,bf,fg);else pPL(rp,rc,v,sv,cx,R,bf,fg);return rc}
if(iE(v)){
var et=v.type;
if(typeof et==="string"){
var eS=(sv||et==="svg")?1:0,cS=et==="foreignObject"?0:eS,dc=dO(rp),dm=eS?dc.createElementNS(SN,et):dc.createElement(et),pr=v.props||null,hr={k:2,el:v,tag:et,dom:dm,svg:eS,csvg:cS,props:null,ref:null,rc:null,ev:null,ch:null,pt:null,up:null,idx:0};
pP(dm,null,pr,eS,hr);hr.props=pr;
var dh=gp(pr,"dangerouslySetInnerHTML");
if(dh===undefined||dh===null){var ch=gp(pr,"children");if(ch!==undefined&&ch!==null&&typeof ch!=="boolean"){if(R.pfn!==null&&hF(ch))hr.pt=aP(R,ch,dm);else{hr.ch=mN(dm,ch,cS,cx,R,null,null);hr.ch.up=hr}}}
if(et==="select")sS(dm,pr,true);
tg.insertBefore(dm,ins);
var rf=gR(v);if(rf!==null)aR(hr,rf,dm);
return hr;
}
if(et===FT){var fr={k:4,el:v,ch:null,up:null,idx:0};fr.ch=mN(rp,gp(v.props,"children"),sv,cx,R,bf,fg);fr.ch.up=fr;return fr}
if(iP(et)){var cn=(H.call(et,"_context")&&et._context)?et._context:et,pr2={k:5,el:v,ctx:cn,val:gp(v.props,"value"),subs:new Set(),parent:cx,ch:null,up:null,idx:0};pr2.ch=mN(rp,gp(v.props,"children"),sv,pr2,R,bf,fg);pr2.ch.up=pr2;return pr2}
if(iC(et)){var cc={h:[],i:0,le:[],pe:[],ef:[],ctx:cx,sb:null,root:R,fn:et,props:v.props,m:1,q:0,pd:rp,svg:sv,rec:null,ownRec:null,gen:pg,fl:null};cc.fl=function(){dFC(cc,1)};var cr={k:6,el:v,fn:et,ctrl:cc,up:null,idx:0};cc.ownRec=cr;cc.rec=mN(rp,rU(cc,et,v.props),sv,cx,R,bf,fg);cc.rec.up=cr;if(cc.le.length>0)R.cle.push(cc);if(cc.pe.length>0)R.cpe.push(cc);return cr}
if(R.pfn===null)throw FB;
return {k:7,el:v,pt:aP(R,v,rp),up:null,idx:0};
}
return {k:0,el:v,up:null,idx:0};
}
function pHI(r,nx,cx,R){
if(r.el===nx)return;
var pp=r.props,np=nx.props||null;
pP(r.dom,pp,np,r.svg,r);
var nr=gR(nx);if(r.ref!==nr){dR(r);if(nr!==null)aR(r,nr,r.dom)}
var pd=gp(pp,"dangerouslySetInnerHTML"),nd=gp(np,"dangerouslySetInnerHTML");
if(nd!==undefined&&nd!==null){if(r.pt!==null){dP(R,r.pt);r.pt=null}if(r.ch!==null){umR(r.dom,r.ch,0,R);r.ch=null}}
else{
var pc=gp(pp,"children"),nc=gp(np,"children");
if(pc!==nc||(pd!==undefined&&pd!==null)){
var nf=R.pfn!==null&&nc!==undefined&&nc!==null&&typeof nc!=="boolean"&&hF(nc);
if(nf){if(r.ch!==null){umR(r.dom,r.ch,1,R);r.ch=null}if(r.pt!==null){if(r.pt.el!==nc){r.pt.el=nc;R.pd=1}}else r.pt=aP(R,nc,r.dom)}
else{if(r.pt!==null){dP(R,r.pt);r.pt=null}if(nc===undefined||nc===null||typeof nc==="boolean"){if(r.ch!==null){umR(r.dom,r.ch,1,R);r.ch=null}}else if(r.ch!==null){r.ch=pN(r.dom,r.ch,nc,r.csvg,cx,R,null);r.ch.up=r}else{r.ch=mN(r.dom,nc,r.csvg,cx,R,null,null);r.ch.up=r}}
}
}
if(r.tag==="select")sS(r.dom,np,false);
r.props=np;r.el=nx;
}
function pPL(p,r,na,sv,cx,R,af,ef){
if(r.el===na)return;r.el=na;
var oi=r.items,oL=oi.length,nL=na.length,i;
if(oL===0){if(nL===0)return;var uF=ef===null&&nL>8,fr=uF?dO(p).createDocumentFragment():ef,ni=new Array(nL);for(i=0;i<nL;i++){var r0=mN(p,na[i],sv,cx,R,af,fr);r0.up=r;r0.idx=i;ni[i]=r0}if(uF)p.insertBefore(fr,af);r.items=ni;return}
if(nL===0){var fc=af===null&&r.up!==null&&r.up.k===2&&p.childNodes.length===oL;for(i=0;i<oL;i++)umR(p,oi[i],fc?0:1,R);if(fc)p.textContent="";r.items=[];return}
var mL=oL<nL?oL:nL;
for(i=0;i<mL;i++){var x=oi[i],nv=na[i];if(x.el!==nv){if(x.k===2&&iE(nv)&&nv.type===x.tag)pHI(x,nv,cx,R);else{var nr=pN(p,x,nv,sv,cx,R,nDL(oi,i+1,af));nr.up=r;nr.idx=i;oi[i]=nr}}}
if(nL>oL){var u2=nL-oL>8,f2=u2?dO(p).createDocumentFragment():null;for(i=oL;i<nL;i++){var r1=mN(p,na[i],sv,cx,R,af,f2);r1.up=r;r1.idx=i;oi.push(r1)}if(u2)p.insertBefore(f2,af)}
else if(oL>nL){for(i=nL;i<oL;i++)umR(p,oi[i],1,R);oi.length=nL}
}
function pKL(p,r,na,sv,cx,R,af,ef){
if(r.el===na)return;r.el=na;
var oi=r.items,ok=r.keys,oL=oi.length,nL=na.length,i;
if(oL===0){if(nL===0)return;var uF=ef===null&&nL>8,fr=uF?dO(p).createDocumentFragment():ef,ni=new Array(nL),nk=new Array(nL);for(i=0;i<nL;i++){var r0=mN(p,na[i],sv,cx,R,af,fr);r0.up=r;r0.idx=i;ni[i]=r0;nk[i]=iK(na[i],i)}if(uF)p.insertBefore(fr,af);r.items=ni;r.keys=nk;return}
if(nL===0){var fc=af===null&&r.up!==null&&r.up.k===2&&p.childNodes.length===oL;for(i=0;i<oL;i++)umR(p,oi[i],fc?0:1,R);if(fc)p.textContent="";r.items=[];r.keys=[];return}
var s=0,oE=oL-1,nE=nL-1;
while(s<=oE&&s<=nE){var nv=na[s];if(ok[s]!==iK(nv,s))break;var fo=oi[s];if(fo.el!==nv){if(fo.k===2&&iE(nv)&&nv.type===fo.tag)pHI(fo,nv,cx,R);else{fo=pN(p,fo,nv,sv,cx,R,nDL(oi,s+1,af));fo.up=r;fo.idx=s;oi[s]=fo}}s++}
if(s===oL&&s===nL)return;
while(oE>=s&&nE>=s){var nv2=na[nE];if(ok[oE]!==iK(nv2,nE))break;var bo=oi[oE];if(bo.el!==nv2){if(bo.k===2&&iE(nv2)&&nv2.type===bo.tag)pHI(bo,nv2,cx,R);else{bo=pN(p,bo,nv2,sv,cx,R,nDL(oi,oE+1,af));bo.up=r;oi[oE]=bo}}oE--;nE--}
var oI=new Array(nL),oK=new Array(nL);
for(i=0;i<s;i++){oI[i]=oi[i];oK[i]=ok[i]}
var sS0=nE+1,sO=oE+1;
for(i=sS0;i<nL;i++){var si=sO+(i-sS0),sr=oi[si];sr.up=r;sr.idx=i;oI[i]=sr;oK[i]=ok[si]}
var sA0=nDL(oI,sS0,af);
if(s>oE){var u2=nE-s+1>8,f2=u2?dO(p).createDocumentFragment():null;for(i=s;i<=nE;i++){var mr=mN(p,na[i],sv,cx,R,sA0,f2);mr.up=r;mr.idx=i;oI[i]=mr;oK[i]=iK(na[i],i)}if(u2)p.insertBefore(f2,sA0);r.items=oI;r.keys=oK;return}
if(s>nE){for(i=s;i<=oE;i++)umR(p,oi[i],1,R);r.items=oI;r.keys=oK;return}
var mL=nE-s+1,km=new Map(),op=new Array(mL),mv=0,mx=-1;
for(i=0;i<mL;i++){op[i]=-1;var mk=iK(na[s+i],s+i);oK[s+i]=mk;if(!km.has(mk))km.set(mk,s+i)}
for(i=s;i<=oE;i++){var ky=ok[i],ix=km.get(ky);if(ix===undefined)umR(p,oi[i],1,R);else{km.delete(ky);op[ix-s]=i;if(ix<mx)mv=1;else mx=ix;var mo=oi[i];if(mo.el!==na[ix])mo=pN(p,mo,na[ix],sv,cx,R,nDL(oi,i+1,af));mo.up=r;mo.idx=ix;oI[ix]=mo}}
var ls=null,lp=-1;
if(mv){var tl=[],pr=new Array(mL);for(i=0;i<mL;i++){var o=op[i];if(o<0)continue;var tL=tl.length;if(tL===0||op[tl[tL-1]]<o){pr[i]=tL>0?tl[tL-1]:-1;tl.push(i)}else{var lo=0,hi=tL-1;while(lo<hi){var md=(lo+hi)>>1;if(op[tl[md]]<o)lo=md+1;else hi=md}if(o<op[tl[lo]]){pr[i]=lo>0?tl[lo-1]:-1;tl[lo]=i}}}var lL=tl.length;ls=new Array(lL);if(lL>0){var ci=tl[lL-1];for(i=lL-1;i>=0;i--){ls[i]=ci;ci=pr[ci]}}lp=lL-1}
var an=sA0;
for(i=mL-1;i>=0;i--){var wj=s+i;if(op[i]<0){var n2=mN(p,na[wj],sv,cx,R,an,null);n2.up=r;n2.idx=wj;oI[wj]=n2;var f0=fD(n2);if(f0!==null)an=f0}else{if(mv){if(lp>=0&&ls[lp]===i)lp--;else mvR(p,oI[wj],an)}var f1=fD(oI[wj]);if(f1!==null)an=f1}}
r.items=oI;r.keys=oK;
}
function pN(p,r,nx,sv,cx,R,af){
if(r.el===nx)return r;
var k=r.k;
if(nx===null||nx===undefined||typeof nx==="boolean"){if(k===0){r.el=nx;return r}umR(p,r,1,R);return {k:0,el:nx,up:null,idx:0}}
var tv=typeof nx;
if(tv==="string"||tv==="number"||tv==="bigint"){if(k===1){var s=tv==="string"?nx:""+nx;if(r.txt!==s){r.txt=s;if(r.dom.data!==s)r.dom.data=s}r.el=nx;return r}umR(p,r,1,R);return mN(p,nx,sv,cx,R,af,null)}
if(Array.isArray(nx)){if(k===3){if(nx.length===0){if(r.keyed)pKL(p,r,nx,sv,cx,R,af,null);else pPL(p,r,nx,sv,cx,R,af,null);return r}var nk=kA(nx)?1:0;if(r.items.length===0){r.keyed=nk;if(nk&&r.keys===null)r.keys=[]}if(r.keyed===nk){if(nk)pKL(p,r,nx,sv,cx,R,af,null);else pPL(p,r,nx,sv,cx,R,af,null);return r}}umR(p,r,1,R);return mN(p,nx,sv,cx,R,af,null)}
if(iE(nx)){
var et=nx.type;
if(typeof et==="string"){if(k===2&&r.tag===et){pHI(r,nx,cx,R);return r}umR(p,r,1,R);return mN(p,nx,sv,cx,R,af,null)}
if(et===FT){if(k===4){var pc=gp(r.el.props,"children"),nc=gp(nx.props,"children");if(pc!==nc){r.ch=pN(p,r.ch,nc,sv,cx,R,af);r.ch.up=r}r.el=nx;return r}umR(p,r,1,R);return mN(p,nx,sv,cx,R,af,null)}
if(iP(et)){var cn=(H.call(et,"_context")&&et._context)?et._context:et;if(k===5&&r.ctx===cn){var nv=gp(nx.props,"value"),cg=!Object.is(r.val,nv);if(cg)r.val=nv;var pp=gp(r.el.props,"children"),pn=gp(nx.props,"children");if(pp!==pn){r.ch=pN(p,r.ch,pn,sv,r,R,af);r.ch.up=r}r.el=nx;if(cg&&r.subs.size>0){var ss=[];r.subs.forEach(function(sb){ss.push(sb)});for(var i=0;i<ss.length;i++)if(ss[i].m&&ss[i].gen!==pg)dFC(ss[i],0)}return r}umR(p,r,1,R);return mN(p,nx,sv,cx,R,af,null)}
if(iC(et)){if(k===6&&r.fn===et){var cc=r.ctrl;cc.props=nx.props;cc.ctx=cx;cc.gen=pg;cc.rec=pN(p,cc.rec,rU(cc,et,nx.props),sv,cx,R,af);cc.rec.up=r;if(cc.le.length>0)R.cle.push(cc);if(cc.pe.length>0)R.cpe.push(cc);r.el=nx;return r}umR(p,r,1,R);return mN(p,nx,sv,cx,R,af,null)}
if(R.pfn===null)throw FB;
if(k===7){if(r.pt.el!==nx){r.pt.el=nx;R.pd=1}r.el=nx;return r}
umR(p,r,1,R);return mN(p,nx,sv,cx,R,af,null);
}
umR(p,r,1,R);return {k:0,el:nx,up:null,idx:0};
}
function dFC(c,so){
if(!c.m)return;
if(so){pg=(pg+1)|0;if(pg===0)pg=1}
c.gen=pg;
var nx=rU(c,c.fn,c.props),af=aDO(c.ownRec),R=c.root;
try{c.rec=pN(c.pd,c.rec,nx,c.svg,c.ctx,R,af);c.rec.up=c.ownRec}catch(er){if(er===FB){bTP(R,rU(R,R.fn,R.props),1);return}throw er}
if(so){fAE(R,c);if(R.pd){R.pd=0;rP(R);R.sp=1;R.setShell(inc)}}else{if(c.le.length>0)R.cle.push(c);if(c.pe.length>0)R.cpe.push(c)}
}
function uP(e){var c=e;while(iE(c)&&iP(c.type))c=gp(c.props,"children");return c}
function bPC(e){var tp=null,pv=null,c=e;while(iE(c)&&iP(c.type)){var t=c.type,cn=(H.call(t,"_context")&&t._context)?t._context:t,pr={k:5,el:c,ctx:cn,val:gp(c.props,"value"),subs:new Set(),parent:pv,ch:null,up:pv,idx:0};if(pv!==null)pv.ch=pr;else tp=pr;pv=pr;c=gp(c.props,"children")}return {top:tp,leaf:pv,inner:c}}
function mHR(h,e,c){
var ch=bPC(e),in0=ch.inner,et=in0.type,eS=et==="svg"?1:0,cS=et==="foreignObject"?0:eS,pr=in0.props||null,hr={k:2,el:in0,tag:et,dom:h,svg:eS,csvg:cS,props:null,ref:null,rc:null,ev:null,ch:null,pt:null,up:ch.leaf,idx:0};
pP(h,null,pr,eS,hr);hr.props=pr;
var dh=gp(pr,"dangerouslySetInnerHTML");
if(dh===undefined||dh===null){var k=gp(pr,"children");if(k!==undefined&&k!==null&&typeof k!=="boolean"){if(c.pfn!==null&&hF(k))hr.pt=aP(c,k,h);else{hr.ch=mN(h,k,cS,ch.leaf,c,null,null);hr.ch.up=hr}}}
if(et==="select")sS(h,pr,true);
var rf=gR(in0);if(rf!==null)aR(hr,rf,h);
if(ch.leaf!==null){ch.leaf.ch=hr;c.recon=ch.top}else c.recon=hr;
}
function sC(cu,pl){while(cu.n!==null&&cu.n.nodeType===8){pl.cm.push(cu.n);cu.n=cu.n.nextSibling}}
function aA(pl){for(var i=0;i<pl.cc.length;i++){var cc=pl.cc[i];cc.m=0;uS(cc)}}
function aN(pd,v,cu,sv,cx,R,pl){
if(v===null||v===undefined||typeof v==="boolean")return {k:0,el:v,up:null,idx:0};
var tv=typeof v;
if(tv==="string"||tv==="number"||tv==="bigint"){var s=tv==="string"?v:""+v;sC(cu,pl);if(cu.n!==null&&cu.n.nodeType===3&&(s!==""||cu.n.data==="")){var tn=cu.n;cu.n=tn.nextSibling;var tr={k:1,el:v,dom:tn,txt:tn.data,up:null,idx:0};if(tn.data!==s)pl.tx.push([tr,s]);return tr}if(s===""){var et=dO(pd).createTextNode("");pl.in0.push([pd,et,cu.n]);return {k:1,el:v,dom:et,txt:"",up:null,idx:0}}return null}
if(Array.isArray(v)){var ky=kA(v)?1:0,nL=v.length,it=new Array(nL),ks=ky?new Array(nL):null,lr={k:3,el:v,keyed:ky,items:it,keys:ks,up:null,idx:0};for(var i=0;i<nL;i++){var cr=aN(pd,v[i],cu,sv,cx,R,pl);if(cr===null)return null;cr.up=lr;cr.idx=i;it[i]=cr;if(ky)ks[i]=iK(v[i],i)}return lr}
if(iE(v)){
var t=v.type;
if(typeof t==="string"){
sC(cu,pl);var dm=cu.n;if(dm===null||dm.nodeType!==1||dm.tagName.toUpperCase()!==t.toUpperCase())return null;
var eS=(sv||t==="svg")?1:0;if(dm.namespaceURI!==undefined&&((eS===1)!==(dm.namespaceURI===SN)))return null;
cu.n=dm.nextSibling;
var cS=t==="foreignObject"?0:eS,pr=v.props||null,hr={k:2,el:v,tag:t,dom:dm,svg:eS,csvg:cS,props:null,ref:null,rc:null,ev:null,ch:null,pt:null,up:null,idx:0};
var dh=gp(pr,"dangerouslySetInnerHTML");if(dh!==undefined&&dh!==null)return null;
var ch=gp(pr,"children");
if(ch!==undefined&&ch!==null&&typeof ch!=="boolean"){if(hF(ch)){if(R.pfn===null)throw FB;return null}var c2={n:dm.firstChild},cR=aN(dm,ch,c2,cS,cx,R,pl);if(cR===null)return null;sC(c2,pl);if(c2.n!==null)return null;cR.up=hr;hr.ch=cR}else{var e2={n:dm.firstChild};sC(e2,pl);if(e2.n!==null)return null}
pl.hs.push(hr);return hr;
}
if(t===FT){var fr={k:4,el:v,ch:null,up:null,idx:0},fc=aN(pd,gp(v.props,"children"),cu,sv,cx,R,pl);if(fc===null)return null;fc.up=fr;fr.ch=fc;return fr}
if(iP(t)){var cn=(H.call(t,"_context")&&t._context)?t._context:t,pr2={k:5,el:v,ctx:cn,val:gp(v.props,"value"),subs:new Set(),parent:cx,ch:null,up:null,idx:0},pc=aN(pd,gp(v.props,"children"),cu,sv,pr2,R,pl);if(pc===null)return null;pc.up=pr2;pr2.ch=pc;return pr2}
if(iC(t)){var cc={h:[],i:0,le:[],pe:[],ef:[],ctx:cx,sb:null,root:R,fn:t,props:v.props,m:1,q:0,pd:pd,svg:sv,rec:null,ownRec:null,gen:pg,fl:null};cc.fl=function(){dFC(cc,1)};pl.cc.push(cc);var cr2={k:6,el:v,fn:t,ctrl:cc,up:null,idx:0};cc.ownRec=cr2;var cR2=aN(pd,rU(cc,t,v.props),cu,sv,cx,R,pl);if(cR2===null)return null;cR2.up=cr2;cc.rec=cR2;return cr2}
if(R.pfn===null)throw FB;return null;
}
return null;
}
function aHR(h,e,c){
var ch=bPC(e),in0=ch.inner,et=in0.type,eS=et==="svg"?1:0,cS=et==="foreignObject"?0:eS,pr=in0.props||null;
if(gp(pr,"dangerouslySetInnerHTML")!==undefined&&gp(pr,"dangerouslySetInnerHTML")!==null)return false;
var k=gp(pr,"children");if(k!==undefined&&k!==null&&typeof k!=="boolean"&&hF(k)){if(c.pfn===null)throw FB;return false}
var pl={hs:[],cm:[],in0:[],tx:[],cc:[]},hr={k:2,el:in0,tag:et,dom:h,svg:eS,csvg:cS,props:null,ref:null,rc:null,ev:null,ch:null,pt:null,up:ch.leaf,idx:0};
if(k!==undefined&&k!==null&&typeof k!=="boolean"){var cu={n:h.firstChild},cR=aN(h,k,cu,cS,ch.leaf,c,pl);if(cR===null){aA(pl);return false}sC(cu,pl);if(cu.n!==null){aA(pl);return false}cR.up=hr;hr.ch=cR}else{var e2={n:h.firstChild};sC(e2,pl);if(e2.n!==null){aA(pl);return false}}
pl.hs.push(hr);
var i;
for(i=0;i<pl.cm.length;i++){var cm=pl.cm[i];if(cm.parentNode)cm.parentNode.removeChild(cm)}
for(i=0;i<pl.in0.length;i++){var ix=pl.in0[i];ix[0].insertBefore(ix[1],ix[2])}
for(i=0;i<pl.tx.length;i++){var tx=pl.tx[i];tx[0].dom.data=tx[1];tx[0].txt=tx[1]}
for(i=0;i<pl.hs.length;i++){var x=pl.hs[i],xp=x.el.props||null;pP(x.dom,null,xp,x.svg,x);x.props=xp;if(x.tag==="select")sS(x.dom,xp,true);var rf=gR(x.el);if(rf!==null)aR(x,rf,x.dom)}
for(i=0;i<pl.cc.length;i++){var cc=pl.cc[i];if(cc.le.length>0)c.cle.push(cc);if(cc.pe.length>0)c.cpe.push(cc)}
if(ch.leaf!==null){ch.leaf.ch=hr;c.recon=ch.top}else c.recon=hr;
return true;
}
function pRt(c,nx){
var oR=c.recon,cE=nx,cg=null;
while(oR!==null&&oR.k===5&&iE(cE)&&iP(cE.type)){var t=cE.type,cn=(H.call(t,"_context")&&t._context)?t._context:t;if(oR.ctx!==cn)break;var nv=gp(cE.props,"value");if(!Object.is(oR.val,nv)){oR.val=nv;if(cg===null)cg=[oR];else cg.push(oR)}oR.el=cE;oR=oR.ch;cE=gp(cE.props,"children")}
if(oR!==null&&oR.k===2&&iE(cE)&&cE.type===oR.tag){pHI(oR,cE,oR.up,c);if(cg!==null){for(var i=0;i<cg.length;i++){var pr=cg[i];if(pr.subs.size>0){var ss=[];pr.subs.forEach(function(sb){ss.push(sb)});for(var j=0;j<ss.length;j++)if(ss[j].m&&ss[j].gen!==pg)dFC(ss[j],0)}}}}
else{if(c.recon!==null){umR(c.el,c.recon,0,c);c.recon=null}if(c.el.firstChild!==null)c.el.textContent="";mHR(c.el,nx,c)}
}
function mkSh(t,hr){return JX(t,VD[t]?{ref:hr,suppressHydrationWarning:true}:{ref:hr,suppressHydrationWarning:true,dangerouslySetInnerHTML:EH},"__m")}
function bTP(c,e,hc){if(c.recon!==null){umR(c.el,c.recon,0,c);c.recon=null}if(c.pm!==null){c.pm.clear();c.pl=null;c.pd=0}if(c.el!==null&&c.el.firstChild!==null)c.el.textContent="";c.cle.length=0;c.cpe.length=0;c.sw=hc?1:0;c.pass=1;c.passEl=e;c.passFresh=1;c.tag=null;c.md=[null];c.sp=0;c.setShell(inc)}
function flC(c){
if(c.pass){c.setShell(inc);return}
if(!c.m||c.el===null)return;
pg=(pg+1)|0;if(pg===0)pg=1;
var nx=rU(c,c.fn,c.props),ni=uP(nx);
if(!iE(ni)||typeof ni.type!=="string"){bTP(c,nx,1);return}
if(ni.type!==c.tag){c.pe0=nx;c.tag=ni.type;c.rootEl=mkSh(c.tag,c.hr);c.md=[c.tag];c.sw=1;c.sp=0;c.setShell(inc);return}
try{pRt(c,nx)}catch(er){if(er===FB){bTP(c,nx,1);return}throw er}
fAE(c,c);
if(c.pd){c.pd=0;rP(c);c.sp=1;c.setShell(inc)}
}
function mkRC(rp,fn,ss,pf){
var c={h:[],i:0,le:[],pe:[],ef:[],cle:[],cpe:[],ctx:null,sb:null,props:rp,fn:fn,setShell:ss,pfn:pf,hr:{current:null},el:null,recon:null,tag:null,rootEl:null,pe0:null,pass:0,passEl:null,passFresh:0,pm:null,pseq:0,pd:0,pl:null,init:0,m:0,q:0,dirty:0,sw:0,sp:0,me:null,md:ED,pef:null,fl:null};
c.fl=function(){flC(c)};
c.me=function(){
if(c.pass){c.m=1;c.dirty=0;fAE(c,c);return function(){c.m=0;c.q=0;cEF(c)}}
var h=c.hr.current;if(!h||h.nodeType!==1)return;
c.el=h;c.m=1;c.dirty=0;pg=(pg+1)|0;if(pg===0)pg=1;
var el=c.pe0!==null?c.pe0:rU(c,c.fn,c.props);c.pe0=null;
try{if(h.firstChild!==null){if(!aHR(h,el,c)){h.textContent="";mHR(h,el,c)}}else mHR(h,el,c)}catch(er){if(er===FB){bTP(c,el,0);return}throw er}
fAE(c,c);
if(c.pd){c.pd=0;rP(c);c.sp=1;c.setShell(inc)}
return function(){c.m=0;c.q=0;if(c.recon!==null){umR(h,c.recon,0,c);c.recon=null}if(c.pm!==null){c.pm.clear();c.pl=null;c.pd=0}c.cle.length=0;c.cpe.length=0;if(h.firstChild!==null)h.textContent="";c.el=null;if(c.sw)c.sw=0;else cEF(c)};
};
c.pef=function(){c.sp=0;if(c.pass){if(c.m)fAE(c,c);return}if(c.m&&c.dirty){c.dirty=0;flC(c)}};
return c;
}
function prep(ro,rp,fn,ss,pf){
eD();
var c=ro.current;
if(c===null||c===undefined){c=mkRC(rp,fn,ss,pf);ro.current=c;var el=rU(c,fn,rp),in0=uP(el);if(!iE(in0)||typeof in0.type!=="string"){c.pass=1;c.passEl=el;c.md=ED}else{c.tag=in0.type;c.pe0=el;c.rootEl=mkSh(c.tag,c.hr);c.md=[c.tag]}c.init=1;return c}
var pp=c.props;c.props=rp;c.fn=fn;c.setShell=ss;c.pfn=pf;
if(c.pass){if(c.passFresh)c.passFresh=0;else c.passEl=rU(c,fn,rp)}
else if(c.m){if(c.sw){if(rp!==pp)c.pe0=null}else if(c.sp&&rp===pp){}else c.dirty=1}
else if(rp!==pp)c.pe0=null;
return c;
}
function out(c){if(c.pass)return c.passEl;if(c.pl!==null&&c.pl.length>0)return [c.rootEl].concat(c.pl);return c.rootEl}
return rt;
})"#
        );
        js_call2(factory, JsValue::undefined(), deps_fn, jsx_keyed)
    })
}

#[cfg(mires)]
#[inline(never)]
fn dom_island_shell_render(
    rt: JsValue,
    raw_props: JsValue,
    render_fn: JsFn<(JsValue,), Element>,
    portal_fn: JsValue,
) -> Element {
    let ref_obj = crate::hooks::react_use_ref(JsValue::null());
    let state_pair = react_use_state_val(JsValue::erase(0_u32));
    let set_shell = mires::js_slot_get(state_pair, 1);
    let ctrl = rt_recon_prepare(
        rt,
        ref_obj,
        raw_props,
        render_fn.as_value(),
        set_shell,
        portal_fn,
    );
    let mount_eff: JsFn<(), JsValue> = mires::js_prop_get(ctrl, "me").read();
    let mount_deps = mires::js_prop_get(ctrl, "md");
    let patch_eff: JsFn<(), JsValue> = mires::js_prop_get(ctrl, "pef").read();
    crate::hooks::react_use_layout_effect(mount_eff, mount_deps);
    crate::hooks::react_use_layout_effect(patch_eff, JsValue::undefined());
    Element::from_value_unchecked(rt_recon_output(rt, ctrl))
}

/// Returns the universal Direct-DOM reconciler and hook-dispatcher singleton.
#[inline(never)]
#[must_use]
pub fn dom_island_rt() -> JsValue {
    #[cfg(mires)]
    {
        dom_recon_rt()
    }
    #[cfg(not(mires))]
    {
        host_stub_value()
    }
}

/// Executes a pure Direct-DOM island component (no foreign React portals) or forwards directly
/// when already nested inside an active island or non-DOM environment (SSR).
#[inline(never)]
#[must_use]
pub fn dom_island_run_pure(raw_props: JsValue, render_fn: JsFn<(JsValue,), Element>) -> Element {
    #[cfg(mires)]
    {
        let rt = dom_island_rt();
        if !mires::js_prop_get(rt, "a").is_null() || !dom_island_available() {
            return Element::from_value_unchecked(js_call1(
                render_fn.as_value(),
                JsValue::undefined(),
                raw_props,
            ));
        }
        dom_island_shell_render(rt, raw_props, render_fn, JsValue::null())
    }
    #[cfg(not(mires))]
    {
        let _ = (raw_props, render_fn);
        Element::from_value_unchecked(host_stub_value())
    }
}

/// Executes a hybrid Direct-DOM island component with React `createPortal` support for nested
/// foreign React components, or forwards directly when nested inside an active island or SSR.
#[inline(never)]
#[must_use]
pub fn dom_island_run_hybrid(raw_props: JsValue, render_fn: JsFn<(JsValue,), Element>) -> Element {
    #[cfg(mires)]
    {
        let rt = dom_island_rt();
        if !mires::js_prop_get(rt, "a").is_null() || !dom_island_available() {
            return Element::from_value_unchecked(js_call1(
                render_fn.as_value(),
                JsValue::undefined(),
                raw_props,
            ));
        }
        let portal_fn = mires::js_init(|| {
            JsFn::<(JsValue, JsValue, JsValue), JsValue>::new(|c, d, k| {
                react_create_portal_raw(c, d, k)
            })
            .as_value()
        });
        dom_island_shell_render(rt, raw_props, render_fn, portal_fn)
    }
    #[cfg(not(mires))]
    {
        let _ = (raw_props, render_fn);
        Element::from_value_unchecked(host_stub_value())
    }
}

/// Linker-rewritable Direct-DOM island dispatch entry point for `#[component(export)]` components.
///
/// Mode `0` executes `render_fn` directly (VDOM fallback); modes `1` and `2` are selected by the
/// linker's whole-program Direct-DOM island pass; mode `3` carries the structural discovery marker.
#[inline(never)]
#[must_use]
pub fn dom_island_dispatch(
    raw_props: JsValue,
    render_fn: JsFn<(JsValue,), Element>,
    mode: u32,
) -> Element {
    #[cfg(mires)]
    {
        match mode {
            1 => dom_island_run_pure(raw_props, render_fn),
            2 => dom_island_run_hybrid(raw_props, render_fn),
            3 => Element::from_value_unchecked(mires::js_prop_get(
                dom_island_rt(),
                "__mires_dom_island_dispatch_v1",
            )),
            _ => Element::from_value_unchecked(js_call1(
                render_fn.as_value(),
                JsValue::undefined(),
                raw_props,
            )),
        }
    }
    #[cfg(not(mires))]
    {
        let _ = (raw_props, render_fn, mode);
        Element::from_value_unchecked(host_stub_value())
    }
}

#[cfg(test)]
mod tests {
    use mires::{JsFn, JsValue};

    use super::*;
    use crate::element::Element;

    #[test]
    fn capability_detection_fails_closed_on_native_host() {
        assert!(!dom_island_available());
        assert!(!crate::__private::dom_island_available());
    }

    #[test]
    fn linker_island_dispatch_surface_works_natively() {
        let _rt: JsValue = crate::__private::dom_island_rt();
        let _rt_local: JsValue = dom_island_rt();

        fn check_dispatch_surface(
            raw_props: JsValue,
            render_fn: JsFn<(JsValue,), Element>,
        ) -> [Element; 6] {
            [
                dom_island_run_pure(raw_props, render_fn),
                dom_island_run_hybrid(raw_props, render_fn),
                crate::__private::dom_island_run_pure(raw_props, render_fn),
                crate::__private::dom_island_run_hybrid(raw_props, render_fn),
                crate::__private::dom_island_dispatch(raw_props, render_fn, 0),
                crate::__private::dom_island_dispatch(raw_props, render_fn, 3),
            ]
        }
        let _keep_dispatch: fn(JsValue, JsFn<(JsValue,), Element>) -> [Element; 6] =
            check_dispatch_surface;
    }
}
