// Sources acorn accepts, grouped by grammar area. Each entry is one source text.
const r = String.raw

export const expressions = [
  r`a = b + c * d ** e ** f - (g, h)`,
  r`a || b && c | d ^ e & f == g < h << i + j * k`,
  r`a ?? b ?? (c || d)`,
  r`a ??= b; c ||= d; e &&= f; g **= 2; h >>>= 1; i <<= 1; j >>= 1; k %= 2; l /= 2; m ^= 1; n |= 1; o &= 1; p -= 1; q *= 2`,
  r`!a, ~b, +c, -d, typeof e, void f, delete g.h, ++i, --j, k++, l--`,
  r`a ? b : c ? d : e`,
  r`a?.b?.[c]?.(d).e`,
  r`a?.5:1`,
  r`new a.b.c(d, ...e), new f, new (g())(), new new h()()`,
  r`function f() { return new.target }`,
  r`[a, , b, ...c, ]; [,]; []`,
  r`({ a, b: c, [d]: e, "f": g, 1: h, get i() { return 1 }, set i(v) {}, async j() {}, *k() {}, async *l() {}, ...m, get: 1, set: 2, async: 3, n() {}, })`,
  r`({ get, set, async, await: 1, yield: 2, class: 3 })`,
  r`({ __proto__: null, "__proto__"() {}, ["__proto__"]: 1 })`,
  r`x = a => a; y = (a, b = 1, ...c) => { return a }; z = async a => await a; w = async (a, { b }) => {}; v = () => ({}); u = async () => {}`,
  'async(1, 2), async (a), async.b, async\n(c)',
  r`(a, b); ((c)); (d).e = 1; ((f)) = 2; [(g)] = h; [(i.j)] = k`,
  r`({ a: b, c = 1, ...d } = e); [f, g = 1, [h], ...i] = j; ({ k: { l }, m: [n] } = o)`,
  r`a in b; "c" in d; a instanceof b`,
  r`(function () {}); (function f() {}); (function* g() { yield; yield a; yield* b }); (async function () {}); (async function* h() { yield await 1 })`,
  r`this.a["b"].c`,
  r`function* g() { yield /a/g; yield
/b/ }`,
  r`a /b/ c; a = /b/g.test(c); (a) / b / c; +/x/; a++ / 2; if (a) /re/.exec(b); ({}) / 1; x = {} / 1; [] / 1`,
  r`for (var i = 0 in {});`,
  r`import("a"), import("b", { with: { type: "json" } }), import("c",), import("d", e,)`,
  '(a, b) => {}\n/re/g',
  'a = b\n++c',
  r`var a = function () {} / 1; var b = class {} / 1`,
  'yield = 1; await = 2; let = 3; static = 4; of = 5; async = 6; get = 7; using = 8; let\na; from = 9',
  r`x = a ? (b) : c => d; y = a ? (b) => c : d`,
  r`(async (a = 1) => { await a })()`,
  r`a = { b() { super.c; super["d"]() } }`,
  r`a.if.class.function.new; ({}).default; a?.import`,
  '"\\u{1F600}" + \'\\x41\\101\\0\\v\\b\\f\\t\\r\\n\\\'\' + "\\\n" + "\\8\\9\\a\\u0041"',
  r`0, 1, 1.5, .5, 5., 1e3, 1E-3, 0x1F, 0b101, 0o17, 017, 08.5, 09, 1_000_000, 0xF_F, 0.1, 1e400, 5e-324, 9007199254740993`,
  r`1.7976931348623157e308, 123456789012345680000, 0xFFFFFFFFFFFFFFFF, 0.1e-7, 3.141592653589793, 1e21, 2.5e-9, 1_0.0_1e1_0`,
  r`0n, 10n, 0xFFFFFFFFFFFFFFFFFFFFn, 0b101n, 0o777n, 1_000n, 0XABCDEF0123456789n`,
]

// Paths the other lists do not reach.
export const corners = [
  'let a\\u0062 = 1; { using b\\u0063 = d }',
  'async function f() { for await (async of b); }',
  'class A { set #a(b) {} get #a() {} static get #b() {} static set #b(c) {} static set #c(d) {} static get #c() {} }',
  'function f(a,) {} var [b,] = c; a?.class; a?.function',
  '({ *g() { yield\n/a/ } })',
  '[...a, b = 1]; [(a, b), c = 1]; [(a), b = 1] = c; ({ await }); ({ a: 1, ...{ b: 2, }, })',
  '"\\400\\777\\08"; tag`\\u$a${b}`; /[ab-c\\b]/v; /[\\b-a]/',
  'a = b ? function () {} : class {}; switch (a) { case function () {}: b }',
  'function f() { return new.target }',
  'a = ((((b)))); a = b, c; for (a, b; c, d; e, f) g, h',
]

export const templates = [
  '``; `a`; `a${b}c`; `${a}${b}`; `a\\nb\\u{41}\\x41`; `\\``; `$`; `$a{`; `\\${a}`',
  'tag`a${b}c`; a.b`c`; a()`b``c`; new a`b`; tag`\\unicode and \\xerxes \\u{110000} \\01`; tag`\\u{}${1}\\8`',
  '`a\r\nb\rc\nd\u2028e`; tag`\\xg\r\n${a}\\u\r`',
  '`${`${`a`}`}`; `${{ a: { b: 1 } }.a}`; `${function () { return `}` }}`; `a${/}`/}b`',
  '`${a}` / 2; `a`\n/b/g; x = `${a => { b }}`',
]

export const statements = [
  '',
  ';;;',
  '#!/usr/bin/env node\na',
  r`"use strict"; 'use asm'; ("not a directive"); a`,
  r`function f() { "use strict"; "\x61"; return }`,
  r`if (a) b; else if (c) d; else { e }`,
  r`for (;;) {} for (var a = 1, b; a < b; a++) continue; for (let c of d) {} for (const { e } in f); for (g in h) break; for (i of j); for (k.l of m); for ([n] of o); for (let in p); for (let; ;) {} for (let = 1; ;) {}`,
  r`async function a() { for await (const b of c) {} for await (d of e) {} for (async of => {}; ;) {} }`,
  r`while (a) b; do c; while (d) do { e } while (f); g`,
  r`a: b: for (;;) { continue a; break b } c: { break c } d: switch (e) { case 1: break d; default: break; case f, g: h } i: function j() {}`,
  r`switch (a) {} switch (b) { default: } switch (c) { case 1: case 2: let d; { } }`,
  r`try { a } catch { b } try { c } catch (d) { var d } finally { e } try {} catch ({ f, g: [h] }) {} try {} finally {}`,
  r`throw a; throw new Error("b")`,
  r`with (a) b`,
  r`debugger; var a; let b; const c = 1; var { d, e: [f, , g = 1], ...h } = i, [...j] = k`,
  r`function a(b, c = 1, { d, e = 2 }, [f], ...g) {} function* h() {} async function i() {} async function* j() {}`,
  r`function f(a, a) {} function g() { var a; var a; function a() {} } var x; var x; function x() {} function x() {}`,
  r`if (a) function f() {} else function g() {}`,
  'a\nb\nreturnValue\nvar c\nlet\nd\nc\n++\nd',
  r`{ let a; { let a; var b } function c() {} function c() {} }`,
  '<!-- html comment\na\n--> another\n/* block\n*/ --> after block\nb',
  'x\n-->y\nz<!--w\n/**/-->k',
  r`let [a] = b; let { c } = d; let async; let e, f = 1`,
  'let\nawait\nlet yield_\nvar yield, let',
  'async\nfunction f() {}',
  r`eval = 1; arguments = 2; var eval, arguments; function eval() {}`,
  r`implements = 1; var interface, package, private, protected, public, static`,
]

export const classes = [
  r`class A {} class B extends A {} class C extends (a, b) {} (class {}); (class D extends E.F {}); (class extends f() {})`,
  r`class A extends B { constructor() { super(); super.a; } get b() { return 1 } set b(v) {} static c() {} async d() {} *e() {} async *f() {} static async *g() {} [h]() {} "i"() {} 1() {} ; }`,
  'class A { a; b = 1; static c; static d = 2; [e]; [f] = 3; "g"; 4 = 5; static; get; set; async; static static; static async; static get; get\nh() {} static\ni; await; yield }',
  r`class A { #a; #b = 1; #c() {} static #d; static #e() {} get #f() { return 1 } set #f(v) {} static async *#g() {} h() { this.#a = this.#b; this?.#c(); #a in this; delete this.a } }`,
  r`class A { #x; m() { return class B { #y; n(o) { return o.#x + o.#y + (#x in o) } } } }`,
  r`class A { static { this.a = 1; var b; let c; { var d } label: for (;;) break label } static {} }`,
  r`class A { static get() {} static set() {} static static() {} static async() {} get get() { return 1 } set set(v) {} async async() {} static *b() {} "constructor"() {} static constructor() {} static prototype_() {} ["constructor"]() {} }`,
  r`class A { a = () => this.b; c = super.d; e = function () { return arguments }; static f = class { static g = 1 } }`,
  'class A { static accessor; accessor; async\nb; get\nc() {} }',
  r`class A { constructor() {} static { function f() { return new.target } new.target } x = new.target }`,
  r`class A { 'use strict'; static async = 1; static *async() {} get = 1; set = 2; static = 3 }`,
]

export const modules = [
  r`import "a"; import b from "c"; import * as d from "e"; import { f, g as h, default as i, "j k" as l } from "m"; import n, { o } from "p"; import q, * as r from "s"; import {} from "t"; import { u, } from "v"`,
  r`export const a = 1, { b, c: [d, , e = 1], ...f } = g; export let h; export var i; export function j() {} export async function k() {} export function* l() {} export class m {}`,
  r`var a, b; export { a, b as c, a as "d e", a as default, }; export {}; export * from "f"; export * as g from "h"; export * as "i j" from "k"; export { l, m as n, "o" as "p", default as q } from "r"`,
  r`export default function () {}`,
  r`export default function a() {}`,
  r`export default async function* () {}`,
  r`export default class {}`,
  r`export default class A extends B {}`,
  r`export default a = b`,
  r`export default (1, 2); export { late }; let late`,
  r`export default [];`,
  r`export default async () => {}`,
  r`import a from "b" with { type: "json", "c": "d", }; export { e } from "f" with {}; export * from "g" with { type: "css" }; import "h" with { i: "j" }`,
  r`import.meta.url; import.meta; import("a").then(b => b); const c = await d; for await (const e of f) {} await using g = h; using i = j`,
  r`async function a() { using b = c, d = e; await using f = g; for (using h of i) {} for (await using j of k) {} for (using l = m; ;) {} for (using of = o; ;) {} }`,
  '{ using a = b; using\nc; using(d); using.e; using[f]; using in g; using instanceof h }',
  r`import { a as b } from "c"; import d from "e"; export { b, d }; export { b as f }; { let b; function d() {} }`,
  r`import defer from "x"; import source from "y"; import from from "z"; export { from }`,
  r`export const π = 3.14, 变量 = 1, \u{61}bc = 2, a\u0062c_ = 3, 𠮷 = 4; export { 变量 as "🦀" }`,
]

export const text = [
  r`var ünï = "ß"; var 𝒳 = "🎉🎊"; /* комментарий */ ünï + 𝒳; // 末尾`,
  '\ufeffvar a = "\u2028\u2029";\u00a0\u3000b\u2028c\u2029d',
  r`"\ud83d\ude00"; "\ud800"; "\udc00\ud800"; "a\u{d83d}\u{de00}b"; "\u{10ffff}"; "\ud83dx"`,
  '"\\\u{1f600}\\é"; `\\\u{1f600}\\\u2028é`; \'\\\r\n\\\r\\\u2029\'',
  r`ab\u{1d4d0}c\u{65}, \u{1d4d0}; ({ \u0061: 1 }).\u{62}`,
  'l\\u0065t\na; as\\u0079nc (b); o\\u0066; ({ \\u0067et: 1, g\\u0065t() {} }); a.cl\\u0061ss; ({ cl\\u0061ss: 1 })',
  '/* 🦀 */ a /* é\n🦀 */ b // é🦀\n+ c /*\u2028*/ d',
  '/[🦀é]/u; /🦀/; /é+/v; `é${"🦀"}🦀`; a.é = {é: 1}; "\\é"',
]

export const regexps = [
  r`/a/; /a/dgimsuy; /a/v; /[/]\/[\]/]/; /(?:)/; /a|b|/; /^$\b\B/; /./s`,
  r`/a*?b+?c??d{1}?e{1,}f{1,2}/; /{/; /}/; /]/; /a{,1}/; /a{1/; /x{1}{/; /\d{2,}/`,
  r`/(a)\1/; /\1(a)/; /(a)(b)\2\3/; /\8/; /\k/; /(?<a>.)\k<a>/; /\k<a>(?<a>.)/; /(?<a>x)|(?<a>y)/; /(?:(?<a>x)|(?<a>y))\k<a>/; /(?<𝒳>.)(?<\u{61}b>.)(?<$_1>.)/u`,
  r`/(?=a)(?!b)(?<=c)(?<!d)/; /(?=a)*/; /(?!a){2}/; /(?i:a)(?-i:b)(?im-s:c)(?s-:d)/`,
  r`/\cA\c\c1[\c1\c_\c]/; /\0\00\01\377\400\x41\xg\u0041\u00g\u{41}\-\a/; /[\b\-\d-a\w]/; /[a-\d]/`,
  r`/\0\x41\u0041\u{1F600}\ud83d\ude00\ud83d\cA\t\n\v\f\r\^\$\\\.\*\+\?\(\)\[\]\{\}\|\//u; /[\b\-\cA]/u; /[^\w\s]/u; /[^]/; /[]/`,
  r`/\p{L}\P{Lu}\p{Script=Greek}\p{sc=Grek}\p{Script_Extensions=Latin}\p{scx=Latn}\p{gc=Lu}\p{General_Category=Letter}\p{ASCII}\p{Emoji_Presentation}\p{ID_Start}/u`,
  r`/\p{RGI_Emoji}[\p{Basic_Emoji}a]\P{ASCII}/v; /\p{a}\p/; /\p{Extended_Pictographic}/u; /\p{Script=Hrkt}/u`,
  r`/[[a-z]&&[aeiou]]/v; /[\w--\d]/v; /[\w--[a-z]--b]/v; /[[a-c][d-f]\q{abc|d|}]/v; /[^\q{a|b}\d]/v; /[\p{L}&&\p{ASCII}&&[a-z]]/v; /[a\&\-\!\#]/v; /[^[^a]]/v; /[\q{ab}&&\q{a}]/v; /[^\q{ab}&&a]/v`,
  r`/[\u{1F600}-\u{1F64F}]/u; /[\ud83d\ude00-\ud83d\ude4f]/u; /[a-z0-9_$]/i; /[a-]/; /[-a]/; /[\s-a]/`,
  r`/(?<year>\d{4})-(?<month>\d{2})/u; /(((((((((((a)))))))))))\11/; /(?:a(?:b(?:c)))/`,
]

export const es5 = [
  r`var a = { get b() { return 1 }, set b(v) {}, c: 1, "d": 2, 3: 4, if: 5, }; a.class; function f(x, x) { return /a/g }`,
  r`var a = { b: 1, c: 2 }; let_ = 010 + 08 + a["b"]; "\010\x41\u0041"`,
  r`for (var a in b); try {} catch (c) {} do d; while (e); var async, await, yield, let, of; var class_ = this`,
  'var a = b\nc: while (d) break c; var int = 1',
]

export const es2015 = [
  'let a = (b, c) => b; class D extends E { static f() {} *g() {} } var { h, i: [j] } = k; for (const l of m); `n${o}p`; tag`q`',
  r`var async = 1; async (a); function* g() { yield } a = { async, b() {}, async: 2 }; var await; /a/u; /b/y`,
  r`function f(a, b) { "use strict" } export_ = 1; let { x = 1 } = y; "\u{61}"; 0b1 + 0o7; a = function (b, ...c) {}`,
]
