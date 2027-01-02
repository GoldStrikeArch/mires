use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use mires_jsast::artifact::{
    Artifact, ArtifactKind, ArtifactManifest, Entry, EntryKind, RuntimeRequirement,
    ValidatedManifest, VerifiedManifest, ARTIFACT_SCHEMA,
};
use mires_object::item::FORMAT_VERSION;
use mires_object::jir::JIR_SCHEMA;
use mires_object::jslex::TokenKind;

use crate::runtime_shim;

use super::bundle::{
    collect_reassigned_rt_bindings, emit_full_shim_from, emit_minimal_shim_from, rewrite_rt_refs,
    try_arrow_to_function,
};
use super::elide::{
    find_put_boxes_block, prune_elided_branches, strip_put_boxes_block, ELIDED_SPECIALIZATIONS,
};
use super::mangle::{
    collect_mangle_tokens, mangle_shim_function_locals, mangle_shim_top_level, minify_shim_js,
    MangleScope,
};
use super::*;

fn set(names: &[&str]) -> BTreeSet<String> {
    names.iter().map(|s| (*s).to_owned()).collect()
}

fn temp_dir(tag: &str) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "mires-link-runtime-emit-{tag}-{}-{id}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

#[test]
fn script_mode_emits_transitive_closure_in_declaration_order() {
    let out = emit_minimal_shim(
        &set(&["js_catch_unwind", "js_panic_error"]),
        RuntimeFormat::Script,
    )
    .expect("emit script");
    assert!(out.starts_with(
        "// The subset of runtime/shim.js this program reaches. Generated; do not edit.\n\
         globalThis.__rt = globalThis.__rt || {};\n"
    ));
    assert!(out.ends_with('\n'));
    // js_catch_unwind transitively pulls is_abort -> _abort_errors; js_panic_error does not
    // pull abort_error (so panics are caught while compiler aborts propagate).
    let pos_abort_errors = out
        .find("globalThis.__rt._abort_errors =")
        .expect("_abort_errors");
    let pos_is_abort = out.find("globalThis.__rt.is_abort =").expect("is_abort");
    let pos_panic = out
        .find("globalThis.__rt.js_panic_error =")
        .expect("js_panic_error");
    let pos_catch = out
        .find("globalThis.__rt.js_catch_unwind =")
        .expect("js_catch_unwind");
    assert!(pos_abort_errors < pos_is_abort);
    assert!(pos_is_abort < pos_panic);
    assert!(pos_panic < pos_catch);
    assert!(!out.contains("globalThis.__rt.abort_error ="));
    assert!(!out.contains("globalThis.__rt.js_abort ="));
}

#[test]
fn esm_module_mode_applies_lexical_transform_and_elisions() {
    let out = emit_minimal_shim(
        &set(&["_put", "tail_slice", "slice_from_parts"]),
        RuntimeFormat::EsmModule,
    )
    .expect("emit esm");
    // No global mutation of __rt.
    assert!(!out.contains("globalThis.__rt."));
    // Dead-feature elisions kick in when triggers (box/retype_rc/_bv_enable/_element_view/_register) are absent.
    assert!(out.contains("const $rt__boxes = null;"), "{out}");
    assert!(out.contains("const $rt__bv = null;"), "{out}");
    assert!(out.contains("const $rt__element_view_of = null;"), "{out}");
    assert!(!out.contains("$rt__flatten_view"), "{out}");
    assert!(out.contains("const $rt__blocks = null;"), "{out}");
    assert!(
        out.contains("function $rt__blk_get() { return undefined; }"),
        "{out}"
    );
    assert!(
        out.contains("function $rt__heap_block() { return undefined; }"),
        "{out}"
    );
    assert!(
        out.contains(
            "function $rt_tail_slice(record, key, len, bo) { if (record === null || typeof record !== \"object\") return $rt_slice_from_parts(record, len); if (record.$b !== undefined && record.$o !== undefined && record.$s !== undefined) return $rt_slice_from_parts(bo !== undefined && bo > 0 ? { $b: record.$b, $o: record.$o + bo, $s: record.$s } : record, len); const tail = record[key]; if (tail === undefined && len === 0) return { $b: $rt__field_view(record, key, bo, true), $o: 0, $l: 0 }; return { $b: tail, $o: 0, $l: len }; }"
        ),
        "{out}"
    );
    // `_put`'s `_boxes.set` branch was stripped.
    assert!(!out.contains("$rt__boxes.set("), "{out}");
    assert!(out.contains("export {\n"), "{out}");
    assert!(out.contains("  $rt_tail_slice as tail_slice,\n"), "{out}");
    assert!(
        out.contains("  $rt_slice_from_parts as slice_from_parts,\n"),
        "{out}"
    );

    // Repeated `new Error("mires: ...)` sites (>=2) are factored into `$rt_err`.
    let with_errs = emit_minimal_shim(
        &set(&["slice_from_parts", "unproject"]),
        RuntimeFormat::EsmModule,
    )
    .expect("emit esm with repeated errors");
    assert!(
        with_errs.contains("function $rt_err(m) { return new Error(\"mires: \" + m); }"),
        "{with_errs}"
    );
    assert!(with_errs.contains("$rt_err("), "{with_errs}");

    // Empty ESM module emits `export {};`.
    let empty = emit_minimal_shim(&BTreeSet::new(), RuntimeFormat::EsmModule).expect("empty esm");
    assert!(empty.ends_with("export {};\n"), "{empty}");
}

#[test]
fn esm_module_mode_keeps_features_when_triggers_are_reachable() {
    let out = emit_minimal_shim(
        &set(&[
            "box",
            "_bv_enable",
            "_element_view",
            "_register",
            "retype_rc",
            "_put",
        ]),
        RuntimeFormat::EsmModule,
    )
    .expect("emit full-featured esm");
    assert!(!out.contains("const $rt__boxes = null;"));
    assert!(!out.contains("const $rt__bv = null;"));
    assert!(!out.contains("const $rt__element_view_of = null;"));
    assert!(!out.contains("const $rt__blocks = null;"));
    assert!(!out.contains("function $rt__blk_get() { return undefined; }"));
    assert!(out.contains("$rt__boxes.set("));
}

#[test]
fn inline_prelude_binds_only_direct_members_and_empty_is_empty() {
    let empty =
        emit_minimal_shim(&BTreeSet::new(), RuntimeFormat::InlinePrelude).expect("empty inline");
    assert!(empty.is_empty());

    let out = emit_minimal_shim(
        &set(&["js_catch_unwind", "js_now_ms"]),
        RuntimeFormat::InlinePrelude,
    )
    .expect("inline prelude");
    assert!(out.ends_with('\n'));
    assert!(!out.contains("export "));
    assert!(!out.contains("globalThis.__rt."));
    // Transitive dependencies exist lexically as `$rt_*`...
    assert!(out.contains("function $rt__abort_errors()"), "{out}");
    assert!(out.contains("function $rt_is_abort(error)"), "{out}");
    assert!(out.contains("$rt_is_abort(e)"), "{out}");
    // ...while `const __rt` binds ONLY the directly requested members.
    let last_line = out.lines().last().expect("const __rt line");
    assert_eq!(
        last_line,
        "const __rt = { js_now_ms: $rt_js_now_ms, js_catch_unwind: $rt_js_catch_unwind };"
    );
}

#[test]
fn rewrite_rt_refs_skips_strings_comments_and_non_boundaries() {
    let input = r#"
const a = "__rt.in_double";
const b = 'globalThis.__rt.in_single';
const c = "escaped \" __rt.still_double \" end";
const d = 'escaped \' globalThis.__rt.still_single \' end';
// __rt.in_line_comment globalThis.__rt.also_line
/* __rt.in_block_comment
   globalThis.__rt.also_block */
const tpl = `__rt.in_tpl ${__rt.in_tpl_expr} globalThis.__rt.also_tpl`;
const re = /__rt.in_regex/;
const e = foo__rt.nope + obj.__rt.nope2 + obj.globalThis.__rt.nope3 + obj?.__rt.nope4;
const f = __rt.yes1(globalThis.__rt.yes2, (__rt.yes3), [...__rt.yes4]);
"#;
    let rewritten = rewrite_rt_refs(input);
    assert!(rewritten.contains("\"__rt.in_double\""));
    assert!(rewritten.contains("'globalThis.__rt.in_single'"));
    assert!(rewritten.contains("\"escaped \\\" __rt.still_double \\\" end\""));
    assert!(rewritten.contains("'escaped \\' globalThis.__rt.still_single \\' end'"));
    assert!(rewritten.contains("// __rt.in_line_comment globalThis.__rt.also_line"));
    assert!(rewritten.contains("/* __rt.in_block_comment\n   globalThis.__rt.also_block */"));
    assert!(
        rewritten.contains("`__rt.in_tpl ${$rt_in_tpl_expr} globalThis.__rt.also_tpl`"),
        "{rewritten}"
    );
    assert!(
        rewritten.contains("const re = /__rt.in_regex/;"),
        "{rewritten}"
    );
    assert!(
        rewritten.contains(
            "foo__rt.nope + obj.__rt.nope2 + obj.globalThis.__rt.nope3 + obj?.__rt.nope4"
        ),
        "{rewritten}"
    );
    assert!(
        rewritten.contains("const f = $rt_yes1($rt_yes2, ($rt_yes3), [...$rt_yes4]);"),
        "{rewritten}"
    );
}

#[test]
fn missing_member_reports_clear_error() {
    let err = emit_minimal_shim(
        &set(&["no_such_helper", "js_log_i32"]),
        RuntimeFormat::EsmModule,
    )
    .expect_err("must fail");
    assert!(
        matches!(&err, RuntimeEmitError::MissingMembers(missing) if missing == &vec!["no_such_helper".to_owned()]),
        "expected MissingMembers, got {err:?}"
    );
    assert!(err.to_string().contains("no_such_helper"), "{err}");
}

#[test]
fn emit_full_shim_includes_new_std_helpers() {
    let script = emit_full_shim(false);
    let esm = emit_full_shim(true);
    for helper in [
        "js_eprint_str",
        "js_panic_error",
        "js_now_ms",
        "js_epoch_ms",
        "js_catch_unwind",
    ] {
        assert!(
            script.contains(&format!("globalThis.__rt.{helper} =")),
            "missing {helper} in script full shim"
        );
        assert!(
            esm.contains(&format!("  $rt_{helper} as {helper},")),
            "missing {helper} export in ESM full shim"
        );
    }
}

#[test]
fn emit_runtime_from_manifest_round_trips_and_verifies() {
    for (module, full) in [(true, false), (false, false), (true, true)] {
        let dir = temp_dir(if module { "esm" } else { "script" });
        let program_name = "prog.js";
        let program_js = if module {
            "import * as __rt from \"./shim.js\";\nexport function main() { __rt.js_catch_unwind(() => __rt.js_panic_error(\"boom\"), 0); }\n"
        } else {
            "function main() { __rt.js_catch_unwind(() => __rt.js_panic_error(\"boom\"), 0); }\n"
        };
        fs::write(dir.join(program_name), program_js.as_bytes()).expect("write program");

        let direct = set(&["js_catch_unwind", "js_panic_error"]);
        let closure = runtime_shim::helper_closure(&direct);
        let mut program_artifact = Artifact::new(ArtifactKind::Program, program_js.as_bytes());
        program_artifact.items.insert("export:main".to_owned());
        program_artifact.exports.insert("main".to_owned());
        if module {
            program_artifact
                .imports
                .insert("./shim.js".to_owned(), None);
        }
        program_artifact.runtime = Some(RuntimeRequirement {
            module: module.then(|| "./shim.js".to_owned()),
            source_sha256: runtime_shim::runtime_source_sha256(),
            direct,
            closure,
            external: BTreeSet::new(),
            artifact: None,
        });

        let manifest = ArtifactManifest {
            schema: ARTIFACT_SCHEMA,
            object_format: FORMAT_VERSION,
            jir_schema: JIR_SCHEMA,
            semantic_policy: "faithful".to_owned(),
            syntax_ceiling: "latest".to_owned(),
            entries: BTreeMap::from([(
                "program".to_owned(),
                Entry {
                    kind: EntryKind::Entry,
                    program: program_name.to_owned(),
                    roots: BTreeMap::from([("main".to_owned(), "export:main".to_owned())]),
                },
            )]),
            artifacts: BTreeMap::from([(program_name.to_owned(), program_artifact)]),
            react: None,
        };
        let manifest_path = dir.join("prog.js.artifacts.json");
        ValidatedManifest::validate(manifest)
            .expect("validate manifest")
            .write(&manifest_path)
            .expect("write manifest");

        let out_path = dir.join("shim.js");
        emit_runtime_from_manifest_with_options(
            &manifest_path,
            &out_path,
            EmitRuntimeOptions {
                module,
                full,
                minify: false,
            },
        )
        .expect("emit_runtime_from_manifest");

        let reloaded = VerifiedManifest::read_and_verify(&manifest_path, &dir)
            .expect("read and verify updated manifest");

        let prog = &reloaded.manifest().artifacts[program_name];
        let rt = prog.runtime.as_ref().expect("program runtime requirement");
        assert_eq!(rt.artifact.as_deref(), Some("shim.js"));
        if module {
            assert_eq!(
                prog.imports.get("./shim.js").and_then(Option::as_deref),
                Some("shim.js")
            );
        }
        let rt_artifact = &reloaded.manifest().artifacts["shim.js"];
        assert_eq!(rt_artifact.kind, ArtifactKind::Runtime);
        if module {
            assert!(rt_artifact.exports.contains("js_catch_unwind"));
            assert!(rt_artifact.exports.contains("js_panic_error"));
            assert!(rt_artifact.exports.contains("is_abort"));
            assert!(rt_artifact.exports.contains("_abort_errors"));
            if full {
                assert!(rt_artifact.exports.contains("js_now_ms"));
            } else {
                assert!(!rt_artifact.exports.contains("js_now_ms"));
            }
        } else {
            assert!(rt_artifact.exports.is_empty());
        }

        // Mismatched module mode must fail cleanly with a typed RuntimeEmitError.
        let mismatch = emit_runtime_from_manifest_with_options(
            &manifest_path,
            &out_path,
            EmitRuntimeOptions {
                module: !module,
                full: false,
                minify: false,
            },
        );
        assert!(
            matches!(
                mismatch,
                Err(RuntimeEmitError::ModuleModeMismatch { ref artifact }) if artifact == program_name
            ),
            "module mode mismatch must fail with ModuleModeMismatch, got {mismatch:?}"
        );

        // Output colliding with the program artifact or escaping the package must fail cleanly.
        let collision = emit_runtime_from_manifest_with_options(
            &manifest_path,
            &dir.join(program_name),
            EmitRuntimeOptions {
                module,
                full: false,
                minify: false,
            },
        );
        let collision_err = collision.expect_err("collision must fail");
        assert!(
            matches!(collision_err, RuntimeEmitError::OutputCollision),
            "expected OutputCollision, got {collision_err:?}"
        );
        assert!(collision_err
            .to_string()
            .contains("collides with a compiler artifact"));
        let outside = emit_runtime_from_manifest_with_options(
            &manifest_path,
            &dir.parent().expect("temp parent").join("outside-shim.js"),
            EmitRuntimeOptions {
                module,
                full: false,
                minify: false,
            },
        );
        let outside_err = outside.expect_err("escape must fail");
        assert!(
            matches!(outside_err, RuntimeEmitError::InvalidOutputPath(_)),
            "expected InvalidOutputPath, got {outside_err:?}"
        );
        assert!(outside_err
            .to_string()
            .contains("inside the artifact package"));

        let _ = fs::remove_dir_all(&dir);
    }
}

#[test]
fn minify_shim_js_preserves_strings_templates_regexes_and_asi() {
    let src = r#"
// Header comment that should vanish.
const re = /^[1-9]\d*$/;
/* multi-line
   block comment */
function demo(x, y) {
  const s = "a // not a comment /* nope */";
  const t = `nested ${`inner ${x + +y}`} end`;
  return re.test(s) ? x - -y : t.replace(/\//g, "_");
}
const a = 1
const b = 2
export { demo as demo, a as a, b as b, };
"#;
    let min = minify_shim_js(src);
    assert!(!min.contains("Header comment"), "{min}");
    assert!(!min.contains("block comment"), "{min}");
    assert!(min.contains("\"a // not a comment /* nope */\""), "{min}");
    assert!(min.contains("`nested ${`inner ${x+ +y}`} end`"), "{min}");
    assert!(min.contains("/^[1-9]\\d*$/"), "{min}");
    assert!(min.contains(".replace(/\\//g,\"_\")"), "{min}");
    assert!(min.contains("x- -y"), "{min}");
    assert!(min.contains("const a=1\nconst b=2"), "{min}");
    assert!(
        min.contains("export{demo as demo,a as a,b as b,};"),
        "{min}"
    );
}

#[test]
fn minified_full_shim_parses_and_exports_match_unminified_in_node() {
    let dir = temp_dir("minified-full");
    let full_esm = emit_full_shim_from(runtime_shim::shim(), true, false);
    let min_esm = emit_full_shim_from(runtime_shim::shim(), true, true);
    let min_script = emit_full_shim_from(runtime_shim::shim(), false, true);

    assert!(
        min_esm.source.len() * 100 < full_esm.source.len() * 62,
        "expected minified+mangled ESM shim to shrink by >38%: raw={} min={}",
        full_esm.source.len(),
        min_esm.source.len()
    );
    assert!(
        !min_esm.source.contains("$rt__element_view_of"),
        "internal $rt_* identifiers should be mangled in release ESM shim"
    );
    assert!(
        !min_esm.source.contains("_bstr_sub_propagate"),
        "internal _* top-level helper names should be mangled in release ESM shim"
    );
    assert_eq!(min_esm.names, full_esm.names);

    let full_path = dir.join("full.mjs");
    let min_path = dir.join("min.mjs");
    let script_path = dir.join("min.js");
    fs::write(&full_path, &full_esm.source).expect("write full.mjs");
    fs::write(&min_path, &min_esm.source).expect("write min.mjs");
    fs::write(&script_path, &min_script.source).expect("write min.js");

    let check = format!(
        "import * as full from {full:?};\n\
         import * as min from {min:?};\n\
         const fk = Object.keys(full).sort();\n\
         const mk = Object.keys(min).sort();\n\
         if (JSON.stringify(fk) !== JSON.stringify(mk)) throw new Error('export mismatch');\n\
         let caught = null;\n\
         try {{ min.js_panic_error('boom'); }} catch (e) {{ caught = e; }}\n\
         if (!caught || !String(caught.message).includes('boom')) throw new Error('panic helper failed');\n",
        full = format!("file://{}", full_path.display()),
        min = format!("file://{}", min_path.display()),
    );
    let check_path = dir.join("check.mjs");
    fs::write(&check_path, check).expect("write check.mjs");

    let status = std::process::Command::new("node")
        .arg(&check_path)
        .status()
        .expect("spawn node for ESM shim check");
    assert!(
        status.success(),
        "minified ESM shim failed node import check"
    );

    let script_status = std::process::Command::new("node")
        .arg("--check")
        .arg(&script_path)
        .status()
        .expect("spawn node --check for script shim");
    assert!(
        script_status.success(),
        "minified script shim failed node --check"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn emit_runtime_from_manifest_minified_round_trips_and_verifies() {
    let dir = temp_dir("manifest-min");
    let program_name = "prog.mjs";
    let program_js = "import * as __rt from \"./shim.mjs\";\nexport function main() { return __rt.bstr_bytes(\"hi\"); }\n";
    fs::write(dir.join(program_name), program_js.as_bytes()).expect("write prog.mjs");

    let direct = set(&["bstr_bytes"]);
    let closure = runtime_shim::helper_closure(&direct);
    let mut program_artifact = Artifact::new(ArtifactKind::Program, program_js.as_bytes());
    program_artifact.items.insert("export:main".to_owned());
    program_artifact.exports.insert("main".to_owned());
    program_artifact
        .imports
        .insert("./shim.mjs".to_owned(), None);
    program_artifact.runtime = Some(RuntimeRequirement {
        module: Some("./shim.mjs".to_owned()),
        source_sha256: runtime_shim::runtime_source_sha256(),
        direct,
        closure,
        external: BTreeSet::new(),
        artifact: None,
    });
    let manifest = ArtifactManifest {
        schema: ARTIFACT_SCHEMA,
        object_format: FORMAT_VERSION,
        jir_schema: JIR_SCHEMA,
        semantic_policy: "faithful".to_owned(),
        syntax_ceiling: "latest".to_owned(),
        entries: BTreeMap::from([(
            "program".to_owned(),
            Entry {
                kind: EntryKind::Entry,
                program: program_name.to_owned(),
                roots: BTreeMap::from([("main".to_owned(), "export:main".to_owned())]),
            },
        )]),
        artifacts: BTreeMap::from([(program_name.to_owned(), program_artifact)]),
        react: None,
    };
    let manifest_path = dir.join("prog.mjs.artifacts.json");
    ValidatedManifest::validate(manifest)
        .expect("validate manifest")
        .write(&manifest_path)
        .expect("write manifest");

    let out_path = dir.join("shim.mjs");
    emit_runtime_from_manifest_with_options(
        &manifest_path,
        &out_path,
        EmitRuntimeOptions {
            module: true,
            full: false,
            minify: true,
        },
    )
    .expect("emit minified runtime from manifest");

    let minified_text = fs::read_to_string(&out_path).expect("read shim.mjs");
    let unminified_text =
        emit_minimal_shim(&set(&["bstr_bytes"]), RuntimeFormat::EsmModule).unwrap();
    assert!(
        minified_text.len() < unminified_text.len(),
        "expected minified manifest shim to be smaller than unminified"
    );
    assert!(!minified_text.contains("// The subset of runtime/shim.js"));

    VerifiedManifest::read_and_verify(&manifest_path, &dir)
        .expect("verify manifest with minified shim");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn mangled_inline_prelude_and_esm_helpers_execute_in_node() {
    let dir = temp_dir("mangled-exec");
    let direct = set(&[
        "alloc",
        "dealloc",
        "bstr_in",
        "bstr_out",
        "bstr_bytes",
        "box",
    ]);
    let inline = emit_minimal_shim_with_options(
        &direct,
        RuntimeFormat::InlinePrelude,
        RuntimeBundleOptions {
            minify: true,
            ..RuntimeBundleOptions::default()
        },
    )
    .expect("emit minified inline prelude");
    assert!(
        !inline.contains("$rt_alloc"),
        "expected InlinePrelude internal $rt_* bindings to be mangled: {inline}"
    );
    assert!(
        inline.contains("const __rt={"),
        "expected InlinePrelude __rt binding object: {inline}"
    );

    let check_inline = format!(
        "{inline}\n\
         const bs = __rt.bstr_in('héllo mires 🌍');\n\
         const roundtrip = __rt.bstr_out(bs);\n\
         if (roundtrip !== 'héllo mires 🌍') throw new Error('bstr roundtrip failed: ' + roundtrip);\n\
         const bytes = __rt.bstr_bytes(bs);\n\
         if (bytes.$l !== 17) throw new Error('bstr_bytes len failed: ' + bytes.$l);\n\
         const ptr = __rt.alloc(16, 4);\n\
         __rt.dealloc(ptr, 16, 4);\n\
         const obj = {{ x: 42 }};\n\
         const b = __rt.box(obj);\n\
         if (b.$b[b.$o] !== obj) throw new Error('box failed');\n"
    );
    let inline_path = dir.join("inline.mjs");
    fs::write(&inline_path, check_inline).expect("write inline.mjs");

    let status = std::process::Command::new("node")
        .arg(&inline_path)
        .status()
        .expect("spawn node for inline prelude check");
    assert!(status.success(), "mangled inline prelude failed in node");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn nv_box_track_slot_without_box_keeps_boxes_sound_in_node() {
    let dir = temp_dir("nv-boxes-sound");
    let direct = set(&["nv_box_track_slot", "_put_tracked"]);
    for minify in [false, true] {
        let shim = emit_minimal_shim_with_options(
            &direct,
            RuntimeFormat::EsmModule,
            RuntimeBundleOptions {
                minify,
                ..RuntimeBundleOptions::default()
            },
        )
        .expect("emit nv_box_track_slot shim");
        assert!(
            !shim.contains("const $rt__boxes = null;"),
            "nv_box_track_slot must not elide _boxes to null (minify={minify})"
        );
        let shim_path = dir.join(format!("shim_{minify}.mjs"));
        fs::write(&shim_path, &shim).expect("write shim");
        let check_path = dir.join(format!("check_{minify}.mjs"));
        fs::write(
            &check_path,
            format!(
                "import * as __rt from {url:?};\n\
                 const buf = [null];\n\
                 const obj = {{ v: 7 }};\n\
                 __rt.nv_box_track_slot(buf, 0, obj);\n\
                 if (buf[0] !== obj) throw new Error('slot write failed');\n\
                 __rt._put_tracked(buf, 0, {{ v: 9 }});\n\
                 if (buf[0].v !== 9) throw new Error('_put_tracked failed');\n",
                url = format!("file://{}", shim_path.display()),
            ),
        )
        .expect("write check");
        let status = std::process::Command::new("node")
            .arg(&check_path)
            .status()
            .expect("spawn node");
        assert!(
            status.success(),
            "nv_box_track_slot failed in node (minify={minify})"
        );
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn minified_minimal_shim_prunes_dead_feature_branches_and_unreachable_tables() {
    let dir = temp_dir("prune-dead-features");
    let direct = set(&["ptr_eq", "copy", "unwindow"]);
    let unmin = emit_minimal_shim_from(
        runtime_shim::shim(),
        &direct,
        RuntimeFormat::EsmModule,
        false,
    )
    .expect("emit unminified shim");
    let emitted = emit_minimal_shim_from(
        runtime_shim::shim(),
        &direct,
        RuntimeFormat::EsmModule,
        true,
    )
    .expect("emit pruned minimal shim");

    // Dead feature tables whose writers are absent must be pruned from exports.
    for dead in [
        "_chunk_view_of",
        "_field_view_of",
        "_fm_of",
        "_live_addrs",
        "_offset0_of",
        "_pod_elem_view_of",
        "_pod_unbyte_of",
        "_pod_unelem_of",
        "_pod_view_of",
        "_sign_view_of",
        "_split_of",
        "_split_init",
        "_unbyte_elem_of",
        "_unelem_elem_of",
        "_blocks",
    ] {
        assert!(
            !emitted.names.iter().any(|n| n == dead),
            "expected dead feature helper `{dead}` to be pruned from minified shim exports: {:?}",
            emitted.names
        );
    }
    assert!(
        emitted.source.len() < unmin.source.len() / 2,
        "expected pruned+minified shim to shrink by >50%: unmin={} min={}",
        unmin.source.len(),
        emitted.source.len()
    );

    // Verify the pruned shim parses and executes ptr_eq / copy / unwindow cleanly in Node.
    let shim_path = dir.join("pruned.mjs");
    fs::write(&shim_path, &emitted.source).expect("write pruned.mjs");
    let check_path = dir.join("check.mjs");
    fs::write(
        &check_path,
        format!(
            "import * as __rt from {url:?};\n\
             const arr = [1, 2, 3, 4];\n\
             const p0 = {{ $b: arr, $o: 0 }};\n\
             const p2 = {{ $b: arr, $o: 2 }};\n\
             if (!__rt.ptr_eq(p0, {{ $b: arr, $o: 0 }})) throw new Error('ptr_eq eq failed');\n\
             if (__rt.ptr_eq(p0, p2)) throw new Error('ptr_eq neq failed');\n\
             __rt.copy(p2, p0, 2);\n\
             if (arr[2] !== 1 || arr[3] !== 2) throw new Error('copy failed: ' + arr);\n",
            url = format!("file://{}", shim_path.display()),
        ),
    )
    .expect("write check.mjs");
    let status = std::process::Command::new("node")
        .arg(&check_path)
        .status()
        .expect("spawn node");
    assert!(status.success(), "pruned minimal shim failed in node");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn pruned_inline_prelude_preserves_lexical_helper_owners_like_arm_bstr_memo() {
    let dir = temp_dir("pruned_lexical_owner");
    let direct = set(&["bstr_bytes", "bstr_of", "ptr_eq"]);
    let emitted = emit_minimal_shim_from(
        runtime_shim::shim(),
        &direct,
        RuntimeFormat::InlinePrelude,
        true,
    )
    .expect("emit pruned inline prelude");
    assert!(
        emitted.names.iter().any(|n| n == "_bstr_memo"),
        "pruning must retain `_bstr_memo` (owner of `_arm_bstr_memo` / `_bstr_memo_put`): {:?}",
        emitted.names
    );
    let check_path = dir.join("check.mjs");
    fs::write(
        &check_path,
        format!(
            "{}\n\
             const rec = __rt.bstr_bytes('hello world');\n\
             if (rec.$l !== 11) throw new Error('bad len: ' + rec.$l);\n\
             const back = __rt.bstr_of(rec.$b, 0, rec.$l);\n\
             if (back !== 'hello world') throw new Error('bad roundtrip: ' + back);\n",
            emitted.source,
        ),
    )
    .expect("write check.mjs");
    let status = std::process::Command::new("node")
        .arg(&check_path)
        .status()
        .expect("spawn node");
    assert!(status.success(), "pruned inline prelude failed in node");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn v6_track_1a_addr_diff_bstr_bytes_const_and_bsub_prop_pruning() {
    let dir = temp_dir("v6_track_1a");
    // 1. Minified `bstr_sub` without `bstr_bytes` must prune `_bsub_prop`.
    let sub_only = emit_minimal_shim_from(
        runtime_shim::shim(),
        &set(&["bstr_sub", "bstr_sub_from"]),
        RuntimeFormat::EsmModule,
        true,
    )
    .expect("emit minified bstr_sub shim");
    assert!(
        !sub_only.names.iter().any(|n| n == "_bsub_prop"),
        "expected `_bsub_prop` to be pruned when `bstr_bytes` is absent: {:?}",
        sub_only.names
    );

    // 2. `addr_diff` and `bstr_bytes_const` minify and execute cleanly in Node.
    let emitted = emit_minimal_shim_from(
        runtime_shim::shim(),
        &set(&["addr_diff", "bstr_bytes_const", "detach_str_memo"]),
        RuntimeFormat::InlinePrelude,
        true,
    )
    .expect("emit minified v6 helpers");
    assert!(
        !emitted.names.iter().any(|n| n == "_bstr_memo"),
        "`bstr_bytes_const` must not pull `_bstr_memo`: {:?}",
        emitted.names
    );
    let check_path = dir.join("check.mjs");
    fs::write(
        &check_path,
        format!(
            "{}\n\
             const buf = new Uint8Array(16);\n\
             if (__rt.addr_diff({{ $b: buf, $o: 12 }}, {{ $b: buf, $o: 3 }}) !== 9) throw new Error('addr_diff failed');\n\
             const arr = [{{}}, {{}}, {{}}, {{}}, {{}}];\n\
             if (__rt.addr_diff({{ $b: arr, $o: 4 }}, {{ $b: arr, $o: 1 }}, 12) !== 36) throw new Error('addr_diff es failed');\n\
             const c = __rt.bstr_bytes_const('hello');\n\
             if (c.$l !== 5 || c.$b[0] !== 104) throw new Error('bstr_bytes_const failed');\n\
             const det = __rt.detach_str_memo(c);\n\
             if (det.$b === c.$b) throw new Error('detach_str_memo failed');\n",
            emitted.source,
        ),
    )
    .expect("write check.mjs");
    let status = std::process::Command::new("node")
        .arg(&check_path)
        .status()
        .expect("spawn node");
    assert!(
        status.success(),
        "v6 track 1a inline prelude failed in node"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn v6_track_2c_tail_ref_elision_and_typed_blk_helpers_execute_in_node() {
    let dir = temp_dir("v6_track_2c");

    // 1. `tail_ref` without any `_boxes` readers elides `_boxes.set` and `_boxes`.
    let tail_only = emit_minimal_shim_from(
        runtime_shim::shim(),
        &set(&["tail_ref", "tail_slice"]),
        RuntimeFormat::EsmModule,
        true,
    )
    .expect("emit tail_ref without _boxes readers");
    assert!(
        !tail_only.names.iter().any(|n| n == "_boxes"),
        "expected `_boxes` to be pruned for tail_ref without readers: {:?}",
        tail_only.names
    );
    let tail_ref_id = tail_only
        .source
        .rsplit_once(" as tail_ref")
        .and_then(|(before, _)| before.rsplit(['{', ',', ' ']).next())
        .expect("tail_ref export binding");
    let tail_ref_decl = format!("function {tail_ref_id}(");
    let tail_ref_start = tail_only
        .source
        .find(&tail_ref_decl)
        .expect("specialized tail_ref decl");
    let tail_ref_end = tail_only.source[tail_ref_start..]
        .find('\n')
        .map_or(tail_only.source.len(), |off| tail_ref_start + off);
    assert!(
        !tail_only.source[tail_ref_start..tail_ref_end].contains(".set("),
        "expected specialized tail_ref to omit WeakMap.set:\n{}",
        &tail_only.source[tail_ref_start..tail_ref_end]
    );

    // 2. `tail_ref` WITH a `_boxes` reader (`ptr_eq` or `retype_rc`) keeps `_boxes` alive.
    let tail_with_rc = emit_minimal_shim_from(
        runtime_shim::shim(),
        &set(&["retype_rc", "tail_ref", "tail_slice"]),
        RuntimeFormat::EsmModule,
        true,
    )
    .expect("emit tail_ref with retype_rc");
    assert!(
        tail_with_rc.names.iter().any(|n| n == "_boxes"),
        "expected `_boxes` to stay live when retype_rc is present"
    );
    assert!(
        !tail_with_rc.source.contains("const $rt__boxes = null;"),
        "expected `_boxes` not to be nulled when retype_rc is present"
    );

    // 3. `t_box_new_blk` / `t_alloc_ta_blk` / `t_alloc_arr_blk` keep `_blocks` alive
    //    while allowing `_boxes` to elide, and `dealloc` prunes unused `_scalar_view_of`.
    let blk_untracked = emit_minimal_shim_from(
        runtime_shim::shim(),
        &set(&[
            "t_box_new_blk",
            "t_alloc_ta_blk",
            "t_alloc_arr_blk",
            "t_realloc_ta_checked",
            "t_dealloc_maybe",
            "dealloc",
        ]),
        RuntimeFormat::InlinePrelude,
        true,
    )
    .expect("emit untracked t_*_blk helpers");
    assert!(
        blk_untracked.names.iter().any(|n| n == "_blocks"),
        "t_*_blk helpers must keep `_blocks` alive"
    );
    assert!(
        !blk_untracked.source.contains("const $rt__blocks = null;"),
        "t_*_blk helpers must not null `_blocks`"
    );
    assert!(
        !blk_untracked.names.iter().any(|n| n == "_boxes"),
        "untracked t_*_blk helpers must not retain `_boxes`: {:?}",
        blk_untracked.names
    );
    assert!(
        !blk_untracked.names.iter().any(|n| n == "_scalar_view_of"),
        "dealloc/t_dealloc_maybe without `_scalar_view` must prune `_scalar_view_of`: {:?}",
        blk_untracked.names
    );

    // 4. `t_box_new_blk_tracked` keeps BOTH `_blocks` and `_boxes` alive and runs in Node.
    let blk_tracked = emit_minimal_shim_from(
        runtime_shim::shim(),
        &set(&[
            "t_box_new_blk",
            "t_box_new_blk_tracked",
            "t_alloc_ta_blk",
            "t_alloc_arr_blk",
            "t_realloc_ta_checked",
            "t_dealloc_maybe",
            "dealloc",
            "ptr_eq",
        ]),
        RuntimeFormat::InlinePrelude,
        true,
    )
    .expect("emit tracked t_*_blk helpers");
    assert!(
        blk_tracked.names.iter().any(|n| n == "_boxes"),
        "t_box_new_blk_tracked must retain `_boxes`"
    );
    assert!(
        !blk_tracked.source.contains("const $rt__boxes = null;"),
        "t_box_new_blk_tracked must not null `_boxes`"
    );
    let check_path = dir.join("check.mjs");
    fs::write(
        &check_path,
        format!(
            "{}\n\
             const b1 = __rt.t_box_new_blk(42, 4, 'u32');\n\
             if (b1.$b[0] !== 42) throw new Error('t_box_new_blk value');\n\
             __rt.t_dealloc_maybe(b1);\n\
             const obj = {{ a: 7 }};\n\
             const b2 = __rt.t_box_new_blk_tracked(obj, 8);\n\
             if (!__rt.ptr_eq(b2, obj)) throw new Error('t_box_new_blk_tracked ptr_eq');\n\
             __rt.dealloc(b2, 8, 8);\n\
             const ta = __rt.t_alloc_ta_blk(4, 4, 'u32');\n\
             ta.$b[0] = 99;\n\
             const grown = __rt.t_realloc_ta_checked(ta, 4, 8, 4);\n\
             if (grown.$b[0] !== 99 || grown.$b.length !== 8) throw new Error('t_realloc_ta_checked');\n\
             __rt.dealloc(grown, 32, 4);\n\
             const arr = __rt.t_alloc_arr_blk(2, 1, 1, undefined, true);\n\
             __rt.t_dealloc_maybe(arr);\n",
            blk_tracked.source,
        ),
    )
    .expect("write check.mjs");
    let status = std::process::Command::new("node")
        .arg(&check_path)
        .status()
        .expect("spawn node");
    assert!(
        status.success(),
        "v6 track 2c inline prelude failed in node"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn render_shim_emits_function_var_const_without_let_rt_bindings() {
    // Reassigned bindings (`_bv`, `_addrNext`, `_live_addrs`, `_bsub_prop`) become `var`,
    // constant tables/values (`_boxes`, `_typed_array`) become `const`, and non-reassigned
    // arrows (`bstr_bytes_const`, `sfp`, `is_abort`, `_put`) become hoisted `function`s.
    let out = emit_minimal_shim(
        &set(&[
            "box",
            "_bv_enable",
            "resolve_addr",
            "bstr_bytes",
            "bstr_bytes_const",
            "sfp",
            "is_abort",
            "_put",
            "_typed_array",
        ]),
        RuntimeFormat::EsmModule,
    )
    .expect("emit esm");

    assert!(
        !out.contains("let $rt_"),
        "no emitted `$rt_*` member should remain a TDZ `let` binding:\n{out}"
    );
    assert!(out.contains("var $rt__bv = null;"), "{out}");
    assert!(out.contains("var $rt__addrNext = 4096;"), "{out}");
    assert!(out.contains("var $rt__live_addrs = null;"), "{out}");
    assert!(out.contains("var $rt__bsub_prop = null;"), "{out}");
    assert!(out.contains("const $rt__boxes = {"), "{out}");
    assert!(out.contains("const $rt__typed_array ="), "{out}");
    assert!(out.contains("function $rt_bstr_bytes_const(s) {"), "{out}");
    assert!(
        out.contains("function $rt_sfp(p, len) { return p &&"),
        "{out}"
    );
    assert!(out.contains("function $rt_is_abort(error) {"), "{out}");
    assert!(
        out.contains("function $rt__put(buf, off, value, heap) {"),
        "{out}"
    );
}

#[test]
fn try_arrow_to_function_and_reassignment_edge_cases() {
    // Single-ident param (block + expr), default/nested-arrow params, destructuring, multiline
    // expression body (no `return\n` ASI bug), and trailing statements.
    assert_eq!(
        try_arrow_to_function("id", " x => x + 1;").as_deref(),
        Some("function $rt_id(x) { return x + 1; }")
    );
    assert_eq!(
        try_arrow_to_function("blk", " x => { return x * 2; };\nconst _h = 1;").as_deref(),
        Some("function $rt_blk(x) { return x * 2; }\nconst _h = 1;")
    );
    assert_eq!(
        try_arrow_to_function("nest", " (a = (b) => b + 1, { c }) =>\n  (d) => a(c) + d;")
            .as_deref(),
        Some("function $rt_nest(a = (b) => b + 1, { c }) { return (d) => a(c) + d; }")
    );
    assert_eq!(
        try_arrow_to_function("cmt", " (/* => */ x) => /* } */ ({ a: x });").as_deref(),
        Some("function $rt_cmt(/* => */ x) { return ({ a: x }); }")
    );
    // Reject IIFE, async arrow, and lexical `this`/`arguments`/`super`/`new.target`.
    assert!(try_arrow_to_function("iife", " ((x) => x)(1);").is_none());
    assert!(try_arrow_to_function("asfn", " async (x) => x;").is_none());
    assert!(try_arrow_to_function("uses_this", " (x) => this.y + x;").is_none());
    assert!(try_arrow_to_function("uses_args", " () => arguments.length;").is_none());
    assert!(try_arrow_to_function("uses_super", " () => super.foo();").is_none());
    assert!(try_arrow_to_function("uses_nt", " () => new.target;").is_none());
    // `this` in string/comment/property access is safe.
    assert!(try_arrow_to_function("str_this", " (o) => o.this + \"arguments\";").is_some());

    // Reassignment detection distinguishes assignments/updates from comparisons/properties.
    let mut reassigned = BTreeSet::new();
    collect_reassigned_rt_bindings(
        r#"
        const $rt_init = 0;
        if ($rt_eq == 1 || $rt_eq === 2 || $rt_neq != 3 || $rt_neq !== 4) {}
        const f = ($rt_arrow) => $rt_arrow;
        $rt_prop.x = 1;
        obj.$rt_not_me = 2;
        $rt_a = 1;
        $rt_b += 2;
        $rt_c++;
        --$rt_d;
        $rt_e ??= 3;
        "#,
        &mut reassigned,
    );
    for hit in ["a", "b", "c", "d", "e"] {
        assert!(reassigned.contains(hit), "expected `{hit}` reassigned");
    }
    for miss in ["init", "eq", "neq", "arrow", "prop", "not_me"] {
        assert!(!reassigned.contains(miss), "unexpected `{miss}` reassigned");
    }
}

#[test]
fn emit_inline_direct_prelude_omits_rt_object_avoids_forbidden_and_runs_in_node() {
    let dir = temp_dir("inline-direct");
    let direct = set(&[
        "bstr_bytes_const",
        "bstr_in",
        "bstr_out",
        "alloc",
        "dealloc",
    ]);
    let forbidden: BTreeSet<String> = ["$_a", "$_b", "$_c", "_bstr_empty"]
        .into_iter()
        .map(str::to_owned)
        .collect();
    let prelude =
        emit_inline_direct_prelude_with_box_sym(&direct, &forbidden, BoxSymMode::NonEnumerable)
            .expect("emit direct inline prelude");

    assert!(
        !prelude.source.contains("const __rt="),
        "direct prelude must omit `const __rt = {{ ... }}`:\n{}",
        prelude.source
    );
    assert!(
        !prelude.source.contains("let $rt_"),
        "direct prelude must not leave unmangled `let $rt_`:\n{}",
        prelude.source
    );
    assert_eq!(prelude.member_idents.len(), direct.len());
    for (member, ident) in &prelude.member_idents {
        assert!(
            !forbidden.contains(ident),
            "direct ident for `{member}` collided with forbidden set: `{ident}`"
        );
        assert!(
            ident.starts_with("$_"),
            "expected mangled `$_*` ident for `{member}`, got `{ident}`"
        );
    }
    assert!(
        !prelude.source.contains("_bstr_empty"),
        "forbidden helper name `_bstr_empty` must be mangled away:\n{}",
        prelude.source
    );

    let bstr_in = &prelude.member_idents["bstr_in"];
    let bstr_out = &prelude.member_idents["bstr_out"];
    let bstr_bytes_const = &prelude.member_idents["bstr_bytes_const"];
    let alloc = &prelude.member_idents["alloc"];
    let dealloc = &prelude.member_idents["dealloc"];
    let check_path = dir.join("check_direct.mjs");
    fs::write(
        &check_path,
        format!(
            "{}\n\
             const $_a = 'user_a', $_b = 'user_b', $_c = 'user_c', _bstr_empty = 99;\n\
             const bs = {bstr_in}('hello direct 🚀');\n\
             if ({bstr_out}(bs) !== 'hello direct 🚀') throw new Error('roundtrip');\n\
             const c = {bstr_bytes_const}('abc');\n\
             if (c.$l !== 3 || c.$b[0] !== 97) throw new Error('bstr_bytes_const');\n\
             const p = {alloc}(16, 4);\n\
             {dealloc}(p, 16, 4);\n\
             if ($_a !== 'user_a' || _bstr_empty !== 99) throw new Error('collision');\n",
            prelude.source,
        ),
    )
    .expect("write check_direct.mjs");
    let status = std::process::Command::new("node")
        .arg(&check_path)
        .status()
        .expect("spawn node");
    assert!(status.success(), "direct inline prelude failed in node");
    let _ = fs::remove_dir_all(&dir);
}

fn count_top_level_lets(source: &str) -> usize {
    let tokens = collect_mangle_tokens(source);
    tokens
        .iter()
        .filter(|tok| {
            tok.brace_depth == 0
                && tok.enclosing_delim.is_none()
                && tok.token.kind == TokenKind::Ident
                && tok.token.text(source) == "let"
        })
        .count()
}

#[test]
fn top_level_let_elimination_and_dead_capability_flag_folding() {
    let dir = temp_dir("zero-let-dead-flags");

    // 1. Zero top-level `let` declarations across full ESM, minimal ESM, InlinePrelude, and
    //    DirectInlinePrelude (both unminified and minified).
    let full_esm = emit_full_shim(true);
    let full_esm_min = emit_full_shim_from(runtime_shim::shim(), true, true).source;
    assert_eq!(
        count_top_level_lets(&full_esm),
        0,
        "unminified full ESM shim must have zero top-level `let` declarations"
    );
    assert_eq!(
        count_top_level_lets(&full_esm_min),
        0,
        "minified full ESM shim must have zero top-level `let` declarations"
    );
    let inline_min = emit_minimal_shim_with_options(
        &set(&[
            "alloc",
            "dealloc",
            "bstr_bytes",
            "bstr_bytes_const",
            "nstr_ascii_lower",
        ]),
        RuntimeFormat::InlinePrelude,
        RuntimeBundleOptions {
            minify: true,
            ..RuntimeBundleOptions::default()
        },
    )
    .expect("emit minified inline prelude");
    assert_eq!(
        count_top_level_lets(&inline_min),
        0,
        "minified InlinePrelude must have zero top-level `let` declarations"
    );
    let direct_prelude = emit_inline_direct_prelude_with_box_sym(
        &set(&[
            "alloc",
            "dealloc",
            "bstr_bytes",
            "bstr_bytes_const",
            "nstr_ascii_lower",
        ]),
        &BTreeSet::new(),
        BoxSymMode::NonEnumerable,
    )
    .expect("emit direct prelude");
    assert_eq!(
        count_top_level_lets(&direct_prelude.source),
        0,
        "DirectInlinePrelude must have zero top-level `let` declarations"
    );

    // 2. Dead `_has_boxed` without `box`: folded to `const` in unminified ESM and pruned along
    //    with `_boxed` in minified ESM.
    let copy_unmin =
        emit_minimal_shim(&set(&["copy"]), RuntimeFormat::EsmModule).expect("copy unmin");
    assert_eq!(count_top_level_lets(&copy_unmin), 0);
    assert!(
        copy_unmin.contains("const _has_boxed = false;"),
        "dead `_has_boxed` should become `const _has_boxed = false;`:\n{copy_unmin}"
    );
    assert!(
        !copy_unmin.contains("_has_boxed &&"),
        "dead `_has_boxed && _boxed.has(...)` guard should be folded away:\n{copy_unmin}"
    );

    let copy_min = emit_minimal_shim_from(
        runtime_shim::shim(),
        &set(&["copy"]),
        RuntimeFormat::EsmModule,
        true,
    )
    .expect("copy min");
    assert!(
        !copy_min.names.iter().any(|n| n == "_boxed"),
        "minified `copy` without `box` should prune `_boxed`: {:?}",
        copy_min.names
    );

    // 3. Dead `_has_minted_addrs` without `_addr_mint`: `alloc`/`dealloc`/`realloc` prune
    //    `_addr_release`, `_addrHeap`, and `_addrGone` completely.
    let heap_only = emit_minimal_shim_from(
        runtime_shim::shim(),
        &set(&["alloc", "dealloc", "realloc"]),
        RuntimeFormat::EsmModule,
        true,
    )
    .expect("heap only min");
    for dead in ["_addr_release", "_addrHeap", "_addrGone"] {
        assert!(
            !heap_only.names.iter().any(|n| n == dead),
            "minified alloc/dealloc/realloc without `_addr_mint` should prune `{dead}`: {:?}",
            heap_only.names
        );
    }

    // 4. Live `_has_minted_addrs` WITH `addr` stays sound and executes in Node.
    let heap_with_addr = emit_minimal_shim_from(
        runtime_shim::shim(),
        &set(&["alloc", "dealloc", "addr"]),
        RuntimeFormat::EsmModule,
        true,
    )
    .expect("heap with addr min");
    assert!(
        heap_with_addr.names.iter().any(|n| n == "_addr_release"),
        "live `_addr_mint` must keep `_addr_release`"
    );
    let shim_path = dir.join("heap_addr.mjs");
    fs::write(&shim_path, &heap_with_addr.source).expect("write heap_addr.mjs");
    let check_path = dir.join("check.mjs");
    fs::write(
        &check_path,
        format!(
            "import * as __rt from {url:?};\n\
             const p = __rt.alloc(16, 4);\n\
             const a = __rt.addr(p, 1);\n\
             if (a < 4096) throw new Error('expected minted addr >= 4096: ' + a);\n\
             __rt.dealloc(p, 16, 4);\n",
            url = format!("file://{}", shim_path.display()),
        ),
    )
    .expect("write check.mjs");
    let status = std::process::Command::new("node")
        .arg(&check_path)
        .status()
        .expect("spawn node");
    assert!(status.success(), "live `_addr_mint` shim failed in node");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn mangle_shim_function_locals_edge_cases_and_soundness() {
    let dir = temp_dir("local-mangle-edges");
    let src = r#"
const outerVal = 100;
function $rt_demo(target, offset, count) {
  let total = 0;
  for (let idx = 0; idx < count; idx++) total += target[offset + idx];
  try {
if (total < 0) throw new Error("neg");
  } catch (err) {
total = err.message.length;
  }
  const obj = {
offset: offset,
target,
get(innerTarget, propName) {
  return innerTarget[propName];
},
get prop() {
  return total;
},
  };
  return `${obj.get(obj, "offset")}:${obj.target.length}:${obj.prop}:target`;
}
function $rt_shadow_outer(arg = outerVal) {
  const outerVal = 5;
  return arg + outerVal;
}
function $rt_block_outer() {
  const before = outerVal;
  {
const outerVal = 7;
if (outerVal !== 7) return -1;
  }
  return before;
}
function $rt_labeled(limit) {
  let acc = 0;
  outerLoop: for (let step = 0; step < limit; step++) {
if (step === 2) break outerLoop;
acc += step;
  }
  return acc;
}
function $rt_destruct(rec) {
  const { alpha, beta: renamedBeta } = rec;
  let gamma = 0;
  ({ gamma = 3 } = rec);
  return alpha + renamedBeta + gamma;
}
function $rt_uses_args(firstParam) {
  return firstParam + arguments.length;
}
"#;
    let mangled = mangle_shim_function_locals(src);
    // Shorthand `target` is preserved, non-shorthand `offset`/`count`/`total`/`idx`/`err` are mangled.
    assert!(mangled.contains("function $rt_demo(target,"), "{mangled}");
    assert!(mangled.contains("target,"), "{mangled}");
    assert!(mangled.contains("offset:"), "{mangled}");
    assert!(mangled.contains("get("), "{mangled}");
    assert!(mangled.contains("get prop()"), "{mangled}");
    assert!(mangled.contains(":target`"), "{mangled}");
    assert!(!mangled.contains("innerTarget"), "{mangled}");
    assert!(!mangled.contains("propName"), "{mangled}");
    // Outer captures, labels, destructuring, and `arguments` functions stay sound.
    assert!(
        mangled.contains("arg = outerVal") || mangled.contains("a = outerVal"),
        "{mangled}"
    );
    assert!(mangled.contains("const outerVal = 5"), "{mangled}");
    assert!(mangled.contains("const outerVal = 7"), "{mangled}");
    assert!(mangled.contains("outerLoop:"), "{mangled}");
    assert!(mangled.contains("break outerLoop"), "{mangled}");
    assert!(
        mangled.contains("{ alpha, beta: renamedBeta }"),
        "{mangled}"
    );
    assert!(mangled.contains("({ gamma = 3 } = "), "{mangled}");
    assert!(
        mangled.contains("function $rt_uses_args(firstParam)"),
        "{mangled}"
    );

    // Execute both original and mangled versions in Node and verify identical outputs.
    let check_path = dir.join("check.mjs");
    fs::write(
        &check_path,
        format!(
            "function runOrig() {{\n{src}\nreturn [\n\
             $rt_demo([10, 20, 30], 1, 2),\n\
             $rt_shadow_outer(),\n\
             $rt_block_outer(),\n\
             $rt_labeled(5),\n\
             $rt_destruct({{ alpha: 1, beta: 2 }}),\n\
             $rt_uses_args(10, 99),\n\
             ]; }}\n\
             function runMangled() {{\n{mangled}\nreturn [\n\
             $rt_demo([10, 20, 30], 1, 2),\n\
             $rt_shadow_outer(),\n\
             $rt_block_outer(),\n\
             $rt_labeled(5),\n\
             $rt_destruct({{ alpha: 1, beta: 2 }}),\n\
             $rt_uses_args(10, 99),\n\
             ]; }}\n\
             const a = JSON.stringify(runOrig());\n\
             const b = JSON.stringify(runMangled());\n\
             if (a !== b) throw new Error('mismatch: ' + a + ' vs ' + b);\n",
        ),
    )
    .expect("write check.mjs");
    let status = std::process::Command::new("node")
        .arg(&check_path)
        .status()
        .expect("spawn node");
    assert!(status.success(), "local mangler edge cases failed in node");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn mangle_shim_function_locals_shrinks_full_shim_and_executes_in_node() {
    let dir = temp_dir("local-mangle-full");
    let full_esm = emit_full_shim_from(runtime_shim::shim(), true, false);
    let top_only = minify_shim_js(
        &mangle_shim_top_level(&full_esm.source, MangleScope::Module, None, None).source,
    );
    let full_min = emit_full_shim_from(runtime_shim::shim(), true, true);
    assert!(
        full_min.source.len() * 100 < top_only.len() * 86,
        "expected local mangling to shrink minified top-mangled ESM shim by >14%: top_only={} with_locals={}",
        top_only.len(),
        full_min.source.len()
    );
    let min_path = dir.join("full_min.mjs");
    fs::write(&min_path, &full_min.source).expect("write full_min.mjs");
    let check_path = dir.join("check.mjs");
    fs::write(
        &check_path,
        format!(
            "import * as rt from {url:?};\n\
             const p = rt.alloc(16, 4);\n\
             const r = rt.retype(p, 4, 4, 'u32');\n\
             r.$b[0] = 42; r.$b[1] = 7;\n\
             rt.dealloc(r, 16, 4);\n\
             const s = rt.bstr_in('Hello 🌍');\n\
             if (rt.bstr_out(s) !== 'Hello 🌍') throw new Error('bstr');\n\
             const lo = rt.nstr_ascii_lower('HeLLo\\xC3\\x80');\n\
             if (lo.s !== 'hello\\xC3\\x80') throw new Error('nstr_ascii_lower');\n\
             const hi = rt.nstr_ascii_upper('heLLo\\xC3\\xA0');\n\
             if (hi.s !== 'HELLO\\xC3\\xA0') throw new Error('nstr_ascii_upper');\n\
             const vals = new Int32Array([5, 1, 4, 2, 3]);\n\
             rt.slice_sort_val(vals, 0, 5, null, (_il, a, b) => a.$b[a.$o] < b.$b[b.$o]);\n\
             if (vals.join(',') !== '1,2,3,4,5') throw new Error('slice_sort_val');\n\
             const inds = [{{ k: 3, i: 0 }}, {{ k: 1, i: 1 }}, {{ k: 3, i: 2 }}];\n\
             rt.slice_sort_ind(inds, 0, 3, null, (_il, a, b) => a.k < b.k);\n\
             if (inds[0].k !== 1 || inds[1].i !== 0 || inds[2].i !== 2) throw new Error('slice_sort_ind');\n\
             const ss = ['delta', 'alpha', 'charlie', 'bravo'];\n\
             rt.slice_sort_str(ss, 0, 4, false);\n\
             if (ss.join(',') !== 'alpha,bravo,charlie,delta') throw new Error('slice_sort_str');\n\
             const ns = [{{ s: 'b', cap: 1 }}, {{ s: 'a', cap: 2 }}, {{ s: 'b', cap: 3 }}];\n\
             rt.slice_sort_str(ns, 0, 3, true);\n\
             if (ns[0].s !== 'a' || ns[1].cap !== 1 || ns[2].cap !== 3) throw new Error('slice_sort_str nstr');\n",
            url = format!("file://{}", min_path.display()),
        ),
    )
    .expect("write check.mjs");
    let status = std::process::Command::new("node")
        .arg(&check_path)
        .status()
        .expect("spawn node");
    assert!(
        status.success(),
        "full minified+locally-mangled ESM shim failed runtime checks in node"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn prune_elided_branches_chained_else_if_and_non_boolean_and() {
    let mut flags = BTreeSet::new();
    flags.insert("_has_a".to_owned());
    flags.insert("_has_b".to_owned());
    let elided = BTreeSet::new();

    // Consecutive dead `else if` links must not leave a dangling `else`.
    let chained = "function f(x) { if (x) { return 1; } else if (_has_a) { return 2; } else if (_has_b) { return 3; } return 4; }";
    let pruned = prune_elided_branches(chained, &elided, &flags);
    assert!(
        !pruned.contains("else"),
        "dangling else left behind: {pruned}"
    );
    assert!(
        !pruned.contains("_has_a") && !pruned.contains("_has_b"),
        "{pruned}"
    );

    // Value-position `x && _has_a` must NOT fold to `false` when `x` may be non-boolean falsy,
    // while `_has_a && x` and `x !== null && _has_a` DO fold safely.
    let val_pos = "function g(x) { const a = (x && _has_a) ?? 42; const b = (_has_a && x) || 7; const c = (x !== null && _has_a) || 9; if (x && _has_b) { return 99; } return x && _has_a; }";
    let pruned_val = prune_elided_branches(val_pos, &elided, &flags);
    assert!(
        pruned_val.contains("(x && _has_a) ?? 42"),
        "unsound fold in ??: {pruned_val}"
    );
    assert!(
        pruned_val.contains("return x && _has_a;"),
        "unsound fold in return: {pruned_val}"
    );
    assert!(
        pruned_val.contains("const b = false || 7;"),
        "missed boolean fold: {pruned_val}"
    );
    assert!(
        pruned_val.contains("const c = false || 9;"),
        "missed cmp&&flag fold: {pruned_val}"
    );
    assert!(
        !pruned_val.contains("_has_b"),
        "if-condition should still prune: {pruned_val}"
    );

    // `foo(x)\n{ ... }` call before standalone block & nested destructuring defaults.
    let tricky = "\
function $rt_tricky(helperFn, items) {\n\
  let acc = 0;\n\
  helperFn(1)\n\
  { acc += 2; }\n\
  const [{ alpha = 10 }] = items;\n\
  for (const { beta = 20 } of items) { acc += beta; }\n\
  return acc + alpha;\n\
}\n";
    let mangled = mangle_shim_function_locals(tricky);
    assert!(
        mangled.contains("alpha = 10"),
        "mangled destructuring default: {mangled}"
    );
    assert!(
        mangled.contains("beta = 20"),
        "mangled for-of destructuring default: {mangled}"
    );
    // `helperFn` must be mangled consistently at both param and call site.
    assert!(
        !mangled.contains("helperFn"),
        "call before block left helperFn unmangled: {mangled}"
    );
}

#[test]
fn elidable_tables_and_specializations_match_runtime_shim() {
    use crate::rt_helper::{MathHelper, ShimHelper};

    let shim = runtime_shim::shim();
    let mut seen_tables = BTreeSet::new();

    for table in ELIDABLE_TABLES {
        assert!(
            seen_tables.insert(table.table_member),
            "duplicate table_member `{}` in ELIDABLE_TABLES",
            table.table_member
        );
        let stmt = shim
            .members
            .get(table.table_member.js_name())
            .unwrap_or_else(|| {
                panic!(
                    "ELIDABLE_TABLES table_member `{}` is missing from runtime/shim.js",
                    table.table_member
                )
            });
        assert!(
            !table.kept_by.is_empty(),
            "ELIDABLE_TABLES `{}` must list at least one kept_by trigger",
            table.table_member
        );
        for &trigger in table.kept_by {
            assert!(
                shim.members.contains_key(trigger.js_name()),
                "ELIDABLE_TABLES `{}` kept_by trigger `{trigger}` is missing from runtime/shim.js",
                table.table_member
            );
        }
        if !table.replace_with_null {
            let expected_null_decl = format!("globalThis.__rt.{} = null;", table.table_member);
            assert_eq!(
                stmt.trim(),
                expected_null_decl,
                "ELIDABLE_TABLES `{}` has replace_with_null=false, so runtime/shim.js must initialize it to `null`",
                table.table_member
            );
        }
    }

    // `_blocks` must precede any `BlocksAndAnyPresent` rule (such as `_split_of`).
    let blocks_pos = ELIDABLE_TABLES
        .iter()
        .position(|t| t.table_member == ShimHelper::Blocks)
        .expect("_blocks in ELIDABLE_TABLES");
    for (idx, table) in ELIDABLE_TABLES.iter().enumerate() {
        if table.rule == TableKeepRule::BlocksAndAnyPresent {
            assert!(
                idx > blocks_pos,
                "`{}` uses BlocksAndAnyPresent and must appear after `_blocks` in ELIDABLE_TABLES",
                table.table_member
            );
        }
    }

    for &reader in TAIL_REF_BOXES_READERS {
        assert!(
            shim.members.contains_key(reader.js_name()),
            "TAIL_REF_BOXES_READERS member `{reader}` is missing from runtime/shim.js"
        );
    }

    for spec in ELIDED_SPECIALIZATIONS {
        assert!(
            shim.members.contains_key(spec.member.js_name()),
            "ELIDED_SPECIALIZATIONS member `{}` is missing from runtime/shim.js",
            spec.member
        );
    }

    // Lockstep coverage for `RuntimeKnob`: round-trip injectivity, disjointness from `ShimHelper`
    // and `MathHelper`, exact default boolean declaration in `runtime/shim.js`, and reverse
    // coverage of every `_bv_has_*` member in `runtime/shim.js`.
    let mut seen_knobs = BTreeSet::new();
    let mut seen_knob_names = BTreeSet::new();
    for &knob in RuntimeKnob::ALL {
        assert!(
            seen_knobs.insert(knob),
            "duplicate RuntimeKnob variant: {knob:?}"
        );
        let name = knob.js_name();
        assert!(
            seen_knob_names.insert(name),
            "duplicate RuntimeKnob js_name: `{name}`"
        );
        assert_eq!(RuntimeKnob::from_name(name), Some(knob));
        assert_eq!(knob.to_string(), name);
        assert_eq!(
            ShimHelper::from_name(name),
            None,
            "RuntimeKnob::{knob:?} (`{name}`) collides with ShimHelper"
        );
        assert_eq!(
            MathHelper::from_name(name),
            None,
            "RuntimeKnob::{knob:?} (`{name}`) collides with MathHelper"
        );
        let stmt = shim.members.get(name).unwrap_or_else(|| {
            panic!("RuntimeKnob::{knob:?} (`{name}`) is missing from runtime/shim.js")
        });
        assert_eq!(
            stmt.trim(),
            format!("globalThis.__rt.{name} = {};", knob.default_value()),
            "RuntimeKnob::{knob:?} default_value disagrees with runtime/shim.js"
        );
    }
    assert_eq!(RuntimeKnob::from_name(""), None);
    assert_eq!(RuntimeKnob::from_name("_bv_has_unknown"), None);
    for member in shim.members.keys() {
        if member.starts_with("_bv_has_") {
            assert!(
                RuntimeKnob::from_name(member).is_some(),
                "runtime/shim.js defines `_bv_has_*` knob `{member}` missing from RuntimeKnob"
            );
        }
    }
}

#[test]
fn strip_put_boxes_block_matches_real_put_in_runtime_shim() {
    let put_stmt = runtime_shim::shim()
        .members
        .get("_put")
        .expect("_put must exist in runtime/shim.js");
    let span = find_put_boxes_block(put_stmt)
        .expect("strip_put_boxes_block must match the _boxes block in runtime/shim.js::_put");
    assert!(span.1 > span.0);
    let stripped = strip_put_boxes_block(put_stmt);
    assert!(
        stripped.len() < put_stmt.len(),
        "strip_put_boxes_block must strictly shrink `_put`"
    );
    assert!(
        !stripped.contains("_boxes.set(") && !stripped.contains("_boxes.has("),
        "stripped `_put` must not retain `_boxes` registration:\n{stripped}"
    );
    assert!(
        stripped.contains("globalThis.__rt._put ="),
        "stripped `_put` must preserve its declaration header:\n{stripped}"
    );
}

#[test]
fn runtime_emit_error_and_shim_mode_conversions() {
    use std::error::Error as _;

    assert_eq!(ShimMode::from(RuntimeFormat::Script), ShimMode::Script);
    assert_eq!(
        ShimMode::from(RuntimeFormat::EsmModule),
        ShimMode::Lexical(LexicalFormat::EsmModule)
    );
    assert_eq!(
        ShimMode::from(RuntimeFormat::InlinePrelude),
        ShimMode::Lexical(LexicalFormat::InlineNamespace)
    );

    let missing_set = set(&["no_such_helper", "js_log_i32"]);
    for err in [
        emit_minimal_shim(&missing_set, RuntimeFormat::EsmModule)
            .expect_err("emit_minimal_shim must return RuntimeEmitError"),
        emit_minimal_shim_with_options(
            &missing_set,
            RuntimeFormat::InlinePrelude,
            RuntimeBundleOptions::default(),
        )
        .expect_err("emit_minimal_shim_with_options must return RuntimeEmitError"),
        emit_inline_direct_prelude_with_options(
            &missing_set,
            &BTreeSet::new(),
            RuntimeBundleOptions::default(),
        )
        .expect_err("emit_inline_direct_prelude_with_options must return RuntimeEmitError"),
        emit_standalone_shim(
            None,
            Some(&missing_set),
            RuntimeFormat::EsmModule,
            RuntimeBundleOptions::default(),
        )
        .expect_err("emit_standalone_shim must return RuntimeEmitError"),
    ] {
        match &err {
            RuntimeEmitError::MissingMembers(missing) => {
                assert_eq!(missing, &vec!["no_such_helper".to_owned()]);
            }
            other => panic!("expected MissingMembers, got {other:?}"),
        }
        assert!(err.source().is_none());
        assert!(err.to_string().contains("no_such_helper"));
    }

    let io_err = RuntimeEmitError::io(
        "reading shim",
        std::io::Error::new(std::io::ErrorKind::NotFound, "missing file"),
    );
    assert!(io_err.source().is_some());
    assert!(io_err.to_string().contains("reading shim"));
}

#[test]
fn phase_1a_read_byte_and_live_addrs_and_nstr_into_vec_elisions_execute_in_node() {
    let dir = temp_dir("phase1a-elisions");

    // 1. Task 3: `read_byte`/`write_byte`/`read_byte_at`/`write_byte_at` do NOT pull `_bv_enable`
    //    or `_bv`, and still read/write retyped wider scalar blocks soundly in Node.
    let byte_rw_only = emit_minimal_shim_from(
        runtime_shim::shim(),
        &set(&[
            "alloc",
            "dealloc",
            "read_byte",
            "write_byte",
            "read_byte_at",
            "write_byte_at",
        ]),
        RuntimeFormat::EsmModule,
        true,
    )
    .expect("emit byte_rw_only esm");
    for dead in ["_bv_enable", "_bv", "_byte_view", "_pod_byte_view"] {
        assert!(
            !byte_rw_only.names.iter().any(|n| n == dead),
            "read_byte/write_byte without retype must prune `{dead}`: {:?}",
            byte_rw_only.names
        );
    }

    let byte_rw = emit_minimal_shim_from(
        runtime_shim::shim(),
        &set(&[
            "alloc",
            "dealloc",
            "unscale_scalar",
            "read_byte",
            "write_byte",
            "read_byte_at",
            "write_byte_at",
        ]),
        RuntimeFormat::InlinePrelude,
        true,
    )
    .expect("emit byte_rw inline prelude");
    for dead in ["_bv_enable", "_byte_view", "_pod_byte_view"] {
        assert!(
            !byte_rw.names.iter().any(|n| n == dead),
            "read_byte/write_byte must prune `{dead}`: {:?}",
            byte_rw.names
        );
    }

    // `scale_scalar` without `pod_byte_view` keeps `_bv_enable` while pruning `_pod_byte_views`
    // and `_pod_byte_view`.
    let scalar_only = emit_minimal_shim_from(
        runtime_shim::shim(),
        &set(&["alloc", "scale_scalar"]),
        RuntimeFormat::EsmModule,
        true,
    )
    .expect("emit scale_scalar esm");
    assert!(scalar_only.names.iter().any(|n| n == "_bv_enable"));
    for dead in ["_pod_byte_views", "_pod_byte_view"] {
        assert!(
            !scalar_only.names.iter().any(|n| n == dead),
            "scale_scalar without pod_byte_view must prune `{dead}`: {:?}",
            scalar_only.names
        );
    }

    // 2. Task 4: `addr` + memory/pointer ops WITHOUT direct `resolve_addr` prune `_live_addrs`,
    //    `_need_live_addrs`, and `resolve_addr` completely.
    let no_resolve = emit_minimal_shim_from(
        runtime_shim::shim(),
        &set(&[
            "alloc",
            "dealloc",
            "addr",
            "copy",
            "copy_nonoverlapping",
            "write_bytes",
            "compare_bytes",
            "ptr_eq",
            "ptr_cmp",
            "slice_from_parts",
            "offset",
        ]),
        RuntimeFormat::InlinePrelude,
        true,
    )
    .expect("emit no_resolve inline prelude");
    for dead in ["_live_addrs", "_need_live_addrs", "resolve_addr"] {
        assert!(
            !no_resolve.names.iter().any(|n| n == dead),
            "without direct `resolve_addr`, `{dead}` must be pruned: {:?}",
            no_resolve.names
        );
    }
    // Task 5: InlinePrelude aliases repeated `undefined` literals to `const $_...=void 0;`.
    assert!(
        no_resolve.source.contains("=void 0;"),
        "expected InlinePrelude `undefined` alias `=void 0;`:\n{}",
        &no_resolve.source[..no_resolve.source.len().min(200)]
    );

    // With direct `resolve_addr`, `_live_addrs` and `resolve_addr` stay live and work in Node.
    let with_resolve = emit_minimal_shim_from(
        runtime_shim::shim(),
        &set(&["alloc", "dealloc", "addr", "resolve_addr", "copy"]),
        RuntimeFormat::InlinePrelude,
        true,
    )
    .expect("emit with_resolve inline prelude");
    assert!(with_resolve.names.iter().any(|n| n == "_live_addrs"));
    assert!(with_resolve.names.iter().any(|n| n == "resolve_addr"));

    // 3. Task 6: `nstr_into_vec` alone (typed_heap = true) prunes `_blocks`; with `alloc`/`realloc`/`dealloc`
    //    it keeps `_blocks` and registers its Uint8Array cleanly.
    let nstr_only = emit_minimal_shim_from(
        runtime_shim::shim(),
        &set(&["nstr_into_vec"]),
        RuntimeFormat::EsmModule,
        true,
    )
    .expect("emit nstr_into_vec only");
    assert!(
        !nstr_only.names.iter().any(|n| n == "_blocks"),
        "nstr_into_vec without alloc/_register must prune `_blocks`: {:?}",
        nstr_only.names
    );
    let nstr_heap = emit_minimal_shim_from(
        runtime_shim::shim(),
        &set(&["nstr_into_vec", "alloc", "realloc", "dealloc", "_blk_get"]),
        RuntimeFormat::InlinePrelude,
        true,
    )
    .expect("emit nstr_into_vec with heap");
    assert!(nstr_heap.names.iter().any(|n| n == "_blocks"));

    // Execute all generated preludes in Node.
    let check1 = dir.join("check_byte_rw.mjs");
    fs::write(
        &check1,
        format!(
            "{}\n\
             const raw = __rt.alloc(16, 4);\n\
             const typed = __rt.unscale_scalar(raw, 4, () => 0, 'u32');\n\
             typed.$b[0] = 0x11223344;\n\
             if (__rt.read_byte({{ $b: raw.$b, $o: 0 }}) !== 0x44) throw new Error('b0');\n\
             if (__rt.read_byte_at(raw.$b, 3) !== 0x11) throw new Error('b3');\n\
             __rt.write_byte({{ $b: raw.$b, $o: 1 }}, 0xaa);\n\
             if (typed.$b[0] !== 0x1122aa44) throw new Error('w1');\n\
             __rt.write_byte_at(raw.$b, 2, 0xbb);\n\
             if (typed.$b[0] !== 0x11bbaa44) throw new Error('w2');\n\
             __rt.dealloc(typed, 16, 4);\n",
            byte_rw.source,
        ),
    )
    .expect("write check_byte_rw.mjs");

    let check2 = dir.join("check_resolve.mjs");
    fs::write(
        &check2,
        format!(
            "{}\n\
             const p = __rt.alloc(16, 4);\n\
             p.$b[0] = 42;\n\
             const a = __rt.addr(p, 1);\n\
             const back = __rt.resolve_addr(a, 1);\n\
             if (back.$b !== p.$b || back.$b[0] !== 42) throw new Error('resolve_addr failed');\n\
             __rt.dealloc(p, 16, 4);\n\
             if (__rt.resolve_addr(a, 1) !== a) throw new Error('freed resolve_addr');\n",
            with_resolve.source,
        ),
    )
    .expect("write check_resolve.mjs");

    let check3 = dir.join("check_nstr.mjs");
    fs::write(
        &check3,
        format!(
            "{}\n\
             const v = __rt.nstr_into_vec({{ s: 'rust', cap: 8 }});\n\
             const ptr = v.buf.inner.ptr;\n\
             if (!__rt._blk_get(ptr.$b)) throw new Error('missing block');\n\
             const grown = __rt.realloc(ptr, 8, 1, 16);\n\
             if (grown.$b[0] !== 114 || grown.$b[3] !== 116) throw new Error('realloc bytes');\n\
             __rt.dealloc(grown, 16, 1);\n",
            nstr_heap.source,
        ),
    )
    .expect("write check_nstr.mjs");

    for path in [&check1, &check2, &check3] {
        let status = std::process::Command::new("node")
            .arg(path)
            .status()
            .expect("spawn node");
        assert!(status.success(), "node check failed for {}", path.display());
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn mangle_shim_function_locals_handles_iifes_async_and_single_param_arrows() {
    let dir = temp_dir("local-mangle-iife");
    let src = r#"
const outerScale = 10;
const $_iife = (() => {
  const secretMultiplier = 3;
  const helperTable = {
compute(firstInput, secondInput) {
  let runningTotal = firstInput * secretMultiplier;
  runningTotal += secondInput + outerScale;
  return runningTotal;
},
alias: (rawValue) => {
  const doubledValue = rawValue * 2;
  return doubledValue + secretMultiplier;
},
  };
  return helperTable;
})();
const $_asyncFn = async (initialCount, incrementStep) => {
  let currentTotal = initialCount;
  currentTotal += incrementStep;
  return currentTotal;
};
const $_single = inputItem => {
  const localCopy = inputItem + outerScale;
  return localCopy * 2;
};
const $_cb = [1, 2, 3].map((elementVal) => {
  const adjustedVal = elementVal + 5;
  return adjustedVal;
});
"#;
    let mangled = mangle_shim_function_locals(src);
    for orig in [
        "secretMultiplier",
        "helperTable",
        "firstInput",
        "secondInput",
        "runningTotal",
        "rawValue",
        "doubledValue",
        "initialCount",
        "incrementStep",
        "currentTotal",
        "inputItem",
        "localCopy",
        "elementVal",
        "adjustedVal",
    ] {
        assert!(
            !mangled.contains(orig),
            "expected `{orig}` to be locally mangled:\n{mangled}"
        );
    }
    // Property names and outer captures must be preserved intact.
    assert!(mangled.contains("compute("), "{mangled}");
    assert!(mangled.contains("alias:"), "{mangled}");
    assert!(mangled.contains("outerScale"), "{mangled}");

    let check_path = dir.join("check_iife.mjs");
    fs::write(
        &check_path,
        format!(
            "async function runOrig() {{\n{src}\nreturn [$_iife.compute(4, 5), $_iife.alias(7), await $_asyncFn(8, 9), $_single(6), $_cb]; }}\n\
             async function runMangled() {{\n{mangled}\nreturn [$_iife.compute(4, 5), $_iife.alias(7), await $_asyncFn(8, 9), $_single(6), $_cb]; }}\n\
             const a = JSON.stringify(await runOrig());\n\
             const b = JSON.stringify(await runMangled());\n\
             if (a !== b) throw new Error('mismatch: ' + a + ' vs ' + b);\n",
        ),
    )
    .expect("write check_iife.mjs");
    let status = std::process::Command::new("node")
        .arg(&check_path)
        .status()
        .expect("spawn node");
    assert!(status.success(), "IIFE/arrow local mangler failed in node");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn wave_1a_box_sym_mode_pruning_and_node_execution() {
    let dir = temp_dir("wave1a-box-sym-mode");
    let box_only = set(&["box", "note_prefix", "_boxes"]);
    let box_with_thin = set(&["box", "note_prefix", "thin", "_boxes"]);

    let unmin_non_enum = emit_minimal_shim_with_options(
        &box_only,
        RuntimeFormat::EsmModule,
        RuntimeBundleOptions {
            minify: false,
            box_sym_mode: BoxSymMode::NonEnumerable,
            ..Default::default()
        },
    )
    .expect("emit unmin NonEnumerable");
    assert!(
        unmin_non_enum.contains("const $rt__fast_sym = false;"),
        "{unmin_non_enum}"
    );
    let unmin_fast = emit_minimal_shim_with_options(
        &box_only,
        RuntimeFormat::EsmModule,
        RuntimeBundleOptions {
            minify: false,
            box_sym_mode: BoxSymMode::FastDirect,
            ..Default::default()
        },
    )
    .expect("emit unmin FastDirect");
    assert!(
        unmin_fast.contains("const $rt__fast_sym = true;"),
        "{unmin_fast}"
    );
    let script_fast = emit_minimal_shim_with_options(
        &box_only,
        RuntimeFormat::Script,
        RuntimeBundleOptions {
            minify: false,
            box_sym_mode: BoxSymMode::FastDirect,
            ..Default::default()
        },
    )
    .expect("emit script FastDirect");
    assert!(
        script_fast.contains("globalThis.__rt._fast_sym = true;"),
        "{script_fast}"
    );

    let min_non_enum_only = bundle::emit_minimal_shim_from_with_options(
        runtime_shim::shim(),
        &box_only,
        RuntimeFormat::InlinePrelude,
        RuntimeBundleOptions {
            minify: true,
            box_sym_mode: BoxSymMode::NonEnumerable,
            ..Default::default()
        },
    )
    .expect("emit min NonEnumerable");
    assert!(
        !min_non_enum_only.names.iter().any(|n| n == "_fast_sym"),
        "minified NonEnumerable must prune `_fast_sym`: {:?}",
        min_non_enum_only.names
    );
    assert!(
        min_non_enum_only.source.contains("Object.defineProperty"),
        "minified NonEnumerable must keep Object.defineProperty:\n{}",
        min_non_enum_only.source
    );

    let min_fast_only = bundle::emit_minimal_shim_from_with_options(
        runtime_shim::shim(),
        &box_only,
        RuntimeFormat::InlinePrelude,
        RuntimeBundleOptions {
            minify: true,
            box_sym_mode: BoxSymMode::FastDirect,
            ..Default::default()
        },
    )
    .expect("emit min FastDirect");
    assert!(
        !min_fast_only.names.iter().any(|n| n == "_fast_sym"),
        "minified FastDirect must prune `_fast_sym`: {:?}",
        min_fast_only.names
    );
    assert!(
        !min_fast_only.source.contains("Object.defineProperty"),
        "minified FastDirect must prune Object.defineProperty completely:\n{}",
        min_fast_only.source
    );

    let min_non_enum = bundle::emit_minimal_shim_from_with_options(
        runtime_shim::shim(),
        &box_with_thin,
        RuntimeFormat::InlinePrelude,
        RuntimeBundleOptions {
            minify: true,
            box_sym_mode: BoxSymMode::NonEnumerable,
            ..Default::default()
        },
    )
    .expect("emit min NonEnumerable with thin");
    let min_fast = bundle::emit_minimal_shim_from_with_options(
        runtime_shim::shim(),
        &box_with_thin,
        RuntimeFormat::InlinePrelude,
        RuntimeBundleOptions {
            minify: true,
            box_sym_mode: BoxSymMode::FastDirect,
            ..Default::default()
        },
    )
    .expect("emit min FastDirect with thin");

    let direct_fast = emit_inline_direct_prelude_with_box_sym(
        &set(&["box", "note_prefix"]),
        &BTreeSet::new(),
        BoxSymMode::FastDirect,
    )
    .expect("emit direct inline FastDirect");
    assert!(
        !direct_fast.source.contains("Object.defineProperty"),
        "direct inline FastDirect must prune Object.defineProperty:\n{}",
        direct_fast.source
    );
    let box_ident = &direct_fast.member_idents["box"];
    let note_ident = &direct_fast.member_idents["note_prefix"];

    let check_non_enum = dir.join("check_non_enum.mjs");
    fs::write(
        &check_non_enum,
        format!(
            "import assert from 'node:assert/strict';\n{}\n\
             const o = {{ x: 1 }};\n\
             const s = __rt.box(o);\n\
             assert.deepStrictEqual(o, {{ x: 1 }});\n\
             assert.equal(__rt._boxes.get(o), s);\n\
             __rt.note_prefix(o, [16, 'x', 8]);\n\
             assert.deepStrictEqual(o, {{ x: 1 }});\n\
             const proj = __rt.thin(o, 8);\n\
             assert.equal(proj.$b, o);\n\
             assert.equal(proj.$o, 'x');\n",
            min_non_enum.source,
        ),
    )
    .expect("write check_non_enum.mjs");

    // Run FastDirect inside sloppy-mode `.cjs` scripts to verify internal `"use strict";`
    // catches frozen/sealed/non-extensible assignments even outside ES modules.
    let check_fast = dir.join("check_fast.cjs");
    fs::write(
        &check_fast,
        format!(
            "const assert = require('node:assert/strict');\n{}\n\
             const o = {{ x: 7 }};\n\
             const s = __rt.box(o);\n\
             assert.equal(__rt._boxes.get(o), s);\n\
             const syms = Object.getOwnPropertySymbols(o);\n\
             assert.equal(syms.length, 1);\n\
             assert.equal(Object.getOwnPropertyDescriptor(o, syms[0]).enumerable, true);\n\
             for (const locked of [Object.freeze({{ a: 1 }}), Object.seal({{ a: 2 }}), Object.preventExtensions({{ a: 3 }})]) {{\n\
               const ls = __rt.box(locked);\n\
               assert.equal(__rt._boxes.get(locked), ls);\n\
               __rt.note_prefix(locked, [16, 'a', 8]);\n\
               const lp = __rt.thin(locked, 8);\n\
               assert.equal(lp.$b, locked);\n\
               assert.equal(lp.$o, 'a');\n\
             }}\n",
            min_fast.source,
        ),
    )
    .expect("write check_fast.cjs");

    let check_direct = dir.join("check_direct_fast.cjs");
    fs::write(
        &check_direct,
        format!(
            "const assert = require('node:assert/strict');\n{}\n\
             const obj = {{ y: 9 }};\n\
             const s1 = {box_ident}(obj);\n\
             const s2 = {box_ident}(obj);\n\
             assert.equal(s1, s2);\n\
             const fz = Object.freeze({{ z: 5 }});\n\
             const f1 = {box_ident}(fz);\n\
             const f2 = {box_ident}(fz);\n\
             assert.equal(f1, f2);\n\
             assert.equal({note_ident}(fz, ['z']), fz);\n",
            direct_fast.source,
        ),
    )
    .expect("write check_direct_fast.cjs");

    for path in [&check_non_enum, &check_fast, &check_direct] {
        let status = std::process::Command::new("node")
            .arg(path)
            .status()
            .expect("spawn node");
        assert!(status.success(), "node check failed for {}", path.display());
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn wave_1a_fast_wrappers_slice_read_byte_and_bstr_slice_in_node() {
    let dir = temp_dir("wave1a-fast-wrappers");

    let sfp_min = bundle::emit_minimal_shim_from_with_options(
        runtime_shim::shim(),
        &set(&["slice_from_parts"]),
        RuntimeFormat::InlinePrelude,
        RuntimeBundleOptions {
            minify: true,
            box_sym_mode: BoxSymMode::NonEnumerable,
            ..Default::default()
        },
    )
    .expect("emit minified slice_from_parts");
    for dead in [
        "_unscale_refuse_of",
        "_bv",
        "_bv_enable",
        "_live_addrs",
        "resolve_addr",
    ] {
        assert!(
            !sfp_min.names.iter().any(|n| n == dead),
            "minified `slice_from_parts` must prune `{dead}`: {:?}",
            sfp_min.names
        );
    }

    let slice_only = bundle::emit_minimal_shim_from_with_options(
        runtime_shim::shim(),
        &set(&["bstr_slice"]),
        RuntimeFormat::EsmModule,
        RuntimeBundleOptions {
            minify: true,
            box_sym_mode: BoxSymMode::NonEnumerable,
            ..Default::default()
        },
    )
    .expect("emit bstr_slice only");
    assert!(
        !slice_only.names.iter().any(|n| n == "_bsub_prop"),
        "bstr_slice without bstr_bytes must prune `_bsub_prop`: {:?}",
        slice_only.names
    );
    let slice_with_bytes = bundle::emit_minimal_shim_from_with_options(
        runtime_shim::shim(),
        &set(&["bstr_slice", "bstr_bytes", "detach_str_memo"]),
        RuntimeFormat::InlinePrelude,
        RuntimeBundleOptions {
            minify: true,
            box_sym_mode: BoxSymMode::NonEnumerable,
            ..Default::default()
        },
    )
    .expect("emit bstr_slice with bstr_bytes");
    assert!(slice_with_bytes.names.iter().any(|n| n == "_bsub_prop"));

    let rb_no_heap = bundle::emit_minimal_shim_from_with_options(
        runtime_shim::shim(),
        &set(&["read_byte", "read_byte_at"]),
        RuntimeFormat::InlinePrelude,
        RuntimeBundleOptions {
            minify: true,
            box_sym_mode: BoxSymMode::NonEnumerable,
            ..Default::default()
        },
    )
    .expect("emit read_byte without heap");
    for dead in ["_blocks", "_blk", "_bv_enable", "_bv"] {
        assert!(
            !rb_no_heap.names.iter().any(|n| n == dead),
            "read_byte without alloc must prune `{dead}`: {:?}",
            rb_no_heap.names
        );
    }

    let check_helpers = dir.join("check_wave1a_helpers.mjs");
    fs::write(
        &check_helpers,
        format!(
            "import assert from 'node:assert/strict';\n\
             (() => {{\n{}\n\
               const u8 = new Uint8Array([1, 2, 3, 4]);\n\
               const s = __rt.slice_from_parts({{ $b: u8, $o: 1 }}, 2);\n\
               assert.equal(s.$b, u8); assert.equal(s.$o, 1); assert.equal(s.$l, 2);\n\
               const d = __rt.slice_from_parts(4, 0);\n\
               assert.equal(d.$l, 0); assert.equal(Object.isFrozen(d.$b), true);\n\
               const f = __rt.slice_from_parts({{ $b: {{ k: 11 }}, $o: 'k' }}, 1);\n\
               assert.equal(f.$b[0], 11);\n\
             }})();\n\
             (() => {{\n{}\n\
               const doc = 'abcdefghij'.repeat(12);\n\
               const dv = __rt.bstr_bytes(doc);\n\
               const sub = __rt.bstr_slice(doc, 10, 90);\n\
               assert.equal(__rt.bstr_bytes(sub).$b, dv.$b);\n\
               assert.equal(__rt.bstr_bytes(sub).$o, 10);\n\
               const sh = __rt.bstr_slice(doc, 0, 12);\n\
               assert.notEqual(__rt.bstr_bytes(sh).$b, dv.$b);\n\
               assert.deepEqual(Object.getOwnPropertySymbols(__rt.bstr_bytes(sh).$b), []);\n\
               const det = __rt.detach_str_memo(__rt.bstr_bytes(sh));\n\
               assert.notEqual(det.$b, __rt.bstr_bytes(sh).$b);\n\
             }})();\n\
             (() => {{\n{}\n\
               const u8 = new Uint8Array([10, 250]);\n\
               assert.equal(__rt.read_byte({{ $b: u8, $o: 1 }}), 250);\n\
               assert.equal(__rt.read_byte({{ $b: u8, $o: 1 }}, true), -6);\n\
               assert.equal(__rt.read_byte_at(u8, 1), 250);\n\
               assert.equal(__rt.read_byte_at(u8, 1, true), -6);\n\
             }})();\n",
            sfp_min.source, slice_with_bytes.source, rb_no_heap.source,
        ),
    )
    .expect("write check_wave1a_helpers.mjs");

    let status = std::process::Command::new("node")
        .arg(&check_helpers)
        .status()
        .expect("spawn node");
    assert!(
        status.success(),
        "node check failed for {}",
        check_helpers.display()
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn unwind_panic_addr_on_grow_and_track_boxes_elide_and_retain_soundly() {
    // 1. `#![no_std]` (`nv_with_cap_u8` alone): `_unwind_panic` elides to `null` and `js_panic_error`
    //    is pruned in lexical mode; script mode also emits `globalThis.__rt._unwind_panic = null;`.
    let no_std_esm = bundle::emit_minimal_shim_from_with_options(
        runtime_shim::shim(),
        &set(&["nv_with_cap_u8"]),
        RuntimeFormat::EsmModule,
        RuntimeBundleOptions {
            minify: true,
            box_sym_mode: BoxSymMode::NonEnumerable,
            ..Default::default()
        },
    )
    .expect("emit no_std nv_with_cap_u8");
    assert!(
        !no_std_esm.names.iter().any(|n| n == "js_panic_error"),
        "no_std nv_with_cap_u8 must prune js_panic_error: {:?}",
        no_std_esm.names
    );
    let no_std_script = bundle::emit_minimal_shim_from_with_options(
        runtime_shim::shim(),
        &set(&["nv_with_cap_u8"]),
        RuntimeFormat::Script,
        RuntimeBundleOptions {
            minify: false,
            box_sym_mode: BoxSymMode::NonEnumerable,
            ..Default::default()
        },
    )
    .expect("emit no_std script nv_with_cap_u8");
    assert!(
        no_std_script
            .source
            .contains("globalThis.__rt._unwind_panic = null;"),
        "{}",
        no_std_script.source
    );

    // 2. With `js_catch_unwind`: `_unwind_panic` is retained (`true`) and `js_panic_error` is kept.
    let std_esm = bundle::emit_minimal_shim_from_with_options(
        runtime_shim::shim(),
        &set(&["nv_with_cap_u8", "js_catch_unwind"]),
        RuntimeFormat::EsmModule,
        RuntimeBundleOptions {
            minify: true,
            box_sym_mode: BoxSymMode::NonEnumerable,
            ..Default::default()
        },
    )
    .expect("emit std nv_with_cap_u8 + js_catch_unwind");
    assert!(
        std_esm.names.iter().any(|n| n == "js_panic_error"),
        "unwind mode must keep js_panic_error: {:?}",
        std_esm.names
    );

    // 3. `_addr_on_grow` elides without `addr` (`t_realloc_arr` pulls neither `_addrs` nor `_addr_release`),
    //    and is retained alongside `addr`.
    let grow_no_addr = bundle::emit_minimal_shim_from_with_options(
        runtime_shim::shim(),
        &set(&["t_realloc_arr"]),
        RuntimeFormat::EsmModule,
        RuntimeBundleOptions {
            minify: true,
            box_sym_mode: BoxSymMode::NonEnumerable,
            ..Default::default()
        },
    )
    .expect("emit t_realloc_arr");
    assert!(
        !grow_no_addr.names.iter().any(|n| n == "_addr_release"),
        "t_realloc_arr without addr must not pull _addr_release: {:?}",
        grow_no_addr.names
    );

    // 4. `_track_elem` / `_track_field` / `t_box_new_tracked` elide `_boxes` without readers and
    //    keep `_boxes` with `addr` or `dyn_from_raw`.
    let track_no_reader = bundle::emit_minimal_shim_from_with_options(
        runtime_shim::shim(),
        &set(&["_track_elem", "_track_field", "t_box_new_tracked"]),
        RuntimeFormat::EsmModule,
        RuntimeBundleOptions {
            minify: false,
            box_sym_mode: BoxSymMode::NonEnumerable,
            ..Default::default()
        },
    )
    .expect("emit _track_elem + _track_field + t_box_new_tracked without reader");
    assert!(
        track_no_reader.source.contains("const $rt__boxes = null;"),
        "without _boxes readers, _boxes must elide to null:\n{}",
        track_no_reader.source
    );
    let track_no_reader_min = bundle::emit_minimal_shim_from_with_options(
        runtime_shim::shim(),
        &set(&["_track_elem", "_track_field", "t_box_new_tracked"]),
        RuntimeFormat::EsmModule,
        RuntimeBundleOptions {
            minify: true,
            box_sym_mode: BoxSymMode::NonEnumerable,
            ..Default::default()
        },
    )
    .expect("emit minified _track_elem + _track_field + t_box_new_tracked without reader");
    assert!(
        !track_no_reader_min.names.iter().any(|n| n == "_boxes")
            && !track_no_reader_min.names.iter().any(|n| n == "_boxed"),
        "minified without _boxes readers must prune _boxes and _boxed completely: {:?}",
        track_no_reader_min.names
    );
    let track_with_addr = bundle::emit_minimal_shim_from_with_options(
        runtime_shim::shim(),
        &set(&["_track_elem", "addr"]),
        RuntimeFormat::EsmModule,
        RuntimeBundleOptions {
            minify: false,
            box_sym_mode: BoxSymMode::NonEnumerable,
            ..Default::default()
        },
    )
    .expect("emit _track_elem + addr");
    assert!(
        !track_with_addr.source.contains("const $rt__boxes = null;"),
        "with addr present, _track_elem must keep live _boxes:\n{}",
        track_with_addr.source
    );
    let box_with_dyn = bundle::emit_minimal_shim_from_with_options(
        runtime_shim::shim(),
        &set(&["t_box_new_tracked", "dyn_from_raw"]),
        RuntimeFormat::EsmModule,
        RuntimeBundleOptions {
            minify: false,
            box_sym_mode: BoxSymMode::NonEnumerable,
            ..Default::default()
        },
    )
    .expect("emit t_box_new_tracked + dyn_from_raw");
    assert!(
        box_with_dyn.names.iter().any(|n| n == "_boxes")
            && !box_with_dyn.source.contains("const $rt__boxes = null;"),
        "with dyn_from_raw present, t_box_new_tracked must keep live _boxes:\n{}",
        box_with_dyn.source
    );

    // 5. `sync_boxes` specializes to an empty no-op and prunes `_boxes` when no `_boxes` writer
    //    is reachable, while keeping live `_boxes` when a writer (`erase_indirect`) is present.
    let sync_only = bundle::emit_minimal_shim_from_with_options(
        runtime_shim::shim(),
        &set(&["sync_boxes"]),
        RuntimeFormat::EsmModule,
        RuntimeBundleOptions {
            minify: true,
            box_sym_mode: BoxSymMode::NonEnumerable,
            ..Default::default()
        },
    )
    .expect("emit sync_boxes alone");
    assert!(
        !sync_only.names.iter().any(|n| n == "_boxes"),
        "sync_boxes alone must prune _boxes completely: {:?}",
        sync_only.names
    );
    let sync_with_writer = bundle::emit_minimal_shim_from_with_options(
        runtime_shim::shim(),
        &set(&["sync_boxes", "erase_indirect"]),
        RuntimeFormat::EsmModule,
        RuntimeBundleOptions {
            minify: false,
            box_sym_mode: BoxSymMode::NonEnumerable,
            ..Default::default()
        },
    )
    .expect("emit sync_boxes + erase_indirect");
    assert!(
        sync_with_writer.names.iter().any(|n| n == "_boxes")
            && !sync_with_writer.source.contains("const $rt__boxes = null;"),
        "sync_boxes with erase_indirect must keep live _boxes:\n{}",
        sync_with_writer.source
    );
}

#[test]
fn nv_alias_of_and_addr_on_transfer_elide_and_preserve_identity_in_node() {
    // 1. Without nv_from_raw_ta / nv_from_raw_arr, `_nv_alias_of` is elided and pruned from ptr_eq/addr.
    let no_nv_from_raw = bundle::emit_minimal_shim_from_with_options(
        runtime_shim::shim(),
        &set(&["ptr_eq", "addr", "offset_from"]),
        RuntimeFormat::EsmModule,
        RuntimeBundleOptions {
            minify: true,
            box_sym_mode: BoxSymMode::NonEnumerable,
            ..Default::default()
        },
    )
    .expect("emit ptr_eq + addr without nv_from_raw");
    assert!(
        !no_nv_from_raw.names.iter().any(|n| n == "_nv_alias_of"),
        "ptr_eq/addr without nv_from_raw_* must prune _nv_alias_of: {:?}",
        no_nv_from_raw.names
    );

    // 2. `nv_from_raw_ta` without `addr` prunes `_addr_on_transfer`, `_addr_transfer`, `_addrs`, `_addr_mint`.
    let nv_no_addr = bundle::emit_minimal_shim_from_with_options(
        runtime_shim::shim(),
        &set(&["nv_from_raw_ta"]),
        RuntimeFormat::EsmModule,
        RuntimeBundleOptions {
            minify: true,
            box_sym_mode: BoxSymMode::NonEnumerable,
            ..Default::default()
        },
    )
    .expect("emit nv_from_raw_ta without addr");
    for dead in [
        "_addr_on_transfer",
        "_addr_transfer",
        "_addrs",
        "_addr_mint",
        "_live_addrs",
    ] {
        assert!(
            !nv_no_addr.names.iter().any(|n| n == dead),
            "nv_from_raw_ta without addr must prune {dead}: {:?}",
            nv_no_addr.names
        );
    }

    // 3. Minified ESM with nv_from_raw_ta + ptr_eq + addr + offset_from preserves pointer identity in Node.
    let dir = temp_dir("nv_alias");
    let emitted = bundle::emit_minimal_shim_from_with_options(
        runtime_shim::shim(),
        &set(&["nv_from_raw_ta", "ptr_eq", "addr", "offset_from"]),
        RuntimeFormat::EsmModule,
        RuntimeBundleOptions {
            minify: true,
            box_sym_mode: BoxSymMode::NonEnumerable,
            ..Default::default()
        },
    )
    .expect("emit nv_from_raw_ta + ptr_eq + addr + offset_from");
    let shim_path = dir.join("nv_alias.mjs");
    fs::write(&shim_path, &emitted.source).expect("write nv_alias.mjs");
    let check_path = dir.join("check.mjs");
    fs::write(
        &check_path,
        format!(
            "import * as __rt from {url:?};\n\
             const a1 = [1, 2, 3];\n\
             const p1 = {{ $b: a1, $o: 0 }};\n\
             const v1 = __rt.nv_from_raw_ta(p1, 3, 3, 4);\n\
             const q1 = {{ $b: v1.buf, $o: 0 }};\n\
             if (!__rt.ptr_eq(p1, q1)) throw new Error('ptr_eq failed after nv_from_raw_ta');\n\
             if (__rt.addr(p1, 4) !== __rt.addr(q1, 4)) throw new Error('post-mint addr mismatch');\n\
             if (__rt.offset_from({{ $b: v1.buf, $o: 2 }}, p1) !== 2) throw new Error('offset_from mismatch');\n\
             const a2 = [10, 20, 30];\n\
             const p2 = {{ $b: a2, $o: 0 }};\n\
             const pre = __rt.addr(p2, 4);\n\
             const v2 = __rt.nv_from_raw_ta(p2, 3, 3, 4);\n\
             const q2 = {{ $b: v2.buf, $o: 0 }};\n\
             if (__rt.addr(q2, 4) !== pre) throw new Error('pre-mint addr mismatch');\n\
             if (__rt.addr(p2, 4) !== pre) throw new Error('pre-mint src addr changed');\n\
             if (!__rt.ptr_eq(pre, q2)) throw new Error('ptr_eq(pre, q2) failed');\n\
             if (__rt.ptr_eq(p1, q2)) throw new Error('distinct allocs matched');\n",
            url = format!("file://{}", shim_path.display()),
        ),
    )
    .expect("write check.mjs");
    let out = std::process::Command::new("node")
        .arg(&check_path)
        .output()
        .expect("run node");
    let _ = fs::remove_dir_all(&dir);
    assert!(
        out.status.success(),
        "node check failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
}

#[test]
fn window_fresh_and_blocks_elisions_prune_dead_subsystems_and_run_soundly_in_node() {
    let dir = temp_dir("elide_subsystems");

    // 1. `elide_window_slots: true` prunes `_has_w`, `_copy_window`, `read_array`, `write_array`
    //    when no window slots exist, while `pod_window_slot` keeps them fail-closed.
    let copy_no_win = bundle::emit_minimal_shim_from_with_options(
        runtime_shim::shim(),
        &set(&["copy", "copy_nonoverlapping", "write_bytes", "unwindow"]),
        RuntimeFormat::EsmModule,
        RuntimeBundleOptions {
            minify: true,
            box_sym_mode: BoxSymMode::FastDirect,
            elide_window_slots: true,
            ..Default::default()
        },
    )
    .expect("emit copy without windows");
    for dead in ["_has_w", "_copy_window", "read_array", "write_array"] {
        assert!(
            !copy_no_win.names.iter().any(|n| n == dead),
            "elide_window_slots=true must prune `{dead}`: {:?}",
            copy_no_win.names
        );
    }

    let copy_with_win = bundle::emit_minimal_shim_from_with_options(
        runtime_shim::shim(),
        &set(&["copy", "pod_window_slot"]),
        RuntimeFormat::EsmModule,
        RuntimeBundleOptions {
            minify: true,
            box_sym_mode: BoxSymMode::FastDirect,
            elide_window_slots: true,
            ..Default::default()
        },
    )
    .expect("emit copy with pod_window_slot");
    assert!(
        copy_with_win.names.iter().any(|n| n == "_copy_window"),
        "pod_window_slot must fail-closed keep `_copy_window`: {:?}",
        copy_with_win.names
    );

    // 2. Without `_blocks` writers (`serde_json`-like closure), `unscale`/`unscale_scalar`/
    //    `t_realloc_ta_checked`/`t_dealloc_maybe`/`read_byte` prune `_retype`, `_split_init`,
    //    `_uninit_blocks`, `_rg`, `_region_of`, `realloc`, and `dealloc`.
    let no_blocks = bundle::emit_minimal_shim_from_with_options(
        runtime_shim::shim(),
        &set(&[
            "unscale",
            "unscale_scalar",
            "retype",
            "t_realloc_ta_checked",
            "t_realloc_arr_checked",
            "t_dealloc_maybe",
            "read_byte",
            "write_byte",
            "thin",
        ]),
        RuntimeFormat::EsmModule,
        RuntimeBundleOptions {
            minify: true,
            box_sym_mode: BoxSymMode::FastDirect,
            elide_window_slots: true,
            ..Default::default()
        },
    )
    .expect("emit no-blocks closure");
    for dead in [
        "_retype",
        "_split_init",
        "_split_of",
        "_uninit_blocks",
        "_fresh_blks",
        "_rg",
        "_region_of",
        "_region_get_or_create",
        "realloc",
        "dealloc",
    ] {
        assert!(
            !no_blocks.names.iter().any(|n| n == dead),
            "blocks-free closure must prune `{dead}`: {:?}",
            no_blocks.names
        );
    }

    // 3. Typed-block-only closure (`t_box_new_blk_tracked`, `t_alloc_ta_blk`, `unscale`, `retype`,
    //    `thin`, `ptr_eq`, `_track_field`, `_track_elem` without `alloc`/`alloc_zeroed`/`unscale_uninit`)
    //    prunes `_fresh_blks`, `_uninit_blocks`, `_pod_ta_ctor`, `_retyped`, and `_offset0_of`,
    //    while remaining 100% sound in Node for bare-object `thin`, `ptr_eq`, `_track_field`, and
    //    frozen objects.
    let typed_only = bundle::emit_minimal_shim_from_with_options(
        runtime_shim::shim(),
        &set(&[
            "t_box_new_blk_tracked",
            "t_alloc_ta_blk",
            "t_dealloc_maybe",
            "unscale",
            "retype",
            "thin",
            "ptr_eq",
            "_track_field",
            "_track_elem",
            "copy",
            "copy_nonoverlapping",
        ]),
        RuntimeFormat::EsmModule,
        RuntimeBundleOptions {
            minify: true,
            box_sym_mode: BoxSymMode::FastDirect,
            elide_window_slots: true,
            ..Default::default()
        },
    )
    .expect("emit typed-only closure");
    for dead in [
        "_fresh_blks",
        "_uninit_blocks",
        "_pod_ta_ctor",
        "_retyped",
        "_offset0_of",
        "_copy_window",
        "read_array",
        "write_array",
    ] {
        assert!(
            !typed_only.names.iter().any(|n| n == dead),
            "typed-only closure without alloc/alloc_zeroed must prune `{dead}`: {:?}",
            typed_only.names
        );
    }
    assert!(
        !typed_only.source.contains("enumerable:false"),
        "FastDirect typed-only closure must prune _boxes Object.defineProperty descriptor:\n{}",
        typed_only.source
    );

    let shim_path = dir.join("typed_only.mjs");
    fs::write(&shim_path, &typed_only.source).expect("write typed_only.mjs");
    let check_path = dir.join("check.mjs");
    fs::write(
        &check_path,
        format!(
            "import * as __rt from {url:?};\n\
             const shared = {{ v: {{ _0: 1 }}, len: 4 }};\n\
             const slot = __rt.t_box_new_blk_tracked(shared, 20);\n\
             if (__rt.thin(shared, 20) !== slot) throw new Error('thin(shared, 20) mismatch');\n\
             if (__rt.thin(shared, 1) !== slot) throw new Error('thin(shared, 1) mismatch');\n\
             if (!__rt.ptr_eq(slot, shared)) throw new Error('ptr_eq(slot, shared) failed');\n\
             if (__rt._track_field(shared, 'v', 0, 20) !== shared.v) throw new Error('track_field failed');\n\
             const frz = Object.freeze({{ k: 7 }});\n\
             const fslot = __rt.thin(frz, 8);\n\
             if (fslot.$b[fslot.$o] !== frz || __rt.thin(frz, 8) !== fslot) throw new Error('frozen thin failed');\n\
             const b1 = __rt.t_alloc_ta_blk(8, 0);\n\
             const b2 = __rt.t_alloc_ta_blk(8, 0);\n\
             b1.$b[0] = 42; b1.$b[1] = 99;\n\
             __rt.copy_nonoverlapping(b2, b1, 2);\n\
             __rt.copy({{ $b: b2.$b, $o: 1 }}, b2, 2);\n\
             if (b2.$b[1] !== 42 || b2.$b[2] !== 99) throw new Error('copy mismatch');\n\
             __rt.t_dealloc_maybe(slot);\n\
             __rt.t_dealloc_maybe(b1);\n\
             __rt.t_dealloc_maybe(b2);\n",
            url = format!("file://{}", shim_path.display()),
        ),
    )
    .expect("write check.mjs");
    let out = std::process::Command::new("node")
        .arg(&check_path)
        .output()
        .expect("run node");
    let _ = fs::remove_dir_all(&dir);
    assert!(
        out.status.success(),
        "node check failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
}

#[test]
fn bv_enable_modular_pruning_drops_unused_subsystems() {
    let opts = RuntimeBundleOptions {
        minify: true,
        box_sym_mode: BoxSymMode::FastDirect,
        elide_window_slots: true,
        ..RuntimeBundleOptions::default()
    };
    let opts_no_sign = RuntimeBundleOptions {
        elide_signed_byte_views: true,
        ..opts
    };

    // 1. Minimal `_bv_enable` alongside raw-alloc + hashbrown-like helpers (no `addr`, no
    //    `unscale_scalar`, no `scale_scalar`, no `pod_byte_view`, no `thin`, no `erase`, no
    //    `realloc`, no `_extract_field_back`): must prune `addr` subsystem, `_scalar_view` /
    //    `_dv_view`, `_byte_view`, `_pod_byte_view`, `_unwrap_view`, and (when
    //    `elide_signed_byte_views: true`) `byte_sign` / `_sign_views` / `_sign_view_of`.
    let base_members = [
        "alloc",
        "dealloc",
        "unscale",
        "write_bytes",
        "copy_nonoverlapping",
        "slice_from_parts",
        "byte_slice_ref",
        "read_byte",
        "write_byte",
        "read_array",
        "scale",
        "tail_ref",
    ];
    let without_bv = bundle::emit_minimal_shim_from_with_options(
        runtime_shim::shim(),
        &set(&base_members),
        RuntimeFormat::EsmModule,
        opts,
    )
    .expect("emit without _bv_enable");
    let mut with_bv_set = set(&base_members);
    with_bv_set.insert("_bv_enable".to_owned());
    let with_bv = bundle::emit_minimal_shim_from_with_options(
        runtime_shim::shim(),
        &with_bv_set,
        RuntimeFormat::EsmModule,
        opts,
    )
    .expect("emit with _bv_enable");
    let with_bv_no_sign = bundle::emit_minimal_shim_from_with_options(
        runtime_shim::shim(),
        &with_bv_set,
        RuntimeFormat::EsmModule,
        opts_no_sign,
    )
    .expect("emit with _bv_enable + elide_signed_byte_views");

    for dead in [
        "addr",
        "_addr_resolve",
        "_addr_mint",
        "_scalar_view",
        "_dv_view",
        "_arr_scalar_proxy",
        "_byte_view",
        "_byte_views",
        "_byte_view_of",
        "_pod_byte_view",
        "_unwrap_view",
    ] {
        assert!(
            !with_bv.names.iter().any(|n| n == dead),
            "modular _bv_enable without scalar/addr/thin callers must prune `{dead}`: {:?}",
            with_bv.names
        );
    }
    for dead_sign in ["byte_sign", "_sign_views", "_sign_view_of"] {
        assert!(
            !with_bv_no_sign.names.iter().any(|n| n == dead_sign),
            "elide_signed_byte_views must prune `{dead_sign}`: {:?}",
            with_bv_no_sign.names
        );
    }
    assert!(
        !with_bv_no_sign.source.contains("_bv_has_"),
        "all _bv_has_* knobs must fold away in minified output"
    );

    let delta = with_bv.source.len() as isize - without_bv.source.len() as isize;
    let delta_no_sign = with_bv_no_sign.source.len() as isize - without_bv.source.len() as isize;
    let extra_members: Vec<&String> = with_bv_no_sign
        .names
        .iter()
        .filter(|n| !without_bv.names.contains(*n))
        .collect();
    eprintln!(
        "[bv-size] no_bv={} B ({} members) | with_bv={} B ({:+} B) | no_sign={} B ({:+} B, extra={:?})",
        without_bv.source.len(),
        without_bv.names.len(),
        with_bv.source.len(),
        delta,
        with_bv_no_sign.source.len(),
        delta_no_sign,
        extra_members,
    );

    // 2. Adding `ptr_eq` + `erase` + `realloc` + `thin` (realistic larger program with `_bv_enable`).
    let mut larger = set(&base_members);
    larger.extend(
        ["ptr_eq", "erase", "realloc", "thin"]
            .into_iter()
            .map(str::to_owned),
    );
    let larger_no_bv = bundle::emit_minimal_shim_from_with_options(
        runtime_shim::shim(),
        &larger,
        RuntimeFormat::EsmModule,
        opts,
    )
    .expect("emit larger without _bv_enable");
    let mut larger_bv_set = larger.clone();
    larger_bv_set.insert("_bv_enable".to_owned());
    let larger_with_bv = bundle::emit_minimal_shim_from_with_options(
        runtime_shim::shim(),
        &larger_bv_set,
        RuntimeFormat::EsmModule,
        opts,
    )
    .expect("emit larger with _bv_enable");
    let larger_no_sign = bundle::emit_minimal_shim_from_with_options(
        runtime_shim::shim(),
        &larger_bv_set,
        RuntimeFormat::EsmModule,
        opts_no_sign,
    )
    .expect("emit larger with _bv_enable + elide_signed_byte_views");
    for dead_sign in ["byte_sign", "_sign_views", "_sign_view_of"] {
        assert!(
            !larger_no_sign.names.iter().any(|n| n == dead_sign),
            "larger bundle with elide_signed_byte_views must prune `{dead_sign}`"
        );
    }
    let extra_larger: Vec<&String> = larger_no_sign
        .names
        .iter()
        .filter(|n| !larger_no_bv.names.contains(*n))
        .collect();
    eprintln!(
        "[bv-size-larger] no_bv={} B ({} members) | with_bv={} B ({:+} B) | no_sign={} B ({:+} B, extra={:?})",
        larger_no_bv.source.len(),
        larger_no_bv.names.len(),
        larger_with_bv.source.len(),
        larger_with_bv.source.len() as isize - larger_no_bv.source.len() as isize,
        larger_no_sign.source.len(),
        larger_no_sign.source.len() as isize - larger_no_bv.source.len() as isize,
        extra_larger,
    );

    // 3. `tail_ref` + `_bv_enable` without `_extract_field_back` / `box` / `addr` / `ptr_eq` must
    //    prune `_boxes` (`_bv_enable` no longer forces `_boxes` via `TAIL_REF_BOXES_READERS`).
    let tail_only = bundle::emit_minimal_shim_from_with_options(
        runtime_shim::shim(),
        &set(&["alloc", "dealloc", "tail_ref", "_bv_enable"]),
        RuntimeFormat::EsmModule,
        opts_no_sign,
    )
    .expect("emit tail_ref + _bv_enable");
    assert!(
        !tail_only.names.iter().any(|n| n == "_boxes"),
        "tail_ref + _bv_enable without _extract_field_back must prune `_boxes`: {:?}",
        tail_only.names
    );

    // 4. `realloc` + `_bv_enable` without `scale_scalar` / `unscale_scalar` / `pod_byte_view` /
    //    `erase` must prune `_byte_view`.
    let realloc_only = bundle::emit_minimal_shim_from_with_options(
        runtime_shim::shim(),
        &set(&["alloc", "realloc", "dealloc", "write_bytes", "_bv_enable"]),
        RuntimeFormat::EsmModule,
        opts_no_sign,
    )
    .expect("emit realloc + _bv_enable");
    assert!(
        !realloc_only.names.iter().any(|n| n == "_byte_view"),
        "realloc + _bv_enable without scalar byte views must prune `_byte_view`: {:?}",
        realloc_only.names
    );

    // 5. Explicit `byte_sign` in `direct` must STILL retain `byte_sign` even if
    //    `elide_signed_byte_views: true`.
    let mut explicit_sign = with_bv_set.clone();
    explicit_sign.insert("byte_sign".to_owned());
    let kept_sign = bundle::emit_minimal_shim_from_with_options(
        runtime_shim::shim(),
        &explicit_sign,
        RuntimeFormat::EsmModule,
        opts_no_sign,
    )
    .expect("emit explicit byte_sign");
    assert!(
        kept_sign.names.iter().any(|n| n == "byte_sign"),
        "explicit byte_sign must never be elided"
    );

    // 6. Execute modular minified `_bv_enable` (both `elide_signed_byte_views: true` and `false`)
    //    in Node to verify live runtime semantics across split blocks and in-place retyped blocks.
    let dir = std::env::temp_dir().join(format!(
        "mires_rt_bv_modular_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("time")
            .as_nanos()
    ));
    fs::create_dir_all(&dir).expect("create temp dir");
    let shim_no_sign_path = dir.join("shim_no_sign.mjs");
    let shim_sign_path = dir.join("shim_sign.mjs");
    let check_path = dir.join("check.mjs");
    fs::write(&shim_no_sign_path, &larger_no_sign.source).expect("write shim_no_sign.mjs");
    fs::write(&shim_sign_path, &larger_with_bv.source).expect("write shim_sign.mjs");
    fs::write(
        &check_path,
        format!(
            "import * as rt from 'file://{url_no_sign}';\n\
             import * as rtSign from 'file://{url_sign}';\n\
             rt._bv_enable;\n\
             const raw = rt.alloc(96, 8);\n\
             const ctrl = {{ $b: raw.$b, $o: 64 }};\n\
             rt.write_bytes(ctrl, 0xff, 32);\n\
             const dataEnd = rt.unscale(ctrl, 8);\n\
             dataEnd.$b[7] = {{ k: 1 }};\n\
             if (!rt.ptr_eq(dataEnd, ctrl)) throw new Error('split ptr_eq mismatch');\n\
             const bsr = rt.byte_slice_ref({{ $b: raw.$b, $o: 64, $l: 32 }});\n\
             if (rt.read_byte({{ $b: bsr.$b, $o: bsr.$o }}) !== 0xff) throw new Error('bsr read mismatch');\n\
             rt.dealloc(raw, 96, 8);\n\
             const raw2 = rt.alloc(32, 8);\n\
             const typed = rt.unscale(raw2, 8);\n\
             typed.$b[0] = {{ v: 7 }};\n\
             if (!rt.ptr_eq(raw2, typed)) throw new Error('retyped ptr_eq mismatch');\n\
             const back = rt.thin(raw2, 8);\n\
             if (back.$b !== typed.$b || back.$o !== 0) throw new Error('retyped thin mismatch');\n\
             let threw = false;\n\
             try {{ rt.byte_slice_ref({{ $b: raw2.$b, $o: 0, $l: 8 }}); }} catch {{ threw = true; }}\n\
             if (!threw) throw new Error('non-scalar retyped byte_slice_ref must abort');\n\
             rt.dealloc(raw2, 32, 8);\n\
             rtSign._bv_enable;\n\
             const sraw = rtSign.alloc(8, 1);\n\
             rtSign.write_bytes(sraw, 0xfe, 8);\n\
             const i8s = rtSign.slice_from_parts(sraw, 8, -1);\n\
             if (rtSign.read_byte({{ $b: i8s.$b, $o: i8s.$o }}, true) !== -2) throw new Error('i8 slice mismatch');\n\
             rtSign.dealloc(sraw, 8, 1);\n",
            url_no_sign = shim_no_sign_path.display(),
            url_sign = shim_sign_path.display(),
        ),
    )
    .expect("write check.mjs");
    let out = std::process::Command::new("node")
        .arg(&check_path)
        .output()
        .expect("run node");
    let _ = fs::remove_dir_all(&dir);
    assert!(
        out.status.success(),
        "node modular _bv_enable check failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
}

#[test]
fn devtools_formatters_emit_zero_bytes_by_default_and_register_when_enabled() {
    assert!(!RuntimeBundleOptions::default().include_devtools_formatters);

    // 1. `_install_devtools_formatters` is self-contained (zero transitive runtime dependencies).
    let dev_only_closure = runtime_shim::helper_closure(&set(&[DEVTOOLS_FORMATTERS_MEMBER]));
    assert_eq!(dev_only_closure, set(&[DEVTOOLS_FORMATTERS_MEMBER]));

    // 2. Default (`include_devtools_formatters: false`) emits 0 bytes across every format.
    let release_direct = set(&["alloc", "dealloc", "bstr_in", "slice_from_parts"]);
    for format in [
        RuntimeFormat::Script,
        RuntimeFormat::EsmModule,
        RuntimeFormat::InlinePrelude,
    ] {
        for minify in [false, true] {
            let emitted = bundle::emit_minimal_shim_from_with_options(
                runtime_shim::shim(),
                &release_direct,
                format,
                RuntimeBundleOptions {
                    minify,
                    include_devtools_formatters: false,
                    ..Default::default()
                },
            )
            .expect("emit default minimal shim");
            assert!(
                !emitted
                    .names
                    .iter()
                    .any(|n| n == DEVTOOLS_FORMATTERS_MEMBER),
                "default options must never include {DEVTOOLS_FORMATTERS_MEMBER}: {:?}",
                emitted.names
            );
            assert!(
                !emitted.source.contains("devtoolsFormatters")
                    && !emitted.source.contains("mires.devtools-formatter"),
                "default options must emit 0 bytes of devtools formatters ({format:?}, minify={minify})"
            );
        }
    }
    let direct_release = emit_inline_direct_prelude_with_options(
        &release_direct,
        &BTreeSet::new(),
        RuntimeBundleOptions {
            minify: true,
            include_devtools_formatters: false,
            ..Default::default()
        },
    )
    .expect("emit direct release prelude");
    assert!(
        !direct_release.source.contains("devtoolsFormatters")
            && !direct_release.source.contains("mires.devtools-formatter"),
        "direct release prelude must emit 0 bytes of devtools formatters"
    );

    // 3. `include_devtools_formatters: true` emits valid JS even for empty `direct`, across
    //    Script, EsmModule, InlinePrelude, and InlineDirect, and registers `devtoolsFormatters`
    //    idempotently in Node.
    let dev_opts = RuntimeBundleOptions {
        include_devtools_formatters: true,
        ..Default::default()
    };
    let dev_inline_empty =
        emit_minimal_shim_with_options(&BTreeSet::new(), RuntimeFormat::InlinePrelude, dev_opts)
            .expect("emit dev inline prelude for empty direct");
    assert!(
        dev_inline_empty.contains("devtoolsFormatters"),
        "dev inline prelude must include devtools formatters:\n{dev_inline_empty}"
    );
    let dev_esm =
        emit_minimal_shim_with_options(&set(&["bstr_in"]), RuntimeFormat::EsmModule, dev_opts)
            .expect("emit dev esm");
    assert!(dev_esm.contains("devtoolsFormatters"));
    let dev_direct_min = emit_inline_direct_prelude_with_options(
        &set(&["bstr_in"]),
        &BTreeSet::new(),
        RuntimeBundleOptions {
            minify: true,
            include_devtools_formatters: true,
            ..Default::default()
        },
    )
    .expect("emit minified dev direct prelude");
    assert!(dev_direct_min.source.contains("devtoolsFormatters"));
    assert_eq!(
        dev_direct_min
            .member_idents
            .keys()
            .cloned()
            .collect::<BTreeSet<_>>(),
        set(&["bstr_in"])
    );

    let dir = temp_dir("devtools-formatters");
    let inline_path = dir.join("dev_inline.mjs");
    let esm_path = dir.join("dev_esm.mjs");
    let direct_path = dir.join("dev_direct.mjs");
    let check_path = dir.join("check.mjs");
    fs::write(
        &inline_path,
        format!("{dev_inline_empty}\nexport const rt = __rt;\n"),
    )
    .expect("write dev_inline.mjs");
    fs::write(&esm_path, &dev_esm).expect("write dev_esm.mjs");
    fs::write(&direct_path, &dev_direct_min.source).expect("write dev_direct.mjs");
    fs::write(
        &check_path,
        "import './dev_inline.mjs';\n\
         import * as esmRt from './dev_esm.mjs';\n\
         import './dev_direct.mjs';\n\
         if (!Array.isArray(globalThis.devtoolsFormatters) || globalThis.devtoolsFormatters.length !== 1) {\n\
           throw new Error('expected exactly 1 idempotent formatter, got ' + JSON.stringify(globalThis.devtoolsFormatters?.length));\n\
         }\n\
         const fmt = globalThis.devtoolsFormatters[0];\n\
         const h1 = JSON.stringify(fmt.header({ TAG: 'Some', _0: 42 }));\n\
         if (!h1.includes('Some') || !h1.includes('42')) throw new Error('bad enum header: ' + h1);\n\
         const h2 = fmt.header({ $b: new Uint8Array([104, 105]), $o: 0, $l: 2 });\n\
         if (!Array.isArray(h2) || h2[2][2] !== '&[u8; 2]' || h2[4][2] !== '\"hi\"') throw new Error('bad utf8 slice header: ' + JSON.stringify(h2));\n\
         if (fmt.header({ plain: 1 }) !== null) throw new Error('must not hijack plain objects');\n\
         if (esmRt.bstr_in('ok') !== 'ok') throw new Error('esmRt bstr_in failed');\n",
    )
    .expect("write check.mjs");
    let out = std::process::Command::new("node")
        .arg(&check_path)
        .output()
        .expect("run node");
    let _ = fs::remove_dir_all(&dir);
    assert!(
        out.status.success(),
        "node devtools formatters runtime check failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
}

#[test]
fn fn_ptr_resolve_addr_direct_pod_view_unscale_bool_and_field_byte_sign_execute_in_node() {
    let emitted = bundle::emit_minimal_shim_from_with_options(
        runtime_shim::shim(),
        &set(&[
            "alloc",
            "alloc_zeroed",
            "dealloc",
            "addr",
            "resolve_addr",
            "ptr_eq",
            "pod_view",
            "unscale_1_ind",
            "byte_sign",
            "box",
        ]),
        RuntimeFormat::EsmModule,
        RuntimeBundleOptions {
            minify: true,
            ..Default::default()
        },
    )
    .expect("emit shim with resolve_addr/pod_view/unscale_1_ind/byte_sign");
    assert!(emitted.names.iter().any(|n| n == "_live_addrs"));
    assert!(emitted.names.iter().any(|n| n == "resolve_addr"));

    let dir = temp_dir("fnptr-pod-view-runtime");
    let rt_path = dir.join("rt.mjs");
    let check_path = dir.join("check.mjs");
    fs::write(&rt_path, &emitted.source).expect("write rt.mjs");
    fs::write(
        &check_path,
        r#"
import * as rt from './rt.mjs';

// 1. JS function synthetic address + resolve_addr (both exposing & noexpose, plus multi-arg arity).
function add3(a, b, c) { return a + b + c; }
const aExposed = rt.addr(add3, 1);
if (typeof aExposed !== 'number' || aExposed < 4096) throw new Error('bad fn addr: ' + aExposed);
if (rt.resolve_addr(aExposed, 1) !== add3) throw new Error('resolve_addr(fn, 1) failed');
if (rt.resolve_addr(aExposed) !== add3) throw new Error('resolve_addr(fn) failed');
if (rt.resolve_addr(aExposed + 1, 1) !== aExposed + 1) throw new Error('fn arity must not inflate byte span');
if (!rt.ptr_eq(add3, aExposed)) throw new Error('ptr_eq(fn, addr) must be true');

function mul2(a, b) { return a * b; }
const aNoExpose = rt.addr(mul2, 1, 0);
if (rt.resolve_addr(aNoExpose, 1) !== mul2) throw new Error('noexpose fn addr must still resolve');
if (rt.resolve_addr(aNoExpose, 1)(6, 7) !== 42) throw new Error('resolved fn call failed');

// 2. pod_view direct=true rebinds pointer slots without overwriting aliased objects + preserves $l + unwraps tags.
const s1 = { $b: [10], $o: 0 };
const s2 = { $b: [20], $o: 0 };
const pSlot = rt.box(s1);
const a2 = rt.addr(s2, 4);
const pv = rt.pod_view(
  pSlot,
  (v) => (v === undefined ? undefined : rt.addr(v, 4) >>> 0),
  (v) => (v === undefined ? undefined : rt.resolve_addr(v, 4)),
  true,
);
if (pv.$b[pv.$o] !== (rt.addr(s1, 4) >>> 0)) throw new Error('pod_view ptr read mismatch');
pv.$b[pv.$o] = a2;
if (pSlot.$b[0].$b !== s2.$b) throw new Error('pod_view direct write failed to rebind');
if (s1.$b[0] !== 10 || s1.$b === s2.$b) throw new Error('pod_view direct write mutated aliased slot s1!');

const u32Slice = { $b: new Uint32Array([0xffffffff, 5]), $o: 0, $l: 2 };
const i32Slice = rt.pod_view(
  u32Slice,
  (v) => (v === undefined ? undefined : v | 0),
  (v) => (v === undefined ? undefined : v >>> 0),
  true,
  'u32>i32',
  'i32>u32',
);
if (i32Slice.$l !== 2 || i32Slice.$b[0] !== -1 || i32Slice.$b[1] !== 5) throw new Error('slice pod_view read failed');
i32Slice.$b[1] = -2;
if (u32Slice.$b[1] !== 0xfffffffe) throw new Error('slice pod_view write failed');
const backU32 = rt.pod_view(
  i32Slice,
  (v) => (v === undefined ? undefined : v >>> 0),
  (v) => (v === undefined ? undefined : v | 0),
  true,
  'i32>u32',
  'u32>i32',
);
if (backU32.$b !== u32Slice.$b || backU32.$l !== 2) throw new Error('tag unwrap failed');

// 3. unscale_1_ind(tag=1) preserves byte-backed alloc_zeroed aliasing, live u8 buffers, and b2u unwrap.
const rdBool = (v) => (v === undefined ? undefined : !!v);
const wrBool = (v) => (v === undefined ? undefined : (v ? 1 : 0));
const hz = rt.alloc_zeroed(4, 1);
const bz = rt.unscale_1_ind(hz, () => false, rdBool, wrBool, 1);
if (bz.$b[0] !== false || bz.$b[3] !== false) throw new Error('zeroed Vec<bool> read failed');
bz.$b[1] = true;
if (hz.$b[1] !== 1) throw new Error('zeroed alloc->bool write must preserve byte storage');
const bzAsU8 = rt.pod_view(bz, wrBool, rdBool, true, 'b2u', 'u2b');
if (bzAsU8.$b !== hz.$b || bzAsU8.$b[1] !== 1 || bzAsU8.$b[0] !== 0) throw new Error('bool->u8 unwrap/read failed');
bzAsU8.$b[0] = 1;
if (bz.$b[0] !== true) throw new Error('bool->u8 write failed');
const bzRoundtrip = rt.unscale_1_ind(bzAsU8, () => false, rdBool, wrBool, 1);
if (bzRoundtrip.$b[0] !== true || bzRoundtrip.$b[1] !== true) throw new Error('u8->bool roundtrip failed');
rt.dealloc(bzAsU8, 4, 1);

const liveBytes = { $b: new Uint8Array([0, 1]), $o: 0, $l: 2 };
const asBoolSlice = rt.unscale_1_ind(liveBytes, () => false, rdBool, wrBool, 1);
if (asBoolSlice.$l !== 2 || asBoolSlice.$b[0] !== false || asBoolSlice.$b[1] !== true) throw new Error('live u8->bool slice read failed');
asBoolSlice.$b[0] = true;
if (liveBytes.$b[0] !== 1) throw new Error('live u8->bool slice write failed');

// 4. byte_sign on plain JS object fields (including __proto__).
const obj = { x: 255 };
Object.defineProperty(obj, '__proto__', { value: 254, writable: true, enumerable: true, configurable: true });
const sx = rt.byte_sign({ $b: obj, $o: 'x' }, true);
if (sx.$b[sx.$o] !== -1) throw new Error('field byte_sign u8->i8 read failed: ' + sx.$b[sx.$o]);
sx.$b[sx.$o] = -3;
if (obj.x !== 253) throw new Error('field byte_sign u8->i8 write failed: ' + obj.x);
const sp = rt.byte_sign({ $b: obj, $o: '__proto__' }, true);
if (sp.$b[sp.$o] !== -2) throw new Error('__proto__ field byte_sign read failed: ' + sp.$b[sp.$o]);
sp.$b[sp.$o] = -4;
if (Object.getOwnPropertyDescriptor(obj, '__proto__').value !== 252) throw new Error('__proto__ field byte_sign write failed');
"#,
    )
    .expect("write check.mjs");
    let out = std::process::Command::new("node")
        .arg(&check_path)
        .output()
        .expect("run node");
    let _ = fs::remove_dir_all(&dir);
    assert!(
        out.status.success(),
        "node fnptr/pod_view/unscale_1_ind/byte_sign check failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
}

#[test]
fn resolve_fn_addr_and_addr_mint_identity_elision_preserve_soundness_in_node() {
    let min_opts = RuntimeBundleOptions {
        minify: true,
        ..Default::default()
    };

    // 1. `resolve_fn_addr` WITHOUT `addr`: collapses to identity and prunes `_live_addrs`,
    //    `_fn_addrs`, `resolve_addr`, `_op`, `_opaque_copy`, `_opaque_bytes`, and `_need_live_addrs`.
    let fn_no_addr = bundle::emit_minimal_shim_from_with_options(
        runtime_shim::shim(),
        &set(&["alloc", "dealloc", "copy", "ptr_eq", "resolve_fn_addr"]),
        RuntimeFormat::EsmModule,
        min_opts,
    )
    .expect("emit fn_no_addr");
    for dead in [
        "_live_addrs",
        "_fn_addrs",
        "_need_live_addrs",
        "resolve_addr",
        "_op",
        "_opaque_copy",
        "_opaque_bytes",
    ] {
        assert!(
            !fn_no_addr.names.iter().any(|n| n == dead),
            "resolve_fn_addr without addr must prune `{dead}`: {:?}",
            fn_no_addr.names
        );
    }

    // 2. `resolve_fn_addr` WITH `addr` (Leptos / pulldown-cmark / ffi-core shape, NO `resolve_addr`):
    //    keeps `_fn_addrs` + `resolve_fn_addr` while pruning `resolve_addr`, `_live_addrs`, `_op`,
    //    `_opaque_copy`, and `_opaque_bytes` so exposed data objects incur zero reverse-table tracking.
    let fn_with_addr = bundle::emit_minimal_shim_from_with_options(
        runtime_shim::shim(),
        &set(&[
            "alloc",
            "dealloc",
            "addr",
            "copy",
            "ptr_eq",
            "resolve_fn_addr",
        ]),
        RuntimeFormat::EsmModule,
        min_opts,
    )
    .expect("emit fn_with_addr");
    assert!(fn_with_addr.names.iter().any(|n| n == "_fn_addrs"));
    assert!(fn_with_addr.names.iter().any(|n| n == "resolve_fn_addr"));
    for dead in [
        "_live_addrs",
        "resolve_addr",
        "_op",
        "_opaque_copy",
        "_opaque_bytes",
    ] {
        assert!(
            !fn_with_addr.names.iter().any(|n| n == dead),
            "resolve_fn_addr + addr without resolve_addr must prune `{dead}`: {:?}",
            fn_with_addr.names
        );
    }

    // 3. `resolve_addr` WITHOUT `addr` / `_w2`: collapses to identity and prunes `_live_addrs` and
    //    `_op` / `_opaque_copy`.
    let data_no_addr = bundle::emit_minimal_shim_from_with_options(
        runtime_shim::shim(),
        &set(&["alloc", "dealloc", "copy", "ptr_eq", "resolve_addr"]),
        RuntimeFormat::EsmModule,
        min_opts,
    )
    .expect("emit data_no_addr");
    for dead in [
        "_live_addrs",
        "_need_live_addrs",
        "_op",
        "_opaque_copy",
        "_opaque_bytes",
    ] {
        assert!(
            !data_no_addr.names.iter().any(|n| n == dead),
            "resolve_addr without addr/_w2 must prune `{dead}`: {:?}",
            data_no_addr.names
        );
    }

    // 4. Negative control: `resolve_addr` WITH `addr` keeps full base + interior data recovery.
    let data_with_addr = bundle::emit_minimal_shim_from_with_options(
        runtime_shim::shim(),
        &set(&["alloc", "dealloc", "addr", "resolve_addr"]),
        RuntimeFormat::EsmModule,
        min_opts,
    )
    .expect("emit data_with_addr");
    assert!(data_with_addr.names.iter().any(|n| n == "_live_addrs"));
    assert!(data_with_addr.names.iter().any(|n| n == "resolve_addr"));

    let dir = temp_dir("resolve-fn-addr-elision");
    fs::write(dir.join("fn_no_addr.mjs"), &fn_no_addr.source).expect("write fn_no_addr.mjs");
    fs::write(dir.join("fn_with_addr.mjs"), &fn_with_addr.source).expect("write fn_with_addr.mjs");
    fs::write(dir.join("data_no_addr.mjs"), &data_no_addr.source).expect("write data_no_addr.mjs");
    fs::write(dir.join("data_with_addr.mjs"), &data_with_addr.source)
        .expect("write data_with_addr.mjs");
    let check_path = dir.join("check.mjs");
    fs::write(
        &check_path,
        r#"
import * as fnNoAddr from './fn_no_addr.mjs';
import * as fnWithAddr from './fn_with_addr.mjs';
import * as dataNoAddr from './data_no_addr.mjs';
import * as dataWithAddr from './data_with_addr.mjs';

function add2(a, b) { return a + b; }
function mul2(a, b) { return a * b; }

// 1. Identity specialization without addr minting.
if (fnNoAddr.resolve_fn_addr(add2) !== add2) throw new Error('fnNoAddr fn identity failed');
if (fnNoAddr.resolve_fn_addr(8192) !== 8192) throw new Error('fnNoAddr num identity failed');
if (dataNoAddr.resolve_addr(8192, 1) !== 8192) throw new Error('dataNoAddr identity failed');

// 2. Function-only reverse table resolves exposed + strict functions and skips data objects.
const aAdd = fnWithAddr.addr(add2, 1, 1);
const aMul = fnWithAddr.addr(mul2, 1, 0);
if (fnWithAddr.resolve_fn_addr(aAdd) !== add2) throw new Error('resolve_fn_addr exposed failed');
if (fnWithAddr.resolve_fn_addr(aMul) !== mul2) throw new Error('resolve_fn_addr strict failed');
if (fnWithAddr.resolve_fn_addr(aAdd + 1) !== aAdd + 1) throw new Error('offset fn addr must not resolve');
if (!fnWithAddr.ptr_eq(aAdd, add2) || !fnWithAddr.ptr_eq(mul2, aMul)) {
  throw new Error('ptr_eq(fn_addr, fn) must stay true under resolve_fn_addr');
}
const obj = { $b: [{ x: 1 }], $o: 0 };
const aObj = fnWithAddr.addr(obj, 4, 1);
if (fnWithAddr.resolve_fn_addr(aObj) !== aObj) throw new Error('data addr must not resolve as fn');
if (fnWithAddr._fn_addrs.size !== 2) {
  throw new Error('exposed data object must not enter _fn_addrs: size=' + fnWithAddr._fn_addrs.size);
}

// 3. Full data recovery negative control: base + interior byte offset recover cleanly.
const buf = dataWithAddr.alloc(16, 4);
buf.$b[0] = 11;
buf.$b[5] = 77;
const baseAddr = dataWithAddr.addr(buf, 1, 1);
const baseBack = dataWithAddr.resolve_addr(baseAddr, 1);
const intBack = dataWithAddr.resolve_addr(baseAddr + 5, 1);
if (baseBack.$b !== buf.$b || baseBack.$o !== 0 || baseBack.$b[0] !== 11) {
  throw new Error('data base recovery failed');
}
if (intBack.$b !== buf.$b || intBack.$o !== 5 || intBack.$b[5] !== 77) {
  throw new Error('data interior recovery failed');
}
dataWithAddr.dealloc(buf, 16, 4);
"#,
    )
    .expect("write check.mjs");
    let out = std::process::Command::new("node")
        .arg(&check_path)
        .output()
        .expect("run node");
    let _ = fs::remove_dir_all(&dir);
    assert!(
        out.status.success(),
        "node resolve_fn_addr/elision check failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
}

#[test]
fn bstr_of_without_producers_and_chunk_slice_without_blocks_prune_dead_machinery_in_node() {
    let min_opts = RuntimeBundleOptions {
        minify: true,
        ..RuntimeBundleOptions::default()
    };

    // 1. `bstr_of` without `bstr_bytes`/`bstr_bytes_const`/`bstr_utf8_bytes` specializes to
    //    `len === 0 ? "" : _bstr_units(buf, off, len)` and prunes `_bstr_src_tbl` + `new Array(8)`.
    let bstr_min = bundle::emit_minimal_shim_from_with_options(
        runtime_shim::shim(),
        &set(&["bstr_of"]),
        RuntimeFormat::EsmModule,
        min_opts,
    )
    .expect("emit bstr_of alone");
    assert!(
        !bstr_min.names.iter().any(|n| n == "_bstr_src_tbl"),
        "bstr_of without producers must prune _bstr_src_tbl: {:?}",
        bstr_min.names
    );
    assert!(
        !bstr_min.source.contains("new Array(8)"),
        "bstr_of without producers must not emit dead ring-buffer allocation:\n{}",
        bstr_min.source
    );

    // 2. Negative control: `bstr_of` WITH `bstr_bytes` keeps `_bstr_src_tbl`.
    let bstr_with_bytes = bundle::emit_minimal_shim_from_with_options(
        runtime_shim::shim(),
        &set(&["bstr_of", "bstr_bytes"]),
        RuntimeFormat::EsmModule,
        min_opts,
    )
    .expect("emit bstr_of + bstr_bytes");
    assert!(
        bstr_with_bytes.names.iter().any(|n| n == "_bstr_src_tbl"),
        "bstr_of with bstr_bytes must keep _bstr_src_tbl: {:?}",
        bstr_with_bytes.names
    );

    // 3. `chunk_slice` + `slice_from_parts` without `_blocks` folds `_blk_get(...)` -> `undefined`,
    //    drops `_blk_get` from the emitted shim, and removes dead `|| (byte !== undefined && (false))`.
    let chunk_min = bundle::emit_minimal_shim_from_with_options(
        runtime_shim::shim(),
        &set(&["chunk_slice", "slice_from_parts"]),
        RuntimeFormat::EsmModule,
        min_opts,
    )
    .expect("emit chunk_slice + slice_from_parts");
    assert!(
        !chunk_min.names.iter().any(|n| n == "_blk_get"),
        "chunk_slice without _blocks must fold and prune _blk_get: {:?}",
        chunk_min.names
    );
    assert!(
        !chunk_min.source.contains("&& (false)") && !chunk_min.source.contains("&&(false)"),
        "slice_from_parts must not retain dead `&&(false)` conjunct:\n{}",
        chunk_min.source
    );

    let dir = temp_dir("bstr-of-and-chunk-slice-elision");
    fs::write(dir.join("bstr_min.mjs"), &bstr_min.source).expect("write bstr_min.mjs");
    fs::write(dir.join("chunk_min.mjs"), &chunk_min.source).expect("write chunk_min.mjs");
    let check_path = dir.join("check.mjs");
    fs::write(
        &check_path,
        r#"
import * as bstrMin from './bstr_min.mjs';
import * as chunkMin from './chunk_min.mjs';

const bytes = new Uint8Array([104, 101, 108, 108, 111]);
if (bstrMin.bstr_of(bytes, 0, 5) !== 'hello') throw new Error('bstr_of hello failed');
if (bstrMin.bstr_of(bytes, 1, 3) !== 'ell') throw new Error('bstr_of slice failed');
if (bstrMin.bstr_of(null, 0, 0) !== '') throw new Error('bstr_of empty failed');

const u16 = new Uint16Array([10, 20, 30, 40]);
const sfp = chunkMin.slice_from_parts({ $b: u16, $o: 0 }, 4);
if (sfp.$b !== u16 || sfp.$l !== 4) throw new Error('slice_from_parts failed');
const chunks = chunkMin.chunk_slice({ $b: u16, $o: 0 }, 2, 2);
if (chunks.$l !== 2 || chunks.$b[0][0] !== 10 || chunks.$b[0][1] !== 20 || chunks.$b[1][0] !== 30 || chunks.$b[1][1] !== 40) {
  throw new Error('chunk_slice failed');
}
"#,
    )
    .expect("write check.mjs");
    let out = std::process::Command::new("node")
        .arg(&check_path)
        .output()
        .expect("run node");
    let _ = fs::remove_dir_all(&dir);
    assert!(
        out.status.success(),
        "node bstr_of/chunk_slice elision check failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
}

#[test]
fn box_child_proxy_guard_elides_weakset_when_overwrite_dead_or_closed_world() {
    let set =
        |names: &[&str]| -> BTreeSet<String> { names.iter().map(|s| (*s).to_owned()).collect() };

    // 1. Default conservative options with `overwrite` + `_track_field` + `box`: retains `new WeakSet()`.
    let guarded = bundle::emit_minimal_shim_from_with_options(
        runtime_shim::shim(),
        &set(&["overwrite", "_track_field", "box"]),
        RuntimeFormat::EsmModule,
        RuntimeBundleOptions {
            minify: true,
            box_sym_mode: BoxSymMode::FastDirect,
            elide_box_child_proxy_guard: false,
            ..Default::default()
        },
    )
    .expect("emit guarded overwrite + _track_field");
    assert!(
        guarded.source.contains("new WeakSet"),
        "default overwrite + _track_field must retain WeakSet proxy guard:\n{}",
        guarded.source
    );

    // 2. Without `overwrite`, even conservative options prune the WeakSet proxy guard.
    let no_overwrite = bundle::emit_minimal_shim_from_with_options(
        runtime_shim::shim(),
        &set(&["_track_field", "box"]),
        RuntimeFormat::EsmModule,
        RuntimeBundleOptions {
            minify: true,
            box_sym_mode: BoxSymMode::FastDirect,
            elide_box_child_proxy_guard: false,
            ..Default::default()
        },
    )
    .expect("emit _track_field without overwrite");
    assert!(
        !no_overwrite.source.contains("new WeakSet"),
        "_track_field without overwrite must prune _box_tracked WeakSet:\n{}",
        no_overwrite.source
    );

    // 3. Closed-world (`elide_box_child_proxy_guard: true`) with `overwrite` + `_track_field` + `box`:
    //    prunes `new WeakSet` while preserving recursive in-place child overwrite in Node.
    let closed_world = bundle::emit_minimal_shim_from_with_options(
        runtime_shim::shim(),
        &set(&["overwrite", "_track_field", "box"]),
        RuntimeFormat::EsmModule,
        RuntimeBundleOptions {
            minify: true,
            box_sym_mode: BoxSymMode::FastDirect,
            elide_box_child_proxy_guard: true,
            ..Default::default()
        },
    )
    .expect("emit closed-world overwrite + _track_field");
    assert!(
        !closed_world.source.contains("new WeakSet"),
        "closed-world overwrite + _track_field must prune WeakSet:\n{}",
        closed_world.source
    );

    let script_closed = bundle::emit_minimal_shim_from_with_options(
        runtime_shim::shim(),
        &set(&["overwrite", "_track_field", "box"]),
        RuntimeFormat::Script,
        RuntimeBundleOptions {
            minify: false,
            box_sym_mode: BoxSymMode::FastDirect,
            elide_box_child_proxy_guard: true,
            ..Default::default()
        },
    )
    .expect("emit script closed-world");
    assert!(
        script_closed
            .source
            .contains("globalThis.__rt._box_child_proxy_guard = false;"),
        "Script mode with elide_box_child_proxy_guard must emit false knob:\n{}",
        script_closed.source
    );

    let dir = temp_dir("box-child-proxy-guard-elision");
    fs::write(dir.join("guarded.mjs"), &guarded.source).expect("write guarded.mjs");
    fs::write(dir.join("closed.mjs"), &closed_world.source).expect("write closed.mjs");
    let check_path = dir.join("check.mjs");
    fs::write(
        &check_path,
        r#"
import * as guarded from './guarded.mjs';
import * as closed from './closed.mjs';

let traps = 0;
const proxy = new Proxy({ k: 1 }, {
  get(t, p, r) { traps++; return Reflect.get(t, p, r); }
});
const gChild = { x: 1 };
const gParent = { sub: gChild, host: proxy };
guarded._track_field(gParent, 'sub', 0, 8);
guarded.overwrite(gParent, { sub: { x: 42 }, host: { k: 2 } });
if (traps !== 0) throw new Error('guarded overwrite triggered Proxy trap: ' + traps);
if (gParent.sub !== gChild || gChild.x !== 42) throw new Error('guarded recursive overwrite failed');

const cChild = { x: 7 };
const cParent = { sub: cChild, n: 1 };
closed._track_field(cParent, 'sub', 0, 8);
closed.overwrite(cParent, { sub: { x: 99 }, n: 2 });
if (cParent.sub !== cChild || cChild.x !== 99 || cParent.n !== 2) {
  throw new Error('closed-world recursive overwrite failed');
}
"#,
    )
    .expect("write check.mjs");
    let out = std::process::Command::new("node")
        .arg(&check_path)
        .output()
        .expect("run node");
    let _ = fs::remove_dir_all(&dir);
    assert!(
        out.status.success(),
        "node box_child_proxy_guard check failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
}

#[test]
fn write_bytes_agg_and_write_array_indirect_knobs_prune_dead_helpers() {
    let set =
        |names: &[&str]| -> BTreeSet<String> { names.iter().map(|s| (*s).to_owned()).collect() };

    let wb_full = bundle::emit_minimal_shim_from_with_options(
        runtime_shim::shim(),
        &set(&["write_bytes"]),
        RuntimeFormat::EsmModule,
        RuntimeBundleOptions {
            minify: true,
            ..Default::default()
        },
    )
    .expect("emit default write_bytes");
    assert!(
        wb_full.names.iter().any(|n| n == "_wb_pattern")
            && wb_full.names.iter().any(|n| n == "_wb_fill_obj")
            && wb_full.names.iter().any(|n| n == "overwrite"),
        "conservative write_bytes must keep aggregate helpers & overwrite: {:?}",
        wb_full.names
    );

    let wb_byte_only = bundle::emit_minimal_shim_from_with_options(
        runtime_shim::shim(),
        &set(&["write_bytes"]),
        RuntimeFormat::EsmModule,
        RuntimeBundleOptions {
            minify: true,
            elide_write_bytes_agg: true,
            ..Default::default()
        },
    )
    .expect("emit 1-byte write_bytes");
    for dead in [
        "_wb_has_agg",
        "_wb_pattern",
        "_wb_fill_obj",
        "write_array",
        "overwrite",
        "_put",
    ] {
        assert!(
            !wb_byte_only.names.iter().any(|n| n == dead),
            "elide_write_bytes_agg=true must prune `{dead}`: {:?}",
            wb_byte_only.names
        );
    }
    assert!(
        wb_byte_only.source.len() + 2500 < wb_full.source.len(),
        "elide_write_bytes_agg=true must substantially shrink write_bytes ({} vs {})",
        wb_byte_only.source.len(),
        wb_full.source.len(),
    );

    let wa_full = bundle::emit_minimal_shim_from_with_options(
        runtime_shim::shim(),
        &set(&["write_array"]),
        RuntimeFormat::EsmModule,
        RuntimeBundleOptions {
            minify: true,
            ..Default::default()
        },
    )
    .expect("emit default write_array");
    assert!(
        wa_full.names.iter().any(|n| n == "_put") && wa_full.names.iter().any(|n| n == "overwrite"),
        "conservative write_array must keep _put & overwrite: {:?}",
        wa_full.names
    );

    let wa_direct = bundle::emit_minimal_shim_from_with_options(
        runtime_shim::shim(),
        &set(&["write_array"]),
        RuntimeFormat::EsmModule,
        RuntimeBundleOptions {
            minify: true,
            elide_write_array_indirect: true,
            ..Default::default()
        },
    )
    .expect("emit direct write_array");
    for dead in ["_wa_has_indirect", "_put", "overwrite"] {
        assert!(
            !wa_direct.names.iter().any(|n| n == dead),
            "elide_write_array_indirect=true without copy must prune `{dead}`: {:?}",
            wa_direct.names
        );
    }
    assert!(
        wa_direct.source.len() + 1500 < wa_full.source.len(),
        "elide_write_array_indirect=true must substantially shrink write_array ({} vs {})",
        wa_direct.source.len(),
        wa_full.source.len(),
    );

    // With `copy` + window slots active, `_copy_window` can still call `write_array(..., indirect)`
    // so `WaHasIndirect` MUST stay active even when `elide_write_array_indirect = true`.
    let wa_with_copy_window = bundle::emit_minimal_shim_from_with_options(
        runtime_shim::shim(),
        &set(&["write_array", "copy"]),
        RuntimeFormat::EsmModule,
        RuntimeBundleOptions {
            minify: true,
            elide_window_slots: false,
            elide_write_array_indirect: true,
            ..Default::default()
        },
    )
    .expect("emit write_array + copy with windows");
    assert!(
        wa_with_copy_window.names.iter().any(|n| n == "_put"),
        "write_array + copy with windows must retain _put: {:?}",
        wa_with_copy_window.names
    );

    let dir = temp_dir("wb-wa-elision-exec");
    fs::write(dir.join("wb.mjs"), &wb_byte_only.source).expect("write wb.mjs");
    fs::write(dir.join("wa.mjs"), &wa_direct.source).expect("write wa.mjs");
    let check_path = dir.join("check.mjs");
    fs::write(
        &check_path,
        r#"
import * as wb from './wb.mjs';
import * as wa from './wa.mjs';

const bytes = new Uint8Array(6);
wb.write_bytes({ $b: bytes, $o: 1 }, 0xab, 4);
if (bytes[0] !== 0 || bytes[1] !== 0xab || bytes[4] !== 0xab || bytes[5] !== 0) {
  throw new Error('wb u8 failed: ' + Array.from(bytes));
}
const obj = { f: 0 };
wb.write_bytes({ $b: obj, $o: 'f' }, 7, 1);
if (obj.f !== 7) throw new Error('wb field failed: ' + obj.f);

const win = new Uint32Array(6);
wa.write_array({ $b: win, $o: 2, $w: 3 }, new Uint32Array([10, 20, 30]));
if (win[2] !== 10 || win[3] !== 20 || win[4] !== 30 || win[5] !== 0) {
  throw new Error('wa window failed: ' + Array.from(win));
}
"#,
    )
    .expect("write check.mjs");
    let out = std::process::Command::new("node")
        .arg(&check_path)
        .output()
        .expect("run node");
    let _ = fs::remove_dir_all(&dir);
    assert!(
        out.status.success(),
        "node wb/wa elision check failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
}
