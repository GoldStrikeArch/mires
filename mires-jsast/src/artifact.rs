//! The linker-owned deployment graph. Paths are relative to the manifest, and SHA-256
//! checksums bind packaging to the exact programs, maps, and declarations the linker emitted.

use std::collections::BTreeSet;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

pub use mires_config::{
    Artifact, ArtifactKind, ArtifactManifest, Entry, EntryKind, ReactArtifactReport,
    ReactComponentReport, ReactComponentRole, ReactPlugin, ReactPluginUsage, ReactRenderer,
    ReactRendererReason, RuntimeRequirement, SafeRelPath as ArtifactPath,
    SafeRelPathError as ArtifactPathError, Sha256Hex, Sha256HexError, ARTIFACT_SCHEMA,
    REACT_REPORT_SCHEMA,
};

/// Computes the canonical lowercase hexadecimal SHA-256 digest of `bytes`.
#[must_use]
pub fn sha256(bytes: &[u8]) -> String {
    Sha256Hex::digest(bytes).into_string()
}

/// Returns the `.artifacts.json` manifest path corresponding to `program`.
#[must_use]
pub fn manifest_path(program: &Path) -> PathBuf {
    let mut path = program.as_os_str().to_os_string();
    path.push(".artifacts.json");
    PathBuf::from(path)
}

/// Proof-carrying wrapper around an [`ArtifactManifest`] that has passed structural, schema,
/// path-containment, and checksum validation.
///
/// Because the inner manifest is private and immutable through this handle, downstream operations
/// ([`ValidatedManifest::write`], [`ValidatedManifest::reachable`], [`ValidatedManifest::verify`])
/// execute directly without re-running validation.
///
/// ```compile_fail
/// use mires_jsast::artifact::{ArtifactManifest, ValidatedManifest};
/// // Inner field is private so unvalidated manifests cannot be forged directly.
/// fn forge(raw: ArtifactManifest) -> ValidatedManifest {
///     ValidatedManifest(raw)
/// }
/// ```
#[derive(Clone, Debug)]
pub struct ValidatedManifest(ArtifactManifest);

impl ValidatedManifest {
    /// Validates `manifest` and returns a proof-carrying [`ValidatedManifest`].
    ///
    /// # Errors
    ///
    /// Returns [`io::ErrorKind::InvalidData`] if schema versions, policies, relative paths,
    /// checksums, or internal artifact/entry edges are invalid.
    pub fn validate(manifest: ArtifactManifest) -> io::Result<Self> {
        validate_manifest_ref(&manifest)?;
        Ok(Self(manifest))
    }

    /// Reads and validates an artifact manifest from `path`.
    ///
    /// # Errors
    ///
    /// Returns an [`io::Error`] if reading, JSON deserialization, or validation fails.
    pub fn read(path: &Path) -> io::Result<Self> {
        let manifest: ArtifactManifest = serde_json::from_slice(&fs::read(path)?)
            .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;
        Self::validate(manifest)
    }

    /// Borrows the validated [`ArtifactManifest`] without exposing mutable access.
    #[must_use]
    pub fn manifest(&self) -> &ArtifactManifest {
        &self.0
    }

    /// Unwraps this proof back into a mutable [`ArtifactManifest`].
    ///
    /// Any subsequent mutation invalidates the proof; callers must re-validate before treating it
    /// as a [`ValidatedManifest`] again.
    #[must_use]
    pub fn into_inner(self) -> ArtifactManifest {
        self.0
    }

    /// Writes this already-validated manifest to `path` without re-validating it.
    ///
    /// # Errors
    ///
    /// Returns an [`io::Error`] if serialization or writing to disk fails.
    pub fn write(&self, path: &Path) -> io::Result<()> {
        write_validated_manifest(&self.0, path)
    }

    /// Unique compiler-owned resources reachable from `entry`, including debug/declaration edges,
    /// computed without re-validating the manifest.
    ///
    /// # Errors
    ///
    /// Returns [`io::ErrorKind::NotFound`] if `entry` is not present in the manifest.
    pub fn reachable(&self, entry: &str) -> io::Result<BTreeSet<ArtifactPath>> {
        reachable_validated_paths(&self.0, entry)
    }

    /// Verifies every referenced on-disk artifact in `directory` without re-validating the
    /// manifest's internal structure, promoting the proof to [`VerifiedManifest`].
    ///
    /// # Errors
    ///
    /// Returns an [`io::Error`] if any file cannot be canonicalized/read, escapes `directory` via
    /// a symlink, or disagrees with its recorded byte length or SHA-256 digest.
    pub fn verify(self, directory: &Path) -> io::Result<VerifiedManifest> {
        let directory = verify_validated_manifest(&self.0, directory)?;
        Ok(VerifiedManifest {
            manifest: self,
            directory,
        })
    }

    /// Verifies every referenced on-disk artifact in `directory` while keeping a borrow of `self`.
    ///
    /// # Errors
    ///
    /// Returns an [`io::Error`] if any file cannot be read, escapes `directory`, or fails digest
    /// verification.
    pub fn verify_ref(&self, directory: &Path) -> io::Result<()> {
        verify_validated_manifest(&self.0, directory).map(|_| ())
    }
}

/// Proof-carrying wrapper around a [`ValidatedManifest`] whose referenced on-disk artifact files
/// have all passed package-containment, byte-length, and SHA-256 digest verification.
///
/// ```compile_fail
/// use std::path::PathBuf;
/// use mires_jsast::artifact::{ValidatedManifest, VerifiedManifest};
/// // Fields are private so disk verification cannot be forged without calling `verify`.
/// fn forge(manifest: ValidatedManifest, directory: PathBuf) -> VerifiedManifest {
///     VerifiedManifest { manifest, directory }
/// }
/// ```
#[derive(Clone, Debug)]
pub struct VerifiedManifest {
    manifest: ValidatedManifest,
    directory: PathBuf,
}

impl VerifiedManifest {
    /// Reads, validates, and verifies an artifact manifest and all of its on-disk artifacts in one
    /// pass (never re-validating the manifest).
    ///
    /// # Errors
    ///
    /// Returns an [`io::Error`] if reading, validation, or on-disk verification fails.
    pub fn read_and_verify(manifest_path: &Path, directory: &Path) -> io::Result<Self> {
        ValidatedManifest::read(manifest_path)?.verify(directory)
    }

    /// Borrows the underlying [`ValidatedManifest`].
    #[must_use]
    pub fn validated(&self) -> &ValidatedManifest {
        &self.manifest
    }

    /// Borrows the underlying [`ArtifactManifest`].
    #[must_use]
    pub fn manifest(&self) -> &ArtifactManifest {
        self.manifest.manifest()
    }

    /// Returns the canonicalized root directory against which the artifacts were verified.
    #[must_use]
    pub fn directory(&self) -> &Path {
        &self.directory
    }

    /// Unique compiler-owned resources reachable from `entry` without re-validating the manifest.
    ///
    /// # Errors
    ///
    /// Returns [`io::ErrorKind::NotFound`] if `entry` is not present in the manifest.
    pub fn reachable(&self, entry: &str) -> io::Result<BTreeSet<ArtifactPath>> {
        self.manifest.reachable(entry)
    }

    /// Downgrades this proof back to [`ValidatedManifest`].
    #[must_use]
    pub fn into_validated(self) -> ValidatedManifest {
        self.manifest
    }

    /// Unwraps this proof back into a mutable [`ArtifactManifest`].
    #[must_use]
    pub fn into_inner(self) -> ArtifactManifest {
        self.manifest.into_inner()
    }
}

fn validate_manifest_ref(manifest: &ArtifactManifest) -> io::Result<()> {
    let invalid = |message: String| io::Error::new(io::ErrorKind::InvalidData, message);
    if manifest.schema != ARTIFACT_SCHEMA {
        return Err(invalid(format!(
            "artifact schema {} is unsupported",
            manifest.schema
        )));
    }
    if manifest.object_format != mires_object::object::FORMAT_VERSION
        || manifest.jir_schema != mires_object::jir::JIR_SCHEMA
    {
        return Err(invalid(
            "artifact compiler/schema compatibility mismatch".to_owned(),
        ));
    }
    if manifest.semantic_policy != "faithful"
        || !matches!(manifest.syntax_ceiling.as_str(), "2018" | "2020" | "latest")
    {
        return Err(invalid(
            "unsupported artifact semantic policy or syntax ceiling".to_owned(),
        ));
    }
    if let Some(react) = &manifest.react {
        if react.schema != REACT_REPORT_SCHEMA {
            return Err(invalid(format!(
                "react report schema {} is unsupported",
                react.schema
            )));
        }
    }
    for (name, artifact) in &manifest.artifacts {
        ArtifactPath::parse(name).map_err(|err| invalid(err.to_string()))?;
        for (edge, expected) in [
            (artifact.source_map.as_ref(), ArtifactKind::SourceMap),
            (artifact.declarations.as_ref(), ArtifactKind::Declarations),
        ] {
            if let Some(edge) = edge {
                if manifest.artifacts.get(edge).map(|a| a.kind) != Some(expected) {
                    return Err(invalid(format!(
                        "{name} has an invalid {expected:?} edge: {edge}"
                    )));
                }
            }
        }
        for target in artifact.imports.values().flatten() {
            if !matches!(
                manifest.artifacts.get(target).map(|a| a.kind),
                Some(ArtifactKind::Program | ArtifactKind::Runtime)
            ) {
                return Err(invalid(format!(
                    "{name} imports a missing program: {target}"
                )));
            }
        }
        if let Some(runtime) = &artifact.runtime {
            if Sha256Hex::parse(&runtime.source_sha256).is_err() {
                return Err(invalid(format!(
                    "{name} has an invalid runtime source checksum"
                )));
            }
            if !runtime.direct.is_subset(&runtime.closure) {
                return Err(invalid(format!(
                    "{name} runtime closure omits direct requirements"
                )));
            }
            if !runtime.external.is_disjoint(&runtime.closure) {
                return Err(invalid(format!(
                    "{name} external runtime members overlap canonical helpers"
                )));
            }
            if let Some(module) = &runtime.module {
                if !artifact.imports.contains_key(module) {
                    return Err(invalid(format!(
                        "{name} does not import its declared runtime: {module}"
                    )));
                }
            }
            if let Some(provider) = &runtime.artifact {
                if manifest.artifacts.get(provider).map(|a| a.kind) != Some(ArtifactKind::Runtime)
                    || runtime.module.as_ref().is_some_and(|module| {
                        artifact.imports.get(module) != Some(&Some(provider.clone()))
                    })
                {
                    return Err(invalid(format!(
                        "{name} runtime provider disagrees with its import graph"
                    )));
                }
            }
        }
    }
    for (name, entry) in &manifest.entries {
        if manifest.artifacts.get(&entry.program).map(|a| a.kind) != Some(ArtifactKind::Program) {
            return Err(invalid(format!(
                "entry {name} names a missing program: {}",
                entry.program
            )));
        }
        if !entry.kind.is_shared() && entry.roots.is_empty() {
            return Err(invalid(format!("entry {name} has no roots")));
        }
        if entry
            .roots
            .values()
            .any(|root| !manifest.artifacts[&entry.program].items.contains(root))
        {
            return Err(invalid(format!(
                "entry {name} names a root outside its program"
            )));
        }
    }
    Ok(())
}

fn write_validated_manifest(manifest: &ArtifactManifest, path: &Path) -> io::Result<()> {
    let mut bytes = serde_json::to_vec_pretty(manifest)
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;
    bytes.push(b'\n');
    fs::write(path, bytes)
}

fn verify_validated_manifest(manifest: &ArtifactManifest, directory: &Path) -> io::Result<PathBuf> {
    let directory = fs::canonicalize(directory)?;
    for (name, artifact) in &manifest.artifacts {
        let path = fs::canonicalize(directory.join(name))?;
        if !path.starts_with(&directory) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("artifact symlink escapes its package: {name}"),
            ));
        }
        let bytes = fs::read(path)?;
        if bytes.len() as u64 != artifact.bytes || Sha256Hex::digest(&bytes) != artifact.sha256 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("artifact bytes disagree with linker manifest: {name}"),
            ));
        }
    }
    Ok(directory)
}

fn reachable_validated_paths(
    manifest: &ArtifactManifest,
    entry: &str,
) -> io::Result<BTreeSet<ArtifactPath>> {
    let entry = manifest
        .entries
        .get(entry)
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "unknown entry"))?;
    let mut pending = vec![entry.program.as_str()];
    let mut visited = BTreeSet::new();
    let mut reachable = BTreeSet::new();
    while let Some(name) = pending.pop() {
        if !visited.insert(name) {
            continue;
        }
        let validated_path = ArtifactPath::parse(name)
            .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))?;
        reachable.insert(validated_path);
        let artifact = &manifest.artifacts[name];
        pending.extend(artifact.imports.values().flatten().map(String::as_str));
        pending.extend(artifact.source_map.as_deref());
        pending.extend(artifact.declarations.as_deref());
        pending.extend(
            artifact
                .runtime
                .iter()
                .filter_map(|runtime| runtime.artifact.as_deref()),
        );
    }
    Ok(reachable)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "mires-jsast-artifact-{tag}-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    fn valid_manifest(program_bytes: &[u8]) -> ArtifactManifest {
        let mut program = Artifact::new(ArtifactKind::Program, program_bytes);
        program.items.insert("export:main".to_owned());
        program.exports.insert("main".to_owned());
        ArtifactManifest {
            schema: ARTIFACT_SCHEMA,
            object_format: mires_object::object::FORMAT_VERSION,
            jir_schema: mires_object::jir::JIR_SCHEMA,
            semantic_policy: "faithful".to_owned(),
            syntax_ceiling: "latest".to_owned(),
            entries: BTreeMap::from([(
                "app".to_owned(),
                Entry {
                    kind: EntryKind::Entry,
                    program: "app.mjs".to_owned(),
                    roots: BTreeMap::from([("main".to_owned(), "export:main".to_owned())]),
                },
            )]),
            artifacts: BTreeMap::from([("app.mjs".to_owned(), program)]),
            react: None,
        }
    }

    #[test]
    fn sha256_hex_enforces_64_lowercase_hex_chars_and_serde_round_trips() {
        let lower = "0123456789abcdef".repeat(4);
        let parsed = Sha256Hex::parse(&lower).unwrap();
        assert_eq!(parsed, lower);
        assert_eq!(parsed, lower.as_str());
        assert_eq!(parsed.as_str(), lower);

        let upper = format!("  {} \n", lower.to_ascii_uppercase());
        assert_eq!(Sha256Hex::parse_normalized(&upper).unwrap(), parsed);
        assert_eq!(
            Sha256Hex::parse(&lower.to_ascii_uppercase()),
            Err(Sha256HexError::InvalidChar('A'))
        );
        assert_eq!(
            Sha256Hex::parse("deadbeef"),
            Err(Sha256HexError::InvalidLength(8))
        );

        let json = serde_json::to_string(&parsed).unwrap();
        assert_eq!(json, format!("\"{lower}\""));
        let decoded: Sha256Hex = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, parsed);
        assert!(serde_json::from_str::<Sha256Hex>("\"not-a-digest\"").is_err());

        let digest = Sha256Hex::digest(b"hello");
        assert_eq!(digest.as_str(), sha256(b"hello"));
    }

    #[test]
    fn artifact_path_accepts_safe_relative_paths_and_rejects_escapes() {
        assert_eq!(ArtifactPath::parse("app.mjs").unwrap(), "app.mjs");
        assert_eq!(
            ArtifactPath::parse("chunks/island.mjs").unwrap(),
            "chunks/island.mjs"
        );
        assert_eq!(
            ArtifactPath::from_file_name(Path::new("/tmp/out/app.mjs")).unwrap(),
            "app.mjs"
        );

        assert_eq!(ArtifactPath::parse(""), Err(ArtifactPathError::Empty));
        assert_eq!(
            ArtifactPath::parse("../escape.mjs"),
            Err(ArtifactPathError::ParentTraversal)
        );
        assert_eq!(
            ArtifactPath::parse("/abs/app.mjs"),
            Err(ArtifactPathError::Absolute)
        );
        assert_eq!(
            ArtifactPath::parse("a\\b.mjs"),
            Err(ArtifactPathError::Backslash)
        );
        assert_eq!(
            ArtifactPath::parse("a//b.mjs"),
            Err(ArtifactPathError::EmptySegment)
        );
        assert_eq!(
            ArtifactPath::parse("./app.mjs"),
            Err(ArtifactPathError::CurDirSegment)
        );
        assert!(serde_json::from_str::<ArtifactPath>("\"../bad.js\"").is_err());
    }

    #[test]
    fn validated_and_verified_manifest_round_trip_and_detect_tampering() {
        let dir = temp_dir("round-trip");
        let js = b"export function main() { return 1; }\n";
        fs::write(dir.join("app.mjs"), js).expect("write app.mjs");

        let validated = ValidatedManifest::validate(valid_manifest(js)).expect("validate");
        let manifest_file = manifest_path(&dir.join("app.mjs"));
        validated.write(&manifest_file).expect("write manifest");

        let reachable = validated.reachable("app").expect("reachable");
        assert_eq!(
            reachable,
            BTreeSet::from([ArtifactPath::parse("app.mjs").unwrap()])
        );

        let verified = VerifiedManifest::read_and_verify(&manifest_file, &dir)
            .expect("read_and_verify succeeds");
        assert_eq!(verified.manifest().entries.len(), 1);
        assert_eq!(verified.directory(), fs::canonicalize(&dir).unwrap());
        assert_eq!(verified.reachable("app").unwrap(), reachable);

        // Tampering with on-disk bytes must fail verification.
        fs::write(
            dir.join("app.mjs"),
            b"export function main() { return 2; }\n",
        )
        .expect("tamper app.mjs");
        assert!(VerifiedManifest::read_and_verify(&manifest_file, &dir).is_err());

        // Syntax ceiling accepts 2018, 2020, and latest, and rejects unsupported values.
        for ceiling in ["2018", "2020", "latest"] {
            let mut m = valid_manifest(js);
            m.syntax_ceiling = ceiling.to_owned();
            assert!(
                ValidatedManifest::validate(m).is_ok(),
                "expected `{ceiling}` to validate"
            );
        }
        let mut bad_ceiling = valid_manifest(js);
        bad_ceiling.syntax_ceiling = "2021".to_owned();
        assert!(ValidatedManifest::validate(bad_ceiling).is_err());

        // Malformed manifest path must be rejected at validation.
        let mut bad = valid_manifest(js);
        let art = bad.artifacts.remove("app.mjs").unwrap();
        bad.artifacts.insert("../evil.mjs".to_owned(), art);
        assert!(ValidatedManifest::validate(bad).is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn react_artifact_report_omitted_when_none_and_round_trips_when_some() {
        let js = b"export function App() { return null; }\n";
        let plain = valid_manifest(js);
        let plain_json = serde_json::to_string(&plain).expect("serialize plain manifest");
        assert!(
            !plain_json.contains("\"react\""),
            "non-React manifest must omit `react` field: {plain_json}"
        );

        let mut with_react = valid_manifest(js);
        with_react.react = Some(ReactArtifactReport {
            schema: REACT_REPORT_SCHEMA,
            browser_dom_only: true,
            templates_synthesized: 2,
            custom_hooks_memoized: 1,
            callbacks_stabilized: 3,
            zero_copy_slots: 4,
            scalar_states_unboxed: 2,
            plugins: ReactPluginUsage {
                templates: true,
                style: true,
                ..ReactPluginUsage::default()
            },
            components: vec![
                ReactComponentReport {
                    name: "App".to_owned(),
                    role: ReactComponentRole::ExportedRoot,
                    renderer: ReactRenderer::DirectDom,
                    reason: None,
                    memo_scopes: 3,
                    keyed_lists: 1,
                    templates: 2,
                    callbacks_stabilized: 3,
                    direct_hooks: true,
                },
                ReactComponentReport {
                    name: "InteropPanel".to_owned(),
                    role: ReactComponentRole::ExportedRoot,
                    renderer: ReactRenderer::ReactVdom,
                    reason: Some(ReactRendererReason::ForcedReactAttr),
                    memo_scopes: 2,
                    keyed_lists: 0,
                    templates: 0,
                    callbacks_stabilized: 0,
                    direct_hooks: false,
                },
            ],
        });
        let validated = ValidatedManifest::validate(with_react.clone()).expect("validate react");
        let encoded = serde_json::to_string(validated.manifest()).expect("encode react");
        let decoded: ArtifactManifest = serde_json::from_str(&encoded).expect("decode react");
        assert_eq!(decoded.react, with_react.react);
        let react_report = decoded.react.as_ref().unwrap();
        assert_eq!(
            react_report.to_json_string().unwrap(),
            serde_json::to_string(react_report).unwrap()
        );
        assert_eq!(
            react_report.to_json_pretty().unwrap(),
            serde_json::to_string_pretty(react_report).unwrap()
        );
        let empty_report = ReactArtifactReport {
            schema: REACT_REPORT_SCHEMA,
            ..ReactArtifactReport::default()
        };
        assert_eq!(
            empty_report.to_json_string().unwrap(),
            serde_json::to_string(&empty_report).unwrap()
        );
        assert_eq!(
            empty_report.to_json_pretty().unwrap(),
            serde_json::to_string_pretty(&empty_report).unwrap()
        );
        let table = react_report.format_table();
        assert!(table.contains("App") && table.contains("direct-dom"));
        assert!(table.contains("InteropPanel") && table.contains("forced-react-attr"));

        let mut bad_schema = with_react;
        bad_schema.react.as_mut().unwrap().schema = 999;
        assert!(ValidatedManifest::validate(bad_schema).is_err());
    }
}
