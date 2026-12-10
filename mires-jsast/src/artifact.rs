//! The linker-owned deployment graph. Paths are relative to the manifest, and SHA-256
//! checksums bind packaging to the exact programs, maps, and declarations the linker emitted.

use std::borrow::Borrow;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::io;
use std::path::{Component, Path, PathBuf};
use std::str::FromStr;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub use rcgjs_object::artifact::{EntryRole, ARTIFACT_SCHEMA};

/// Reason a candidate SHA-256 hex digest was rejected by [`Sha256Hex`].
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum Sha256HexError {
    /// Input did not have exactly 64 characters.
    InvalidLength(usize),
    /// Input contained a character outside lowercase ASCII hex (`0-9`, `a-f`).
    InvalidChar(char),
}

impl fmt::Display for Sha256HexError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidLength(len) => {
                write!(f, "expected 64 hexadecimal characters, got {len}")
            }
            Self::InvalidChar(ch) => {
                write!(f, "invalid hexadecimal character `{ch}` in SHA-256 digest")
            }
        }
    }
}

impl std::error::Error for Sha256HexError {}

/// Validated 64-character lowercase hexadecimal SHA-256 digest (`[0-9a-f]{64}`).
///
/// Serializes transparently as a JSON string while rejecting malformed digests at
/// deserialization time.
///
/// ```compile_fail
/// use mires_jsast::artifact::Sha256Hex;
/// // Inner field is private so malformed digests cannot be forged directly.
/// let _forged = Sha256Hex("not-a-sha256".to_owned());
/// ```
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct Sha256Hex(String);

impl Sha256Hex {
    /// Expected length of a hexadecimal SHA-256 digest in ASCII characters.
    pub const HEX_LEN: usize = 64;

    /// Strictly validates `raw` as 64 lowercase ASCII hexadecimal characters (`0-9`, `a-f`).
    ///
    /// # Errors
    ///
    /// Returns [`Sha256HexError`] if `raw` does not have length 64 or contains uppercase or
    /// non-hex characters.
    pub fn parse(raw: &str) -> Result<Self, Sha256HexError> {
        if raw.len() != Self::HEX_LEN {
            return Err(Sha256HexError::InvalidLength(raw.len()));
        }
        for ch in raw.chars() {
            if !matches!(ch, '0'..='9' | 'a'..='f') {
                return Err(Sha256HexError::InvalidChar(ch));
            }
        }
        Ok(Self(raw.to_owned()))
    }

    /// Validates `raw` after trimming whitespace, accepting uppercase or lowercase ASCII hex and
    /// normalizing to canonical lowercase.
    ///
    /// # Errors
    ///
    /// Returns [`Sha256HexError`] if the trimmed input does not have length 64 or contains
    /// non-hex characters.
    pub fn parse_normalized(raw: &str) -> Result<Self, Sha256HexError> {
        let trimmed = raw.trim();
        if trimmed.len() != Self::HEX_LEN {
            return Err(Sha256HexError::InvalidLength(trimmed.len()));
        }
        let mut out = String::with_capacity(Self::HEX_LEN);
        for ch in trimmed.chars() {
            if !ch.is_ascii_hexdigit() {
                return Err(Sha256HexError::InvalidChar(ch));
            }
            out.push(ch.to_ascii_lowercase());
        }
        Ok(Self(out))
    }

    /// Computes the SHA-256 digest of `bytes`.
    #[must_use]
    pub fn digest(bytes: &[u8]) -> Self {
        Self(format!("{:x}", Sha256::digest(bytes)))
    }

    /// Borrows the 64-character lowercase hex digest string.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Consumes this wrapper and returns the owned hex string.
    #[must_use]
    pub fn into_string(self) -> String {
        self.0
    }
}

impl AsRef<str> for Sha256Hex {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl AsRef<[u8]> for Sha256Hex {
    fn as_ref(&self) -> &[u8] {
        self.0.as_bytes()
    }
}

impl Borrow<str> for Sha256Hex {
    fn borrow(&self) -> &str {
        self.as_str()
    }
}

impl fmt::Display for Sha256Hex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Sha256Hex {
    type Err = Sha256HexError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

impl TryFrom<String> for Sha256Hex {
    type Error = Sha256HexError;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        Self::parse(&value)
    }
}

impl From<Sha256Hex> for String {
    fn from(digest: Sha256Hex) -> Self {
        digest.0
    }
}

impl PartialEq<str> for Sha256Hex {
    fn eq(&self, other: &str) -> bool {
        self.0 == other
    }
}

impl PartialEq<&str> for Sha256Hex {
    fn eq(&self, other: &&str) -> bool {
        self.0 == *other
    }
}

impl PartialEq<String> for Sha256Hex {
    fn eq(&self, other: &String) -> bool {
        self.0 == *other
    }
}

/// Reason a candidate relative artifact path was rejected by [`ArtifactPath`].
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub enum ArtifactPathError {
    /// Path was empty or had no file-name component.
    Empty,
    /// File name was not valid UTF-8.
    NonUtf8,
    /// Path contained a backslash, empty segment, `.` / `..`, or non-normal path component.
    EscapesPackage(String),
}

impl fmt::Display for ArtifactPathError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => f.write_str("artifact path must not be empty"),
            Self::NonUtf8 => f.write_str("artifact path must be valid UTF-8"),
            Self::EscapesPackage(path) => {
                write!(f, "artifact path escapes its package: {path}")
            }
        }
    }
}

impl std::error::Error for ArtifactPathError {}

/// Validated non-empty package-relative artifact path.
///
/// Uses POSIX `/` separators, rejects backslashes, empty segments, `.` / `..`, and any
/// non-[`Component::Normal`] path component so joining it to a package root can never escape the
/// package directory lexically.
///
/// ```compile_fail
/// use mires_jsast::artifact::ArtifactPath;
/// // Inner field is private so escaping paths cannot be forged directly.
/// let _forged = ArtifactPath("../escape.js".to_owned());
/// ```
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct ArtifactPath(String);

impl ArtifactPath {
    /// Validates `raw` as a safe, non-empty package-relative artifact path.
    ///
    /// # Errors
    ///
    /// Returns [`ArtifactPathError`] if `raw` is empty or escapes its package root.
    pub fn parse(raw: &str) -> Result<Self, ArtifactPathError> {
        if raw.is_empty() {
            return Err(ArtifactPathError::Empty);
        }
        if !relative_artifact_path(raw) {
            return Err(ArtifactPathError::EscapesPackage(raw.to_owned()));
        }
        Ok(Self(raw.to_owned()))
    }

    /// Extracts the UTF-8 file name of `path` and validates it as an [`ArtifactPath`].
    ///
    /// # Errors
    ///
    /// Returns [`ArtifactPathError::Empty`] if `path` has no file name,
    /// [`ArtifactPathError::NonUtf8`] if it is not valid UTF-8, or
    /// [`ArtifactPathError::EscapesPackage`] if the file name is not a safe relative path.
    pub fn from_file_name(path: &Path) -> Result<Self, ArtifactPathError> {
        let Some(file_name) = path.file_name() else {
            return Err(ArtifactPathError::Empty);
        };
        let Some(name) = file_name.to_str() else {
            return Err(ArtifactPathError::NonUtf8);
        };
        Self::parse(name)
    }

    /// Borrows the validated relative path string.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Borrows the validated relative path as a [`Path`].
    #[must_use]
    pub fn as_path(&self) -> &Path {
        Path::new(&self.0)
    }

    /// Consumes this wrapper and returns the owned path string.
    #[must_use]
    pub fn into_string(self) -> String {
        self.0
    }
}

impl AsRef<str> for ArtifactPath {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl AsRef<Path> for ArtifactPath {
    fn as_ref(&self) -> &Path {
        self.as_path()
    }
}

impl Borrow<str> for ArtifactPath {
    fn borrow(&self) -> &str {
        self.as_str()
    }
}

impl fmt::Display for ArtifactPath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ArtifactPath {
    type Err = ArtifactPathError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

impl TryFrom<String> for ArtifactPath {
    type Error = ArtifactPathError;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        Self::parse(&value)
    }
}

impl From<ArtifactPath> for String {
    fn from(path: ArtifactPath) -> Self {
        path.0
    }
}

impl PartialEq<str> for ArtifactPath {
    fn eq(&self, other: &str) -> bool {
        self.0 == other
    }
}

impl PartialEq<&str> for ArtifactPath {
    fn eq(&self, other: &&str) -> bool {
        self.0 == *other
    }
}

impl PartialEq<String> for ArtifactPath {
    fn eq(&self, other: &String) -> bool {
        self.0 == *other
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArtifactManifest {
    pub schema: u32,
    pub object_format: u16,
    pub jir_schema: u16,
    pub semantic_policy: String,
    pub syntax_ceiling: String,
    pub entries: BTreeMap<String, Entry>,
    pub artifacts: BTreeMap<String, Artifact>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Entry {
    pub role: EntryRole,
    pub program: String,
    /// Exported root name to stable Rust item identity (or `export:<name>` for legacy objects).
    pub roots: BTreeMap<String, String>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ArtifactKind {
    Program,
    SourceMap,
    Declarations,
    Runtime,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Artifact {
    pub kind: ArtifactKind,
    pub bytes: u64,
    pub sha256: Sha256Hex,
    /// Compiler-generated imports. A local artifact path binds a cross-chunk edge; `None`
    /// declares an external module which the final packager must resolve and attest.
    pub imports: BTreeMap<String, Option<String>>,
    pub source_map: Option<String>,
    pub declarations: Option<String>,
    pub items: BTreeSet<String>,
    pub exports: BTreeSet<String>,
    pub runtime: Option<RuntimeRequirement>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RuntimeRequirement {
    /// `None` for script output, whose runtime is supplied in the same realm by its loader.
    pub module: Option<String>,
    /// The canonical runtime source used by the compiler's helper-closure analysis.
    /// This is not the hash of an application's external runtime provider module.
    pub source_sha256: String,
    pub direct: BTreeSet<String>,
    pub closure: BTreeSet<String>,
    /// Host members supplied by the application, outside the canonical runtime.
    pub external: BTreeSet<String>,
    /// Filled by packaging after binding canonical helpers to verified provider bytes.
    /// Script loaders still have to supply any `external` members.
    pub artifact: Option<String>,
}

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

impl Artifact {
    #[must_use]
    pub fn new(kind: ArtifactKind, bytes: &[u8]) -> Self {
        Self {
            kind,
            bytes: bytes.len() as u64,
            sha256: Sha256Hex::digest(bytes),
            imports: BTreeMap::new(),
            source_map: None,
            declarations: None,
            items: BTreeSet::new(),
            exports: BTreeSet::new(),
            runtime: None,
        }
    }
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

impl ArtifactManifest {
    pub fn read(path: &Path) -> io::Result<Self> {
        ValidatedManifest::read(path).map(ValidatedManifest::into_inner)
    }

    pub fn write(&self, path: &Path) -> io::Result<()> {
        validate_manifest_ref(self)?;
        write_validated_manifest(self, path)
    }

    /// Validates this manifest and wraps it in a proof-carrying [`ValidatedManifest`].
    ///
    /// # Errors
    ///
    /// Returns [`io::ErrorKind::InvalidData`] if validation fails.
    pub fn into_validated(self) -> io::Result<ValidatedManifest> {
        ValidatedManifest::validate(self)
    }

    /// Checks schema and graph structure without requiring external modules to be installed.
    pub fn validate(&self) -> io::Result<()> {
        validate_manifest_ref(self)
    }

    /// Revalidates compiler-owned bytes before packaging. This does not attest external
    /// imports, bundled output, or browser behavior; those remain packaging obligations.
    pub fn verify(&self, directory: &Path) -> io::Result<()> {
        validate_manifest_ref(self)?;
        verify_validated_manifest(self, directory).map(|_| ())
    }

    /// Unique compiler-owned resources reachable from an entry, including debug/declaration
    /// edges. A transfer policy may omit these metadata resources when they are not deployed.
    pub fn reachable(&self, entry: &str) -> io::Result<BTreeSet<String>> {
        validate_manifest_ref(self)?;
        Ok(reachable_validated_paths(self, entry)?
            .into_iter()
            .map(ArtifactPath::into_string)
            .collect())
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
    if manifest.object_format != rcgjs_object::object::FORMAT_VERSION
        || manifest.jir_schema != rcgjs_object::jir::JIR_SCHEMA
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
        if entry.role != EntryRole::Shared && entry.roots.is_empty() {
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

fn relative_artifact_path(name: &str) -> bool {
    !name.is_empty()
        && !name.contains('\\')
        && name.split('/').all(|part| !matches!(part, "" | "." | ".."))
        && Path::new(name)
            .components()
            .all(|part| matches!(part, Component::Normal(_)))
}

#[cfg(test)]
mod tests {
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
            object_format: rcgjs_object::object::FORMAT_VERSION,
            jir_schema: rcgjs_object::jir::JIR_SCHEMA,
            semantic_policy: "faithful".to_owned(),
            syntax_ceiling: "latest".to_owned(),
            entries: BTreeMap::from([(
                "app".to_owned(),
                Entry {
                    role: EntryRole::Main,
                    program: "app.mjs".to_owned(),
                    roots: BTreeMap::from([("main".to_owned(), "export:main".to_owned())]),
                },
            )]),
            artifacts: BTreeMap::from([("app.mjs".to_owned(), program)]),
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
        assert!(matches!(
            ArtifactPath::parse("../escape.mjs"),
            Err(ArtifactPathError::EscapesPackage(_))
        ));
        assert!(matches!(
            ArtifactPath::parse("/abs/app.mjs"),
            Err(ArtifactPathError::EscapesPackage(_))
        ));
        assert!(matches!(
            ArtifactPath::parse("a\\b.mjs"),
            Err(ArtifactPathError::EscapesPackage(_))
        ));
        assert!(matches!(
            ArtifactPath::parse("a//b.mjs"),
            Err(ArtifactPathError::EscapesPackage(_))
        ));
        assert!(matches!(
            ArtifactPath::parse("./app.mjs"),
            Err(ArtifactPathError::EscapesPackage(_))
        ));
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
}
