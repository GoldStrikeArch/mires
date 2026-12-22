//! Canonical pure-serde deployment manifest and React optimization report wire schemas.
//!
//! Shared across `mires-jsast` (validation, verification, and disk I/O), `mires-link`
//! (emission and React island reporting), `cargo-mires` (publishing and npm packaging), and
//! `mires-build` (host build-script IPC decoding) so consumers deserialize one schema instead
//! of maintaining shadow structs or ad-hoc JSON traversal.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::{self, Write as _};

use serde::{Deserialize, Serialize};

use crate::{EntryKind, Sha256Hex};

/// Increment when the deployment manifest contract changes incompatibly.
pub const ARTIFACT_SCHEMA: u32 = 3;

/// Increment when the embedded React optimization report schema changes incompatibly.
pub const REACT_REPORT_SCHEMA: u32 = 1;

/// Linker-emitted `.artifacts.json` deployment manifest.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArtifactManifest {
    pub schema: u32,
    pub object_format: u16,
    pub jir_schema: u16,
    pub semantic_policy: String,
    pub syntax_ceiling: String,
    pub entries: BTreeMap<String, Entry>,
    pub artifacts: BTreeMap<String, Artifact>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub react: Option<ReactArtifactReport>,
}

/// Optional Direct-DOM runtime plugins that can be sliced per linked program.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ReactPlugin {
    Ctx,
    Portal,
    ExtraHooks,
    Child,
    Svg,
    Style,
    BoolAttr,
    Templates,
}

impl ReactPlugin {
    /// Every optional Direct-DOM runtime plugin in canonical wire/display order.
    pub const ALL: &'static [Self] = &[
        Self::Ctx,
        Self::Portal,
        Self::ExtraHooks,
        Self::Child,
        Self::Svg,
        Self::Style,
        Self::BoolAttr,
        Self::Templates,
    ];

    /// Canonical kebab-case display/CLI name of this plugin.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ctx => "ctx",
            Self::Portal => "portal",
            Self::ExtraHooks => "extra-hooks",
            Self::Child => "child",
            Self::Svg => "svg",
            Self::Style => "style",
            Self::BoolAttr => "bool-attr",
            Self::Templates => "templates",
        }
    }
}

impl fmt::Display for ReactPlugin {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// React optimization report embedded in `.artifacts.json` and printed by `--react-report`.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReactArtifactReport {
    pub schema: u32,
    pub browser_dom_only: bool,
    pub templates_synthesized: u32,
    pub custom_hooks_memoized: u32,
    pub callbacks_stabilized: u32,
    pub zero_copy_slots: u32,
    pub scalar_states_unboxed: u32,
    pub plugins: ReactPluginUsage,
    pub components: Vec<ReactComponentReport>,
}

/// Wire-JSON-compatible bitset of active optional Direct-DOM runtime plugins.
#[expect(
    clippy::struct_excessive_bools,
    reason = "wire JSON schema with one boolean field per optional React runtime plugin"
)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReactPluginUsage {
    pub ctx: bool,
    pub portal: bool,
    pub extra_hooks: bool,
    pub child: bool,
    pub svg: bool,
    pub style: bool,
    pub bool_attr: bool,
    pub templates: bool,
}

impl ReactPluginUsage {
    /// Returns a plugin usage set with every plugin enabled.
    #[must_use]
    pub const fn all() -> Self {
        Self {
            ctx: true,
            portal: true,
            extra_hooks: true,
            child: true,
            svg: true,
            style: true,
            bool_attr: true,
            templates: true,
        }
    }

    /// Marks `plugin` as required.
    pub const fn set(&mut self, plugin: ReactPlugin) {
        match plugin {
            ReactPlugin::Ctx => self.ctx = true,
            ReactPlugin::Portal => self.portal = true,
            ReactPlugin::ExtraHooks => self.extra_hooks = true,
            ReactPlugin::Child => self.child = true,
            ReactPlugin::Svg => self.svg = true,
            ReactPlugin::Style => self.style = true,
            ReactPlugin::BoolAttr => self.bool_attr = true,
            ReactPlugin::Templates => self.templates = true,
        }
    }

    /// Clears `plugin`.
    pub const fn clear(&mut self, plugin: ReactPlugin) {
        match plugin {
            ReactPlugin::Ctx => self.ctx = false,
            ReactPlugin::Portal => self.portal = false,
            ReactPlugin::ExtraHooks => self.extra_hooks = false,
            ReactPlugin::Child => self.child = false,
            ReactPlugin::Svg => self.svg = false,
            ReactPlugin::Style => self.style = false,
            ReactPlugin::BoolAttr => self.bool_attr = false,
            ReactPlugin::Templates => self.templates = false,
        }
    }

    /// Returns a copy of `self` with `plugin` enabled.
    #[must_use]
    pub const fn with(mut self, plugin: ReactPlugin) -> Self {
        self.set(plugin);
        self
    }

    /// Returns a copy of `self` with `plugin` disabled.
    #[must_use]
    pub const fn without(mut self, plugin: ReactPlugin) -> Self {
        self.clear(plugin);
        self
    }

    /// Returns `true` if `plugin` is enabled.
    #[must_use]
    pub const fn has(&self, plugin: ReactPlugin) -> bool {
        match plugin {
            ReactPlugin::Ctx => self.ctx,
            ReactPlugin::Portal => self.portal,
            ReactPlugin::ExtraHooks => self.extra_hooks,
            ReactPlugin::Child => self.child,
            ReactPlugin::Svg => self.svg,
            ReactPlugin::Style => self.style,
            ReactPlugin::BoolAttr => self.bool_attr,
            ReactPlugin::Templates => self.templates,
        }
    }

    /// Returns the union of `self` and `other`.
    #[must_use]
    pub const fn merge(&self, other: &Self) -> Self {
        Self {
            ctx: self.ctx || other.ctx,
            portal: self.portal || other.portal,
            extra_hooks: self.extra_hooks || other.extra_hooks,
            child: self.child || other.child,
            svg: self.svg || other.svg,
            style: self.style || other.style,
            bool_attr: self.bool_attr || other.bool_attr,
            templates: self.templates || other.templates,
        }
    }

    /// Unions `other` into `self` in place.
    pub const fn merge_from(&mut self, other: Self) {
        self.ctx |= other.ctx;
        self.portal |= other.portal;
        self.extra_hooks |= other.extra_hooks;
        self.child |= other.child;
        self.svg |= other.svg;
        self.style |= other.style;
        self.bool_attr |= other.bool_attr;
        self.templates |= other.templates;
    }

    /// Returns `true` when no optional runtime plugin is enabled.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        !(self.ctx
            || self.portal
            || self.extra_hooks
            || self.child
            || self.svg
            || self.style
            || self.bool_attr
            || self.templates)
    }

    /// Iterates over enabled plugins in canonical [`ReactPlugin::ALL`] order.
    pub fn iter(&self) -> impl Iterator<Item = ReactPlugin> + '_ {
        ReactPlugin::ALL
            .iter()
            .copied()
            .filter(|&plugin| self.has(plugin))
    }
}

/// Role of a discovered React component in the linked program.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ReactComponentRole {
    ExportedRoot,
    InternalChild,
}

/// Rendering backend selected for a React component.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ReactRenderer {
    DirectDom,
    HybridDom,
    ReactVdom,
}

/// Diagnostic reason explaining why a component fell back from pure Direct-DOM rendering.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ReactRendererReason {
    ForcedReactAttr,
    UnsupportedHook,
    ErrorOrSuspense,
    UnsafeForeignComponent,
    ReturnsForeignComponent,
    WritesForeignToProps,
    UnprovidedContext,
    NoHostElements,
    SmallForeignIsland,
    ContainsForeignComponent,
    NotReachedByDomIsland,
    HookRewriteRolledBack,
    MissingAnalysisFacts,
}

/// Per-component entry in [`ReactArtifactReport::components`].
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReactComponentReport {
    pub name: String,
    pub role: ReactComponentRole,
    pub renderer: ReactRenderer,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<ReactRendererReason>,
    pub memo_scopes: u32,
    pub keyed_lists: u32,
    pub templates: u32,
    pub callbacks_stabilized: u32,
    pub direct_hooks: bool,
}

impl ReactComponentRole {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ExportedRoot => "exported-root",
            Self::InternalChild => "internal-child",
        }
    }
}

impl fmt::Display for ReactComponentRole {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl ReactRenderer {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DirectDom => "direct-dom",
            Self::HybridDom => "hybrid-dom",
            Self::ReactVdom => "react-vdom",
        }
    }
}

impl fmt::Display for ReactRenderer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl ReactRendererReason {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ForcedReactAttr => "forced-react-attr",
            Self::UnsupportedHook => "unsupported-hook",
            Self::ErrorOrSuspense => "error-or-suspense",
            Self::UnsafeForeignComponent => "unsafe-foreign-component",
            Self::ReturnsForeignComponent => "returns-foreign-component",
            Self::WritesForeignToProps => "writes-foreign-to-props",
            Self::UnprovidedContext => "unprovided-context",
            Self::NoHostElements => "no-host-elements",
            Self::SmallForeignIsland => "small-foreign-island",
            Self::ContainsForeignComponent => "contains-foreign-component",
            Self::NotReachedByDomIsland => "not-reached-by-dom-island",
            Self::HookRewriteRolledBack => "hook-rewrite-rolled-back",
            Self::MissingAnalysisFacts => "missing-analysis-facts",
        }
    }
}

impl fmt::Display for ReactRendererReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl ReactArtifactReport {
    /// Renders this report as compact JSON without requiring `serde_json`.
    #[must_use]
    pub fn to_json_string(&self) -> Option<String> {
        let mut out = String::new();
        write_react_report_json(&mut out, self, false);
        Some(out)
    }

    /// Renders this report as 2-space-indented pretty JSON without requiring `serde_json`.
    #[must_use]
    pub fn to_json_pretty(&self) -> Option<String> {
        let mut out = String::new();
        write_react_report_json(&mut out, self, true);
        Some(out)
    }

    /// Formats a deterministic human-readable summary table for `--react-report` /
    /// `MIRES_REACT_REPORT=table`.
    #[must_use]
    pub fn format_table(&self) -> String {
        let mut out = String::new();
        let active_plugins: Vec<&'static str> =
            self.plugins.iter().map(ReactPlugin::as_str).collect();
        let plugins_str = if active_plugins.is_empty() {
            "none".to_owned()
        } else {
            active_plugins.join(", ")
        };
        let _ = writeln!(
            out,
            "React optimization report (browser_dom_only={}, templates={}, custom_hooks={}, callbacks={}, zero_copy={}, scalar_unboxed={}, plugins=[{}]):",
            self.browser_dom_only,
            self.templates_synthesized,
            self.custom_hooks_memoized,
            self.callbacks_stabilized,
            self.zero_copy_slots,
            self.scalar_states_unboxed,
            plugins_str,
        );
        if self.components.is_empty() {
            out.push_str("  (no React components discovered)\n");
            return out;
        }
        let name_width = self
            .components
            .iter()
            .map(|c| c.name.len())
            .max()
            .unwrap_or(9)
            .max(9);
        let _ = writeln!(
            out,
            "  {:<name_width$}  {:<14}  {:<10}  {:>6}  {:>5}  {:>4}  {:>4}  {:>6}  reason",
            "component", "role", "renderer", "scopes", "keyed", "tpls", "cbs", "direct"
        );
        for c in &self.components {
            let reason = c.reason.map_or("-", ReactRendererReason::as_str);
            let direct = if c.direct_hooks { "yes" } else { "no" };
            let _ = writeln!(
                out,
                "  {:<name_width$}  {:<14}  {:<10}  {:>6}  {:>5}  {:>4}  {:>4}  {:>6}  {reason}",
                c.name,
                c.role.as_str(),
                c.renderer.as_str(),
                c.memo_scopes,
                c.keyed_lists,
                c.templates,
                c.callbacks_stabilized,
                direct,
            );
        }
        out
    }
}

/// Entry descriptor inside [`ArtifactManifest::entries`].
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Entry {
    pub kind: EntryKind,
    pub program: String,
    /// Exported root name to stable Rust item identity (or `export:<name>` for legacy objects).
    pub roots: BTreeMap<String, String>,
}

/// Classification of one emitted file in [`ArtifactManifest::artifacts`].
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ArtifactKind {
    Program,
    SourceMap,
    Declarations,
    Runtime,
}

/// File metadata and dependency edges inside [`ArtifactManifest::artifacts`].
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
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

#[cfg(feature = "sha2")]
impl Artifact {
    /// Creates an [`Artifact`] with computed byte length and SHA-256 digest and empty edge sets.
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

/// External runtime helper requirement attested for an [`Artifact`].
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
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

fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn write_react_report_json(out: &mut String, report: &ReactArtifactReport, pretty: bool) {
    let sep = if pretty { ",\n" } else { "," };
    let kv = if pretty { ": " } else { ":" };
    let i1 = if pretty { "  " } else { "" };
    let i2 = if pretty { "    " } else { "" };
    let i3 = if pretty { "      " } else { "" };
    let nl = if pretty { "\n" } else { "" };

    let _ = write!(
        out,
        "{{{nl}{i1}\"schema\"{kv}{}{sep}{i1}\"browser_dom_only\"{kv}{}{sep}{i1}\"templates_synthesized\"{kv}{}{sep}{i1}\"custom_hooks_memoized\"{kv}{}{sep}{i1}\"callbacks_stabilized\"{kv}{}{sep}{i1}\"zero_copy_slots\"{kv}{}{sep}{i1}\"scalar_states_unboxed\"{kv}{}{sep}{i1}\"plugins\"{kv}{{{nl}",
        report.schema,
        report.browser_dom_only,
        report.templates_synthesized,
        report.custom_hooks_memoized,
        report.callbacks_stabilized,
        report.zero_copy_slots,
        report.scalar_states_unboxed,
    );
    let _ = write!(
        out,
        "{i2}\"ctx\"{kv}{}{sep}{i2}\"portal\"{kv}{}{sep}{i2}\"extra_hooks\"{kv}{}{sep}{i2}\"child\"{kv}{}{sep}{i2}\"svg\"{kv}{}{sep}{i2}\"style\"{kv}{}{sep}{i2}\"bool_attr\"{kv}{}{sep}{i2}\"templates\"{kv}{}{nl}{i1}}}{sep}{i1}\"components\"{kv}[",
        report.plugins.ctx,
        report.plugins.portal,
        report.plugins.extra_hooks,
        report.plugins.child,
        report.plugins.svg,
        report.plugins.style,
        report.plugins.bool_attr,
        report.plugins.templates,
    );
    if !report.components.is_empty() {
        out.push_str(nl);
        for (idx, c) in report.components.iter().enumerate() {
            if idx > 0 {
                out.push_str(sep);
            }
            let _ = write!(out, "{i2}{{{nl}{i3}\"name\"{kv}");
            push_json_str(out, &c.name);
            let _ = write!(
                out,
                "{sep}{i3}\"role\"{kv}\"{}\"{sep}{i3}\"renderer\"{kv}\"{}\"",
                c.role.as_str(),
                c.renderer.as_str(),
            );
            if let Some(reason) = c.reason {
                let _ = write!(out, "{sep}{i3}\"reason\"{kv}\"{}\"", reason.as_str());
            }
            let _ = write!(
                out,
                "{sep}{i3}\"memo_scopes\"{kv}{}{sep}{i3}\"keyed_lists\"{kv}{}{sep}{i3}\"templates\"{kv}{}{sep}{i3}\"callbacks_stabilized\"{kv}{}{sep}{i3}\"direct_hooks\"{kv}{}{nl}{i2}}}",
                c.memo_scopes,
                c.keyed_lists,
                c.templates,
                c.callbacks_stabilized,
                c.direct_hooks,
            );
        }
        let _ = write!(out, "{nl}{i1}");
    }
    let _ = write!(out, "]{nl}}}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn react_plugin_usage_methods_and_canonical_order() {
        let mut usage = ReactPluginUsage::default();
        assert!(usage.is_empty());
        assert_eq!(usage.iter().count(), 0);

        usage.set(ReactPlugin::Style);
        usage.set(ReactPlugin::Ctx);
        usage.set(ReactPlugin::Templates);
        assert!(!usage.is_empty());
        assert!(usage.has(ReactPlugin::Ctx));
        assert!(usage.has(ReactPlugin::Style));
        assert!(usage.has(ReactPlugin::Templates));
        assert!(!usage.has(ReactPlugin::Svg));
        assert_eq!(
            usage.iter().collect::<Vec<_>>(),
            vec![ReactPlugin::Ctx, ReactPlugin::Style, ReactPlugin::Templates,]
        );

        let other = ReactPluginUsage::default()
            .with(ReactPlugin::Child)
            .with(ReactPlugin::BoolAttr);
        let merged = usage.merge(&other);
        assert_eq!(
            merged.iter().map(ReactPlugin::as_str).collect::<Vec<_>>(),
            vec!["ctx", "child", "style", "bool-attr", "templates"]
        );

        let all_no_tpl = ReactPluginUsage::all().without(ReactPlugin::Templates);
        assert!(!all_no_tpl.templates);
        assert!(all_no_tpl.ctx && all_no_tpl.portal && all_no_tpl.extra_hooks);
        assert_eq!(all_no_tpl.iter().count(), ReactPlugin::ALL.len() - 1);
    }

    #[test]
    fn react_report_json_and_table_rendering() {
        let report = ReactArtifactReport {
            schema: REACT_REPORT_SCHEMA,
            browser_dom_only: true,
            templates_synthesized: 2,
            custom_hooks_memoized: 1,
            callbacks_stabilized: 3,
            zero_copy_slots: 4,
            scalar_states_unboxed: 2,
            plugins: ReactPluginUsage::default()
                .with(ReactPlugin::Style)
                .with(ReactPlugin::Templates),
            components: vec![
                ReactComponentReport {
                    name: "App\"1".to_owned(),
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
                    name: "Panel".to_owned(),
                    role: ReactComponentRole::InternalChild,
                    renderer: ReactRenderer::ReactVdom,
                    reason: Some(ReactRendererReason::ForcedReactAttr),
                    memo_scopes: 1,
                    keyed_lists: 0,
                    templates: 0,
                    callbacks_stabilized: 0,
                    direct_hooks: false,
                },
            ],
        };

        let compact = report.to_json_string().unwrap();
        assert!(compact.contains("\"name\":\"App\\\"1\""));
        assert!(!compact.contains("\"reason\":null"));
        assert!(compact.contains("\"reason\":\"forced-react-attr\""));

        let pretty = report.to_json_pretty().unwrap();
        assert!(pretty.contains("  \"plugins\": {\n"));
        assert!(pretty.contains("      \"name\": \"App\\\"1\",\n"));

        let table = report.format_table();
        assert!(table.contains("plugins=[style, templates]"), "{table}");
        assert!(table.contains("direct-dom"), "{table}");
        assert!(table.contains("forced-react-attr"), "{table}");
    }
}
