# Multi-crate application tests

Run the [end-to-end checks](../../scripts/apps-e2e.sh) from the repository root.
The runner compares native Rust test output with compiled JavaScript, then checks
each app's digest in Node.js and, when installed, Bun.

```bash
unset CARGO_INCREMENTAL
bash scripts/build.sh --locked
bash scripts/apps-e2e.sh
```

To narrow the run and save results, including bundle sizes, use app directory
names and a space-separated list of profiles.

```bash
APPS_E2E_PROFILES='dev release-size' APPS_E2E_REPORT_JSON=/tmp/apps.json \
  bash scripts/apps-e2e.sh vector-workbench
```

The default run checks every selected profile. `--skip-known-bugs` skips a
build only when an unresolved [bug](discovered-bugs.json) lists that exact app
and profile. Native and differential tests still run.

## Sources and JavaScript checks

- [SQL notebook](sql-notebook/src/lib.rs) and [query checks](sql-notebook/harness.mjs)
- [Collaborative Markdown](collab-markdown/src/lib.rs) and [editor checks](collab-markdown/harness.mjs)
- [Vector workbench](vector-workbench/src/lib.rs) and [geometry checks](vector-workbench/harness.mjs)
- [Crypto vault](crypto-vault/src/lib.rs) and [vault checks](crypto-vault/harness.mjs)
