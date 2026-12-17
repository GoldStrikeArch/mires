import { execFileSync } from "node:child_process";
import { resolve } from "node:path";

const root = resolve(import.meta.dirname, "../..");
const env = { ...process.env };
delete env.CARGO_INCREMENTAL;
for (const variant of ["speed", "size", "memo"]) {
  execFileSync(resolve(root, "target/release/cargo-mires"), [
    "build",
    "--mires-root", root,
    "--manifest-path", resolve(import.meta.dirname, "rust-app/Cargo.toml"),
    "--out-dir", resolve(import.meta.dirname, "dist", "mires-" + variant),
    "--profile", variant === "size" ? "release-size" : "release-speed",
    "--no-source-map", "--no-dts",
    ...(variant === "memo" ? ["--features", "memo"] : []),
  ], { cwd: root, env, stdio: "inherit" });
}
