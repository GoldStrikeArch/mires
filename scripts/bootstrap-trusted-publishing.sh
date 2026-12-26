#!/usr/bin/env bash
# One-time bootstrap helper for crates.io and npmjs.org Trusted Publishing (OIDC).
#
# Both crates.io and npmjs.org require a crate/package to already exist before
# you can attach a GitHub Actions Trusted Publisher in its Settings page.
#
# This script claims any unclaimed Mires crate/npm package names by publishing a
# bootstrap prerelease (default: `0.1.0-alpha.0`) from an isolated temp copy of
# HEAD (never modifying your working tree), then prints the exact Trusted
# Publishing settings URLs and fields to configure on crates.io and npmjs.com.
#
# Usage:
#   bash scripts/bootstrap-trusted-publishing.sh               # dry-run (default)
#   bash scripts/bootstrap-trusted-publishing.sh --apply       # publish both crates.io + npm
#   bash scripts/bootstrap-trusted-publishing.sh --apply --crates-only
#   bash scripts/bootstrap-trusted-publishing.sh --apply --npm-only
#   bash scripts/bootstrap-trusted-publishing.sh --apply --version 0.1.0-alpha.0

set -euo pipefail

APPLY=0
DO_CRATES=1
DO_NPM=1
BOOTSTRAP_VERSION="0.1.0-alpha.0"
GITHUB_OWNER="GoldStrikeArch"
GITHUB_REPO="mires"
WORKFLOW_FILE="release.yml"
GITHUB_ENV="release"

while [ $# -gt 0 ]; do
	case "$1" in
		--apply)
			APPLY=1
			shift
			;;
		--dry-run)
			APPLY=0
			shift
			;;
		--crates-only)
			DO_CRATES=1
			DO_NPM=0
			shift
			;;
		--npm-only)
			DO_CRATES=0
			DO_NPM=1
			shift
			;;
		--version)
			shift
			BOOTSTRAP_VERSION="${1:?missing version after --version}"
			shift
			;;
		-h|--help)
			sed -n '2,18p' "$0" | sed 's/^# \{0,1\}//'
			exit 0
			;;
		*)
			echo "Unknown option: $1" >&2
			exit 2
			;;
	esac
done

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$script_dir/.." && pwd)

CRATE_SPECS=(
	"Cargo.toml:mires-marker-abi"
	"Cargo.toml:mires-config"
	"ecosystem/Cargo.toml:mires-bindgen"
	"ecosystem/Cargo.toml:mires-react-macro"
	"Cargo.toml:mires-macro"
	"Cargo.toml:mires-build"
	"Cargo.toml:cargo-mires"
	"Cargo.toml:mires"
	"ecosystem/Cargo.toml:mires-web"
	"ecosystem/Cargo.toml:mires-react"
)

NPM_SPECS=(
	"packages/unplugin-mires:unplugin-mires"
	"packages/vite-plugin-mires:vite-plugin-mires"
	"packages/mires-cli:@mires/cli"
)

crate_exists() {
	local name="$1"
	local code
	code=$(curl -sS -o /dev/null -w '%{http_code}' \
		-H "User-Agent: mires-bootstrap/${BOOTSTRAP_VERSION}" \
		"https://crates.io/api/v1/crates/${name}")
	[ "${code}" = "200" ]
}

crate_version_exists() {
	local name="$1"
	local ver="$2"
	local code
	code=$(curl -sS -o /dev/null -w '%{http_code}' \
		-H "User-Agent: mires-bootstrap/${BOOTSTRAP_VERSION}" \
		"https://crates.io/api/v1/crates/${name}/${ver}")
	[ "${code}" = "200" ]
}

npm_exists() {
	local name="$1"
	local code
	code=$(curl -sS -o /dev/null -w '%{http_code}' \
		"https://registry.npmjs.org/${name}")
	[ "${code}" = "200" ]
}

print_trusted_publishing_instructions() {
	cat <<EOF

========================================================================
Next step: configure Trusted Publishing (OIDC) on crates.io and npmjs.com
========================================================================

Use these exact (case-sensitive) values on every package below:
  Repository owner: ${GITHUB_OWNER}
  Repository name:  ${GITHUB_REPO}
  Workflow file:    ${WORKFLOW_FILE}
  Environment:      ${GITHUB_ENV}

Crates.io (Settings -> Trusted Publishing -> Add -> GitHub):
EOF
	for spec in "${CRATE_SPECS[@]}"; do
		local name="${spec#*:}"
		echo "  - https://crates.io/crates/${name}/settings"
	done

	cat <<EOF

npmjs.com (Package Settings -> Trusted Publisher -> GitHub Actions):
EOF
	for spec in "${NPM_SPECS[@]}"; do
		local name="${spec#*:}"
		echo "  - https://www.npmjs.com/package/${name}/access"
	done

	cat <<EOF

Security cleanup:
  1. Revoke your temporary crates.io API token at https://crates.io/settings/tokens
  2. Create GitHub Environment '${GITHUB_ENV}' (optional protection rules) at:
     https://github.com/${GITHUB_OWNER}/${GITHUB_REPO}/settings/environments
  3. Tag and push v0.1.0 to let CI publish the real release via OIDC:
     git tag -a v0.1.0 -m "v0.1.0" && git push origin v0.1.0
EOF
}

echo "Checking current registry status (bootstrap version: ${BOOTSTRAP_VERSION})..."
unclaimed_crates=()
if [ "${DO_CRATES}" -eq 1 ]; then
	for spec in "${CRATE_SPECS[@]}"; do
		name="${spec#*:}"
		if crate_exists "${name}"; then
			echo "  [exists]    crates.io: ${name}"
		else
			echo "  [unclaimed] crates.io: ${name}"
			unclaimed_crates+=("${spec}")
		fi
	done
fi

unclaimed_npm=()
if [ "${DO_NPM}" -eq 1 ]; then
	for spec in "${NPM_SPECS[@]}"; do
		name="${spec#*:}"
		if npm_exists "${name}"; then
			echo "  [exists]    npmjs.org: ${name}"
		else
			echo "  [unclaimed] npmjs.org: ${name}"
			unclaimed_npm+=("${spec}")
		fi
	done
fi

if [ "${APPLY}" -eq 0 ]; then
	echo ""
	echo "Dry-run only. Re-run with --apply to publish ${BOOTSTRAP_VERSION} for unclaimed packages."
	print_trusted_publishing_instructions
	exit 0
fi

if [ "${#unclaimed_crates[@]}" -eq 0 ] && [ "${#unclaimed_npm[@]}" -eq 0 ]; then
	echo ""
	echo "All targeted crates and npm packages already exist on their registries!"
	print_trusted_publishing_instructions
	exit 0
fi

tmp=$(mktemp -d)
cleanup() {
	rm -rf "$tmp"
}
trap cleanup EXIT

echo ""
echo "Exporting clean HEAD snapshot to ${tmp}/repo..."
mkdir -p "${tmp}/repo"
git -C "${root}" archive HEAD | tar -x -C "${tmp}/repo"

python3 - "${tmp}/repo" "${BOOTSTRAP_VERSION}" <<'PY'
import json
import pathlib
import re
import sys

repo = pathlib.Path(sys.argv[1])
ver = sys.argv[2]

crate_manifests = [
    "mires-marker-abi/Cargo.toml",
    "mires-config/Cargo.toml",
    "ecosystem/mires-bindgen/Cargo.toml",
    "ecosystem/mires-react-macro/Cargo.toml",
    "mires-macro/Cargo.toml",
    "mires-build/Cargo.toml",
    "cargo-mires/Cargo.toml",
    "mires/Cargo.toml",
    "ecosystem/mires-web/Cargo.toml",
    "ecosystem/mires-react/Cargo.toml",
]
internal_names = {
    "mires-marker-abi",
    "mires-config",
    "mires-bindgen",
    "mires-react-macro",
    "mires-macro",
    "mires-build",
    "cargo-mires",
    "mires",
    "mires-web",
    "mires-react",
}

for rel in crate_manifests:
    p = repo / rel
    text = p.read_text(encoding="utf-8")
    text = re.sub(
        r'(?m)^version\s*=\s*"[^"]+"',
        f'version = "{ver}"',
        text,
        count=1,
    )
    for dep in internal_names:
        text = re.sub(
            rf'(?m)^({re.escape(dep)}\s*=\s*\{{[^}}]*?\bversion\s*=\s*")[^"]+(")',
            rf'\g<1>{ver}\g<2>',
            text,
        )
    p.write_text(text, encoding="utf-8")

for rel in [
    "packages/unplugin-mires/package.json",
    "packages/vite-plugin-mires/package.json",
    "packages/mires-cli/package.json",
]:
    p = repo / rel
    if not p.is_file():
        continue
    data = json.loads(p.read_text(encoding="utf-8"))
    data["version"] = ver
    if "dependencies" in data and "unplugin-mires" in data["dependencies"]:
        data["dependencies"]["unplugin-mires"] = ver
    if "optionalDependencies" in data:
        for opt_name in list(data["optionalDependencies"].keys()):
            if opt_name.startswith("@mires/cli-"):
                data["optionalDependencies"][opt_name] = ver
    p.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
PY

if [ "${#unclaimed_crates[@]}" -gt 0 ]; then
	echo ""
	echo "Publishing ${#unclaimed_crates[@]} unclaimed crate(s) at ${BOOTSTRAP_VERSION}..."
	echo "(Note: crates.io rate-limits brand-new crates after the first 5 to 1 every 10 minutes;"
	echo " this script automatically waits and retries if HTTP 429 is returned.)"

	for spec in "${CRATE_SPECS[@]}"; do
		manifest="${spec%%:*}"
		name="${spec#*:}"
		if crate_exists "${name}"; then
			echo "Skipping ${name} (already registered on crates.io)"
			continue
		fi

		args=(-p "${name}" --allow-dirty)
		if [ "${manifest}" != "Cargo.toml" ]; then
			args=(--manifest-path "${manifest}" -p "${name}" --allow-dirty)
		fi

		while true; do
			echo "Publishing ${name}@${BOOTSTRAP_VERSION}..."
			log="${tmp}/publish-${name}.log"
			if (cd "${tmp}/repo" && RUSTUP_TOOLCHAIN=stable cargo publish "${args[@]}") 2>&1 | tee "${log}"; then
				for _ in $(seq 1 24); do
					if crate_version_exists "${name}" "${BOOTSTRAP_VERSION}"; then
						break
					fi
					sleep 5
				done
				break
			fi

			if crate_exists "${name}"; then
				echo "${name} is now registered on crates.io."
				break
			fi

			if grep -qiE "Too Many Requests|rate limit|429|Try again after" "${log}"; then
				echo "crates.io new-crate rate limit hit for ${name}; waiting 65s before retrying (safe to Ctrl-C and re-run later)..."
				sleep 65
			elif grep -qiE "no matching package named|failed to select a version" "${log}"; then
				echo "Waiting 15s for crates.io sparse index to propagate previous layer..."
				sleep 15
			else
				echo "Publish failed for ${name}; see output above." >&2
				exit 1
			fi
		done
	done
fi

if [ "${#unclaimed_npm[@]}" -gt 0 ]; then
	echo ""
	echo "Publishing ${#unclaimed_npm[@]} unclaimed npm package(s) at ${BOOTSTRAP_VERSION}..."
	for spec in "${NPM_SPECS[@]}"; do
		dir="${spec%%:*}"
		name="${spec#*:}"
		if npm_exists "${name}"; then
			echo "Skipping ${name} (already registered on npmjs.org)"
			continue
		fi
		echo "Publishing ${name}@${BOOTSTRAP_VERSION}..."
		(cd "${tmp}/repo/${dir}" && npm publish --access public --tag bootstrap)
		if [ "${name}" = "unplugin-mires" ]; then
			for _ in $(seq 1 12); do
				if npm_exists "${name}"; then
					break
				fi
				sleep 5
			done
		fi
	done
fi

print_trusted_publishing_instructions
