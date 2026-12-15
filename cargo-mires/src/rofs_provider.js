// Sandboxed, strictly read-only fixture filesystem provider for `cargo-mires test`.
// Embedded into `cargo-mires` via `include_str!("rofs_provider.js")` and tested directly
// by `scripts/runtime-rofs.test.mjs`.

const ROFS_ERR = Object.freeze({
  UNSUPPORTED: -1,
  NOT_FOUND: -2,
  PERMISSION_DENIED: -3,
  NOT_A_DIRECTORY: -4,
  IS_A_DIRECTORY: -5,
  INVALID_INPUT: -6,
  ALREADY_EXISTS: -7,
  READ_ONLY: -8,
});

function createRoFs(fsMod, pathMod, rawRoots, envObj) {
  if (!Array.isArray(rawRoots) || rawRoots.length === 0) {
    throw new Error("createRoFs requires a non-empty array of root directories");
  }
  const isWin = pathMod.sep === "\\";
  const normalizeCmp = (p) => (isWin ? p.toLowerCase() : p);
  const toVirtualPath = (p) => (isWin ? p.replace(/\\/g, "/") : p);

  const lexicalRoots = [];
  const realRoots = [];
  for (let i = 0; i < rawRoots.length; i++) {
    const resolved = pathMod.resolve(String(rawRoots[i]));
    const real = fsMod.realpathSync(resolved);
    if (!fsMod.statSync(real).isDirectory()) {
      throw new Error("fixture-fs root is not a directory: " + resolved);
    }
    if (!lexicalRoots.includes(resolved)) lexicalRoots.push(resolved);
    if (!realRoots.includes(real)) realRoots.push(real);
  }
  const primaryRoot = lexicalRoots[0];

  function isWithin(candidate, root) {
    const rel = pathMod.relative(normalizeCmp(root), normalizeCmp(candidate));
    return (
      rel === "" ||
      (rel !== ".." &&
        !rel.startsWith(".." + pathMod.sep) &&
        !pathMod.isAbsolute(rel))
    );
  }

  function isWithinAny(candidate, roots) {
    for (let i = 0; i < roots.length; i++) {
      if (isWithin(candidate, roots[i])) return true;
    }
    return false;
  }

  function mapErrno(err) {
    const code = err && typeof err === "object" ? err.code : "";
    if (code === "ENOENT") return ROFS_ERR.NOT_FOUND;
    if (code === "ENOTDIR") return ROFS_ERR.NOT_A_DIRECTORY;
    if (code === "EISDIR") return ROFS_ERR.IS_A_DIRECTORY;
    if (code === "EACCES" || code === "EPERM") return ROFS_ERR.PERMISSION_DENIED;
    if (code === "EINVAL" || code === "ENAMETOOLONG") return ROFS_ERR.INVALID_INPUT;
    if (code === "EEXIST") return ROFS_ERR.ALREADY_EXISTS;
    if (code === "EROFS") return ROFS_ERR.READ_ONLY;
    return ROFS_ERR.NOT_FOUND;
  }

  function checkLexical(reqPath) {
    if (typeof reqPath !== "string" || reqPath.length === 0 || reqPath.indexOf("\0") !== -1) {
      return { err: ROFS_ERR.INVALID_INPUT };
    }
    const isAbs = pathMod.isAbsolute(reqPath) || (isWin && /^[A-Za-z]:[\\/]/.test(reqPath));
    const candidate = isAbs ? pathMod.resolve(reqPath) : pathMod.resolve(primaryRoot, reqPath);
    if (!isWithinAny(candidate, lexicalRoots) && !isWithinAny(candidate, realRoots)) {
      return { err: ROFS_ERR.PERMISSION_DENIED };
    }
    return { candidate };
  }

  function checkExistingAncestorContainment(candidate) {
    let cur = candidate;
    for (;;) {
      let lst = null;
      try {
        lst = fsMod.lstatSync(cur);
      } catch (_) {
        const parent = pathMod.dirname(cur);
        if (parent === cur) return false;
        cur = parent;
        continue;
      }
      if (lst.isSymbolicLink()) {
        try {
          const targetReal = fsMod.realpathSync(cur);
          return isWithinAny(targetReal, realRoots);
        } catch (_) {
          try {
            const rawTarget = fsMod.readlinkSync(cur);
            const resolvedTarget = pathMod.resolve(pathMod.dirname(cur), rawTarget);
            return (
              isWithinAny(resolvedTarget, lexicalRoots) ||
              isWithinAny(resolvedTarget, realRoots)
            );
          } catch (_) {
            return false;
          }
        }
      }
      try {
        const ancReal = fsMod.realpathSync(cur);
        return isWithinAny(ancReal, realRoots);
      } catch (_) {
        return false;
      }
    }
  }

  function resolveContained(reqPath, followFinalSymlink) {
    const lex = checkLexical(reqPath);
    if (lex.err !== undefined) return lex;
    const candidate = lex.candidate;

    if (followFinalSymlink) {
      try {
        const real = fsMod.realpathSync(candidate);
        if (!isWithinAny(real, realRoots)) {
          return { err: ROFS_ERR.PERMISSION_DENIED };
        }
        return { candidate, real };
      } catch (err) {
        if (!checkExistingAncestorContainment(candidate)) {
          return { err: ROFS_ERR.PERMISSION_DENIED };
        }
        return { err: mapErrno(err) };
      }
    }

    // lstat mode: verify parent containment without following final symlink.
    const parent = pathMod.dirname(candidate);
    if (parent !== candidate) {
      try {
        const parentReal = fsMod.realpathSync(parent);
        if (!isWithinAny(parentReal, realRoots)) {
          return { err: ROFS_ERR.PERMISSION_DENIED };
        }
      } catch (err) {
        if (!checkExistingAncestorContainment(parent)) {
          return { err: ROFS_ERR.PERMISSION_DENIED };
        }
        return { err: mapErrno(err) };
      }
    }
    try {
      const lstat = fsMod.lstatSync(candidate);
      return { candidate, lstat };
    } catch (err) {
      return { err: mapErrno(err) };
    }
  }

  let frozenEnv = null;
  if (envObj !== null && typeof envObj === "object") {
    const copy = Object.create(null);
    const keys = Object.keys(envObj);
    for (let i = 0; i < keys.length; i++) {
      const k = keys[i];
      if (typeof envObj[k] === "string") copy[k] = envObj[k];
    }
    frozenEnv = Object.freeze(copy);
  }

  return Object.freeze({
    root: toVirtualPath(primaryRoot),
    roots: Object.freeze(lexicalRoots.map(toVirtualPath)),
    env: frozenEnv,
    readFile(reqPath) {
      const r = resolveContained(reqPath, true);
      if (r.err !== undefined) return r.err;
      try {
        const st = fsMod.statSync(r.real);
        if (st.isDirectory()) return ROFS_ERR.IS_A_DIRECTORY;
        if (!st.isFile()) return ROFS_ERR.UNSUPPORTED;
        const buf = fsMod.readFileSync(r.real);
        return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
      } catch (err) {
        return mapErrno(err);
      }
    },
    stat(reqPath) {
      const r = resolveContained(reqPath, true);
      if (r.err !== undefined) return r.err;
      try {
        const st = fsMod.statSync(r.real);
        return {
          isFile: st.isFile(),
          isDir: st.isDirectory(),
          isSymlink: false,
          len: st.size,
        };
      } catch (err) {
        return mapErrno(err);
      }
    },
    lstat(reqPath) {
      const r = resolveContained(reqPath, false);
      if (r.err !== undefined) return r.err;
      const st = r.lstat;
      return {
        isFile: st.isFile(),
        isDir: st.isDirectory(),
        isSymlink: st.isSymbolicLink(),
        len: st.size,
      };
    },
    readDir(reqPath) {
      const r = resolveContained(reqPath, true);
      if (r.err !== undefined) return r.err;
      try {
        const st = fsMod.statSync(r.real);
        if (!st.isDirectory()) return ROFS_ERR.NOT_A_DIRECTORY;
        const entries = fsMod.readdirSync(r.real, { withFileTypes: true });
        entries.sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));
        const out = new Array(entries.length);
        for (let i = 0; i < entries.length; i++) {
          const e = entries[i];
          out[i] = {
            name: e.name,
            isFile: e.isFile(),
            isDir: e.isDirectory(),
            isSymlink: e.isSymbolicLink(),
          };
        }
        return out;
      } catch (err) {
        return mapErrno(err);
      }
    },
    canonicalize(reqPath) {
      const r = resolveContained(reqPath, true);
      if (r.err !== undefined) return r.err;
      return toVirtualPath(r.real);
    },
    writeFile() {
      return ROFS_ERR.UNSUPPORTED;
    },
    mkdir() {
      return ROFS_ERR.UNSUPPORTED;
    },
    rm() {
      return ROFS_ERR.UNSUPPORTED;
    },
    rename() {
      return ROFS_ERR.UNSUPPORTED;
    },
    unlink() {
      return ROFS_ERR.UNSUPPORTED;
    },
  });
}
