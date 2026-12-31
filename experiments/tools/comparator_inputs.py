import hashlib
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]

def source_inventory(port, language, suite):
    """Hash authored inputs, excluding generated code and compiler caches."""
    excluded = {'node_modules','dist','_build','build','target','elm-stuff','kotlin-emit'}
    if language == 'rescript': excluded.add('lib')
    generated = {'compiled.js','elm.js','elm.raw.js','.static-agent-entry.mjs'}
    extensions = {'.res','.resi','.ml','.mli','.elm','.scala','.kt','.dart','.js','.mjs','.cjs','.json','.sbt','.kts','.toml','.yaml','.yml','.go','.properties'}
    files = {}
    for file in sorted(port.rglob('*')):
        if not file.is_file(): continue
        parts = file.relative_to(port).parts
        if any(x in excluded or x.startswith('.') for x in parts[:-1]): continue
        if file.name in generated or file.name.endswith('.res.mjs'): continue
        if language == 'rescript' and suite == 'pro' and parts == ('src','index.js'): continue
        if file.suffix not in extensions and file.name not in {'dune','dune-project','pubspec.lock','go.mod','go.sum','gradle.properties'}: continue
        files[str(file.relative_to(ROOT))] = hashlib.sha256(file.read_bytes()).hexdigest()
    extra_shared = [
        'package.json',
        'package-lock.json',
        'experiments-pro/shared/package-port.mjs' if suite == 'pro' else 'experiments/tools/package-fingerprint.mjs',
        'experiments/tools/kotlin',
        'experiments/tools/gradle.mjs',
        'experiments/library-matrix/languages/kotlin/gradle-template/gradle.properties',
    ]
    for name in extra_shared:
        file=ROOT/name
        if file.is_file():files[name]=hashlib.sha256(file.read_bytes()).hexdigest()
    return files
