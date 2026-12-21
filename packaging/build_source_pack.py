"""Assemble a release's source pack and notice pack, and check both against the published archives.

Every component named in the release archives' own inventories must have a source archive here, or the run
fails. Archives already verified for the previous release are reused by exact version; new ones are downloaded
and checked against PyPI, Cargo.lock, Ubuntu's signed source index or python.org. Upstream archives are never
executed, and are read only to copy license files. This collects evidence; it does not certify compliance.

Inputs:
  --release DIR        the published archives and their SHA256SUMS
  --previous DIR       the previous source pack, unpacked; --previous-notices DIR likewise
  --previous-release DIR  the previous archives: carried-over upstream sources are accepted only when the NumPy,
                       Numba and llvmlite binaries are byte-identical to the ones those sources were matched to
  --repo DIR --tag TAG the public repository and the release tag
  --rust VERSION COMMIT   the compiler recorded inside the IAX extension
  --apt-uris FILE      `apt-get --print-uris source --download-only PKG=VERSION` output from a matching Ubuntu
"""
import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import tarfile
import tomllib
from urllib.parse import quote
from urllib.request import Request, urlopen
import zipfile

ALL = ('linux-x86_64', 'macos-arm64', 'macos-x86_64', 'windows-x86_64')
BUILD_TOOLS = ('pyinstaller', 'pyinstaller-hooks-contrib', 'maturin')    # bundled bootloader/hooks, extension builder
NUMERIC = ('numpy', 'numba', 'llvmlite')
NOTICE = re.compile(r'(licen[cs]es?|copying|copyrights?|notices?|unlicense|authors)([.\-_].*)?$', re.I)
TEXT = ('.txt', '.md', '.rst', '.rtf', '')


def canon(name):
    return re.sub(r'[-_.]+', '-', name).lower()


def digest(data, kind='sha256'):
    return hashlib.new(kind, data).hexdigest()


def file_digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def fetch(url):
    with urlopen(Request(url, headers={'User-Agent': 'source-pack-builder'}), timeout=120) as response:
        return response.read()


def read_release(directory):
    """{target: (inventory, rust inventory, build requirements, manifest)} from archives that match SHA256SUMS."""
    sums = dict(reversed(line.split()) for line in (directory / 'SHA256SUMS').read_text().splitlines() if line.strip())
    out = {}
    for name, expected in sums.items():
        name = name.lstrip('*')
        if not (directory / name).is_file():
            raise ValueError('missing release file: ' + name)
        if file_digest(directory / name) != expected:
            raise ValueError('release checksum mismatch: ' + name)
        target = next((t for t in ALL if name.endswith(t + '.zip')), None)
        if target is None:
            continue
        with zipfile.ZipFile(directory / name) as z:
            def member(suffix):
                found = [n for n in z.namelist() if n.endswith(suffix) and n.count('/') == suffix.count('/')]
                return z.read(found[0]) if found else None
            rust = member('/third-party/rust/inventory.json')
            req = member('/qualification/build-dependencies.txt')
            out[target] = (json.loads(member('/third-party/inventory.json')), json.loads(rust) if rust else None,
                           req.decode() if req else '', json.loads(member('/MANIFEST.json')))
    if set(out) != set(ALL):
        raise ValueError('release archives missing: ' + ', '.join(sorted(set(ALL) - set(out))))
    return out, sums


def needed(release):
    """{(kind, name, version): targets} for everything the inventories name."""
    need = {}
    def add(key, target):
        need.setdefault(key, set()).add(target)
    for target, (inv, rust, req, _manifest) in release.items():
        for dist in inv['python_distributions']:
            if canon(dist['name']) != 'el-modem-iax':            # our own extension: in the application source
                add(('pypi', canon(dist['name']), dist['version']), target)
        pins = dict(line.split('==') for line in req.split() if '==' in line)
        for tool in BUILD_TOOLS:
            version = {canon(k): v for k, v in pins.items()}.get(tool)
            if version is None:
                raise ValueError(f'{target}: no pinned version of {tool}')
            add(('pypi', tool, version), target)
        add(('cpython', 'cpython', inv['python'].split()[0]), target)
        for package in inv['system_packages'].values():
            _binary, source, version = package['version_and_source'].split()
            add(('rpm' if package.get('format') == 'rpm' else 'ubuntu', source, version), target)
        for crate in (rust or {}).get('packages', ()):
            add(('crate', crate['name'], crate['version']), target)
    return need


def check_numeric_unchanged(release, previous):
    """The carried-over compiler/OpenBLAS/LLVM sources were matched to these exact binaries."""
    for target in ALL:
        def natives(inv):
            return {n['name'].replace('\\', '/'): n['sha256'] for n in inv['native_libraries']
                    if n['name'].replace('\\', '/').split('/')[0].split('.')[0] in NUMERIC}
        new, old = natives(release[target][0]), natives(previous[target][0])
        if not new or new != old:
            raise ValueError(target + ': numerical libraries changed; their upstream sources need a new review')


class Pack:
    def __init__(self, out, previous):
        self.out, self.previous = out, previous
        self.old = {r['file']: r for r in json.loads((previous / 'source-status.json').read_text())['sources']}
        self.records = []

    def write(self, name, data, **record):
        if any(r['file'] == name for r in self.records):
            raise ValueError('written twice: ' + name)
        path = self.out / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        self.records.append(dict(record, file=name, size=len(data), sha256=digest(data)))

    def reuse(self, name, targets, **extra):
        record = self.old.get(name)
        if record is None:
            return False
        data = (self.previous / name).read_bytes()
        if digest(data) != record['sha256']:
            raise ValueError('previous pack is damaged: ' + name)
        record = {k: v for k, v in record.items() if k not in ('file', 'size', 'sha256', 'targets')}
        self.write(name, data, **dict(record, **extra, targets=sorted(targets)))
        return True


def add_pypi(pack, name, version, targets):
    release = json.loads(fetch(f'https://pypi.org/pypi/{name}/{version}/json'))
    sdists = [f for f in release['urls'] if f['packagetype'] == 'sdist']
    if len(sdists) != 1:
        raise ValueError(f'expected one source distribution for {name} {version}')
    item = sdists[0]
    if PurePosixPath(item['filename']).name != item['filename']:
        raise ValueError('unsafe sdist name')
    for old in pack.old.values():
        if old['file'].startswith('pypi/') and old['sha256'] == item['digests']['sha256']:
            if pack.reuse(old['file'], targets):
                return
    data = fetch(item['url'])
    if digest(data) != item['digests']['sha256']:
        raise ValueError('PyPI checksum mismatch: ' + item['filename'])
    pack.write(f'pypi/{name}/{item["filename"]}', data, package=name, version=version, targets=sorted(targets),
               url=item['url'], verification='exact-version PyPI SHA-256 over HTTPS', status='CHECKSUM_VERIFIED')


def add_cpython(pack, version, targets):
    name = f'cpython/Python-{version}.tar.xz'
    if pack.reuse(name, targets):
        return
    url = f'https://www.python.org/ftp/python/{version}/Python-{version}.tar.xz'
    data = fetch(url)
    bundle = json.loads(fetch(url + '.sigstore'))
    import base64
    signed = base64.b64decode(bundle['messageSignature']['messageDigest']['digest']).hex()
    if digest(data) != signed:
        raise ValueError('CPython archive does not match its Sigstore bundle')
    pack.write(name, data, package='CPython', version=version, targets=sorted(targets), url=url, status='CHECKSUM_VERIFIED',
               verification='official CPython Sigstore bundle SHA-256 matches source archive; signature trust not verified')


def add_crate(pack, name, version, targets, lock):
    checksum = lock.get((name, version))
    if checksum is None:
        raise ValueError(f'crate {name} {version} is not in the Cargo.lock')
    file = f'crates/{name}-{version}.crate'
    if pack.reuse(file, targets):
        return
    url = f'https://static.crates.io/crates/{name}/{name}-{version}.crate'
    data = fetch(url)
    if digest(data) != checksum:
        raise ValueError('crate checksum mismatch: ' + file)
    pack.write(file, data, package=name, version=version, targets=sorted(targets), url=url,
               verification='SHA-256 recorded in Cargo.lock (the release tag or the Rust standard library)', status='CHECKSUM_VERIFIED')


def descriptor_members(text):
    """{filename: sha256} of a Debian source descriptor."""
    body = re.search(r'^Checksums-Sha256:\n((?: .*\n)+)', text, re.M)
    if not body:
        raise ValueError('source descriptor has no SHA-256 list')
    return {line.split()[2]: line.split()[0] for line in body[1].splitlines()}


def add_ubuntu(pack, name, version, targets, uris):
    plain = version.split(':', 1)[-1]
    folder = f'ubuntu/{name}/'
    dsc = f'{name}_{plain}.dsc'
    if folder + dsc in pack.old:
        source = {f: (pack.previous / folder / f).read_bytes()
                  for f in [dsc, *descriptor_members((pack.previous / folder / dsc).read_text())]}
        for file in source:
            pack.reuse(folder + file, targets, version=version)
    else:
        listed = {u[1]: u for u in uris if u[1] == dsc}
        if not listed:
            raise ValueError(f'{name} {version} is in neither the previous pack nor the APT index output')
        base = listed[dsc][0].rsplit('/', 1)[0]
        source = {}
        for url, file, size, kind, checksum in (u for u in uris if u[0].rsplit('/', 1)[0] == base):
            if file != dsc and file not in descriptor_members(fetch(listed[dsc][0].replace('http://', 'https://')).decode()):
                continue
            url = url.replace('http://', 'https://')
            data = fetch(url)
            if len(data) != int(size) or digest(data, kind.lower()) != checksum:
                raise ValueError('Ubuntu index checksum mismatch: ' + file)
            source[file] = data
            pack.write(folder + file, data, package=name, version=version, targets=sorted(targets), url=url,
                       verification="checksum in Ubuntu's signed source index", status='CHECKSUM_VERIFIED')
    for file, checksum in descriptor_members(source[dsc].decode()).items():
        if digest(source[file]) != checksum:
            raise ValueError('source descriptor mismatch: ' + file)


def add_rpm(pack, name, version, targets, verified):
    """A source RPM fetched by fetch_rpm_sources.py inside the build distribution, whose signature rpm -K checked."""
    file = f'{name}-{version}.src.rpm'
    if pack.reuse(f'rpm/{file}', targets):
        return
    record = verified.get(file)
    if record is None:
        raise ValueError(f'{file} is not among the signature-checked source RPMs (run fetch_rpm_sources.py)')
    data = (verified['__dir__'] / file).read_bytes()
    if digest(data) != record['sha256']:
        raise ValueError('source RPM changed after its signature check: ' + file)
    pack.write(f'rpm/{file}', data, package=name, version=version, targets=sorted(targets), url=record.get('url'),
               verification=record['verification'], status='SIGNATURE_VERIFIED')


def read_rpm_sources(directory, release=None, sums=None):
    """{file: record} from fetch_rpm_sources.py's VERIFIED.json, which the Linux CI job wrote beside the build it
    checked; empty without a directory. With the release, the file must belong to the Linux archive in it."""
    if directory is None:
        return {}
    verified = json.loads((directory / 'VERIFIED.json').read_text())
    binding, sources = verified['binding'], verified['sources']
    if release is not None:
        manifest = release['linux-x86_64'][3]
        if binding.get('executable_sha256') != manifest.get('artifact_sha256'):
            raise ValueError('source RPMs were checked for a different Linux executable')
        if binding.get('revision') is None or binding.get('revision') != manifest.get('source_revision'):
            raise ValueError('source RPMs were checked for a different revision')
        archives = [name for name in sums if name.endswith('-linux-x86_64.zip')]
        if len(archives) != 1 or binding.get('archive') != archives[0] or not binding.get('archive_sha256') \
                or binding['archive_sha256'] != sums[archives[0]]:
            raise ValueError('source RPMs are not bound to the released Linux archive')
        inventory = manifest.get('files', {}).get('third-party/inventory.json', {}).get('sha256')
        if inventory is None or binding.get('inventory_sha256') != inventory:
            raise ValueError('source RPMs were checked against a different inventory')
    for file in sources:
        if PurePosixPath(file).name != file or not file.endswith('.src.rpm'):
            raise ValueError('unsafe source RPM name: ' + file)
    return dict(sources, __dir__=directory)


def add_application(pack, repo, tag, release):
    """The tagged source in Git's LF form and, for Windows, the CRLF form its builder checked out."""
    def git(*a):
        return subprocess.run(['git', '-C', str(repo), *a], check=True, capture_output=True).stdout
    revision = git('rev-parse', tag + '^{commit}').decode().strip()
    bindings, short = [], revision[:7]
    for form, autocrlf, targets in (('', 'false', [t for t in ALL if not t.startswith('windows')]),
                                    ('-windows-builder', 'true', [t for t in ALL if t.startswith('windows')])):
        data = git('-c', 'core.autocrlf=' + autocrlf, 'archive', '--format=tar.gz',
                   f'--prefix=el-modem-{short}/', revision)
        with tarfile.open(fileobj=io.BytesIO(data)) as bundle:
            contents = {m.name.split('/', 1)[1]: bundle.extractfile(m).read() for m in bundle if m.isfile()}
        for target in targets:
            inv, _rust, _req, manifest = release[target]
            if manifest['source_revision'] != revision:
                raise ValueError(target + ': archive was built from another revision')
            modules = inv['build_manifest']['local_modules']
            for name, expected in modules.items():
                if digest(contents[name.replace('\\', '/')]) != expected:
                    raise ValueError(f'{target}: embedded module differs from the tag: {name}')
            if digest(contents['packaging/el_modem.spec']) != inv['build_manifest']['specification_sha256']:
                raise ValueError(target + ': build specification differs from the tag')
            bindings.append(dict(target=target, artifact_sha256=inv['artifact_sha256'], modules_verified=len(modules),
                                 specification_verified=True, source_form='Windows CRLF checkout' if form else 'Git LF'))
        pack.write(f'application/el-modem-{short}{form}-source.tar.gz', data, package='el-modem' + form, version=revision,
                   targets=targets, verification='embedded modules and build specification match this source',
                   status='HASH_BOUND_TO_ARTIFACT', url=f'https://github.com/donfanning/el-modem/tree/{revision}')
        if not form:
            tagged = contents
    return revision, bindings, tagged


def add_rust_standard_library(pack, version, commit):
    """Rust links its standard library into the IAX extension; its own Cargo.lock names the crates inside it."""
    url = f'https://static.rust-lang.org/dist/rust-src-{version}.tar.xz'
    data = fetch(url)
    if digest(data) != fetch(url + '.sha256').decode().split()[0]:
        raise ValueError('Rust source checksum mismatch')
    with tarfile.open(fileobj=io.BytesIO(data)) as bundle:
        texts = {m.name: m for m in bundle if m.name.endswith(('/git-commit-hash', '/library/Cargo.lock'))}
        def text(suffix):
            return bundle.extractfile(next(m for n, m in texts.items() if n.endswith(suffix))).read().decode()
        if text('/git-commit-hash').strip() != commit:
            raise ValueError('the Rust source is not the commit recorded in the extension')
        lock = {(p['name'], p['version']): p['checksum'] for p in tomllib.loads(text('/library/Cargo.lock'))['package']
                if 'checksum' in p}
    pack.write(f'rust/rust-src-{version}.tar.xz', data, package='rust-standard-library', version=version, targets=list(ALL),
               url=url, status='CHECKSUM_VERIFIED',
               verification='official SHA-256 over HTTPS; commit matches the one recorded in the extension')
    have = {r['file'] for r in pack.records}
    for name, crate_version in sorted(lock):
        if f'crates/{name}-{crate_version}.crate' not in have:
            add_crate(pack, name, crate_version, ALL, lock)


def add_driver_baseline(pack, tagged):
    """The pinned Microsoft sample the Windows driver's overlay applies to."""
    manifest = json.loads(tagged['packaging/windows-driver/source-manifest.json'])
    file = f'upstream/windows-driver-samples/VirtualSerial2-{manifest["revision"][:8]}.tar.gz'
    members = {}
    names = {f'{manifest["subdirectory"]}/{n}': h for n, h in manifest['upstream_files'].items()}
    for name, expected in {**names, 'LICENSE': None}.items():
        data = fetch(f'https://raw.githubusercontent.com/microsoft/Windows-driver-samples/{manifest["revision"]}/{name}')
        if expected:
            text = data.decode('utf-16' if data[:2] in (b'\xff\xfe', b'\xfe\xff') else 'utf-8-sig')
            text = text.replace('\r\n', '\n')                          # as prepare_source.normalized()
            normal = (text if text.endswith('\n') else text + '\n').encode()
            if digest(normal) != expected:
                raise ValueError('Microsoft sample differs from the pinned manifest: ' + name)
        members[f'Windows-driver-samples-{manifest["revision"][:8]}/{name}'] = data
    carried = next((r for r in pack.records if r['file'] == file), None)
    if carried is not None:                                 # reused from the previous pack: must hold the same files
        with tarfile.open(pack.out / file) as bundle:
            held = {m.name: bundle.extractfile(m).read() for m in bundle if m.isfile()}
        if held != members:
            raise ValueError('the previous pack\'s driver baseline differs from the pinned manifest: ' + file)
        return
    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode='wb', mtime=0) as packed, tarfile.open(fileobj=packed, mode='w') as bundle:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            bundle.addfile(info, io.BytesIO(data))
    pack.write(file, buffer.getvalue(),
               package='windows-driver-samples', version=manifest['revision'], targets=['windows-driver'],
               url=f'https://github.com/microsoft/Windows-driver-samples/tree/{manifest["revision"]}',
               verification="files match the release tag's source manifest", status='CHECKSUM_VERIFIED')


def notices_from(path):
    """License-named text files inside a source archive."""
    if path.suffix == '.crate' or '.tar' in path.name:
        with tarfile.open(path) as bundle:
            for member in bundle:
                name = PurePosixPath(member.name)
                if (member.isfile() and NOTICE.match(name.name) and name.suffix.lower() in TEXT and member.size < 2 << 20
                        and not name.is_absolute() and '..' not in name.parts):
                    yield str(name), bundle.extractfile(member).read()


def system_notices(directory, sums):
    """{target: {path: bytes}}: the system package licence files each released archive carries."""
    out = {}
    for name in sums:
        name = name.lstrip('*')
        target = next((t for t in ALL if name.endswith(t + '.zip')), None)
        if target is None:
            continue
        with zipfile.ZipFile(directory / name) as z:
            for member in z.namelist():
                parts = member.split('/')
                if parts[1:4] == ['third-party', 'licenses', 'system-packages'] and not member.endswith('/'):
                    out.setdefault(target, {})['/'.join(parts[4:])] = z.read(member)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ('release', 'previous', 'previous-notices', 'previous-release', 'repo', 'readme', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--apt-uris', type=Path, help='`apt-get --print-uris source` output (needed for Ubuntu packages)')
    parser.add_argument('--tag', required=True)
    parser.add_argument('--rust', nargs=2, metavar=('VERSION', 'COMMIT'), required=True,
                        help='from `strings` on the extension: "rustc version ..." and the /rustc/<commit> paths')
    parser.add_argument('--version', required=True)
    parser.add_argument('--rpm-sources', type=Path,
                        help='source RPMs from fetch_rpm_sources.py (needed when a build ran on an RPM distribution)')
    args = parser.parse_args()
    root = args.out / 'source'
    if root.exists():
        raise SystemExit('output exists: ' + str(root))
    release, sums = read_release(args.release)
    check_numeric_unchanged(release, read_release(args.previous_release)[0])
    uris = [(m[1], m[2], m[3], m[4], m[5]) for m in
            re.finditer(r"^'([^']+)' (\S+) (\d+) (SHA256|SHA512):([0-9a-f]+)$",
                        args.apt_uris.read_text() if args.apt_uris else '', re.M)]
    pack = Pack(root, args.previous)
    rpm_sources = read_rpm_sources(args.rpm_sources, release, {k.lstrip('*'): v for k, v in sums.items()})
    revision, bindings, tagged = add_application(pack, args.repo, args.tag, release)
    lock = {(p['name'], p['version']): p['checksum'] for p in
            tomllib.loads(tagged['native/iax/Cargo.lock'].decode())['package'] if 'checksum' in p}
    need = needed(release)
    for (kind, name, version), targets in sorted(need.items()):
        print(kind, name, version, flush=True)
        if kind == 'pypi':
            add_pypi(pack, name, version, targets)
        elif kind == 'cpython':
            add_cpython(pack, version, targets)
        elif kind == 'ubuntu':
            add_ubuntu(pack, name, version, targets, uris)
        elif kind == 'rpm':
            add_rpm(pack, name, version, targets, rpm_sources)
        else:
            add_crate(pack, name, version, targets, lock)
    for name, record in pack.old.items():
        if name.startswith('upstream/'):
            pack.reuse(name, record['targets'])
    add_rust_standard_library(pack, *args.rust)
    add_driver_baseline(pack, tagged)

    pack.records.sort(key=lambda r: r['file'])
    status = json.dumps(dict(schema=1, release=args.version, source_revision=revision, release_files=sums,
                             status='SOURCES_RETAINED_REVIEW_REQUIRED', errors=[], sources=pack.records), indent=2) + '\n'
    binding = json.dumps(dict(source_revision=revision, artifacts=bindings), indent=2) + '\n'
    readme = args.readme.read_text()
    for name, text in (('source-status.json', status), ('SOURCE_BINDINGS.json', binding), ('README.md', readme)):
        (root / name).write_text(text)

    files = {'source-status.json': status.encode(), 'SOURCE_BINDINGS.json': binding.encode(), 'README.md': readme.encode()}
    reused = {r['file'] for r in pack.records} & set(pack.old)
    kept = {canon(pack.old[f]['package']) + '/' + str(pack.old[f].get('version')) for f in reused}
    for path in sorted(args.previous_notices.rglob('*')):
        name = path.relative_to(args.previous_notices).as_posix()
        if not path.is_file() or name in files or name in ('MANIFEST.json', 'component-notices/inventory.json'):
            continue
        parts = name.split('/')
        if parts[0] == 'component-notices' and canon(parts[1]) + '/' + parts[2] not in kept:
            continue                                                  # a component version this release does not use
        files[name] = path.read_bytes()
    for target, files_in in system_notices(args.release, sums).items():   # source RPMs are not unpacked
        for name, data in files_in.items():
            files[f'system-notices/{target}/{name}'] = data
    for record in pack.records:
        if record['file'] in pack.old or record['file'].startswith('application/'):
            continue
        for name, data in notices_from(root / record['file']):
            files[f'component-notices/{record["package"]}/{record["version"].replace(":", "_")}/{name}'] = data
    files['MANIFEST.json'] = (json.dumps(dict(schema=1, release=args.version, source_revision=revision,
        files={n: dict(bytes=len(d), sha256=digest(d)) for n, d in sorted(files.items())}), indent=2) + '\n').encode()
    stem = f'el-modem-{args.version}'
    with zipfile.ZipFile(args.out / f'{stem}-notice-supplement.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        for name, data in sorted(files.items()):
            z.writestr(name, data)
    with tarfile.open(args.out / f'{stem}-source-supplement.tar.gz', 'w:gz', compresslevel=1) as bundle:
        for path in sorted(p for p in root.rglob('*') if p.is_file()):
            bundle.add(path, path.relative_to(root).as_posix())
    print(len(pack.records), 'source archives,', len(reused), 'reused;', len(files), 'notice files')


if __name__ == '__main__':
    main()
