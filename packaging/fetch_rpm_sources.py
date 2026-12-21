"""Fetch and check the source RPMs that a Linux build's inventory names.

The Linux release is built in an almalinux:8 container. Its CI job runs this in that same container right
after the inventory, while the repositories still carry the exact versions it bundled:

    python fetch_rpm_sources.py candidate-notices/inventory.json OUT --revision SHA [--archive ZIP]

For every system package whose inventory record has format "rpm", the script:
- refuses a source RPM name that is not a plain, well-formed NAME-VERSION-RELEASE.src.rpm;
- downloads that exact source RPM with `dnf download --source`;
- checks that the file's own header is that name, version and release and is a source package (rpm -qp);
- checks its signature with rpm -K in a keyring of its own. That keyring holds only the distribution key
  file, and only when the file's fingerprints are exactly the pinned AlmaLinux 8 keys.

OUT/VERIFIED.json binds the result to the executable digest the inventory names, the public revision, and,
when given, the archive's digest. build_source_pack.py --rpm-sources packs only these files.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

# The keys in AlmaLinux 8's /etc/pki/rpm-gpg/RPM-GPG-KEY-AlmaLinux, matched against
# https://repo.almalinux.org/almalinux/RPM-GPG-KEY-AlmaLinux-8 (all three) and
# https://almalinux.org/security/ (5E9B... and BC5E...).
PINNED = {
    '5E9B8F5617B5066CE92057C3488FCF7C3ABB34F8': 'AlmaLinux 8 release key 488FCF7C3ABB34F8',
    'E53CF5EF91CEB0AD1812ECB851D6647EC21AD6EA': 'AlmaLinux 8 release key 51D6647EC21AD6EA',
    'BC5EDDCADF502C077F1582882AE81E8ACED7258B': 'AlmaLinux release key 2AE81E8ACED7258B',
}
KEY_FILE = Path('/etc/pki/rpm-gpg/RPM-GPG-KEY-AlmaLinux')
SOURCE_RPM = re.compile(r'^([A-Za-z0-9][A-Za-z0-9._+-]*)-([A-Za-z0-9._+~^]+)-([A-Za-z0-9._+~^]+)\.src\.rpm$')


def parse(source_rpm):
    """(name, version, release) of a well-formed source RPM file name; ValueError otherwise."""
    match = SOURCE_RPM.fullmatch(source_rpm) if isinstance(source_rpm, str) else None
    if match is None or '/' in source_rpm or '..' in source_rpm:
        raise ValueError('not a plain source RPM name: ' + repr(source_rpm))
    return match.groups()


def needed(inventory):
    """{source rpm: (name, version, release)} for every RPM system package in the inventory."""
    out = {}
    for package, record in inventory['system_packages'].items():
        if record.get('format') != 'rpm':
            continue
        name, version, release = parse(record['source_rpm'])
        _binary, source, source_version = record['version_and_source'].split()
        if (source, source_version) != (name, version + '-' + release):
            raise ValueError(f'{package}: version_and_source does not match {record["source_rpm"]}')
        out[record['source_rpm']] = (name, version, release)
    return out


def key_fingerprints(key_file):
    shown = subprocess.run(['gpg', '--show-keys', '--with-colons', str(key_file)], check=True,
                           capture_output=True, text=True).stdout
    return [line.split(':')[9] for line in shown.splitlines() if line.startswith('fpr:')]


def header_identity(path):
    """(name, version, release, is source package) from the file's own header."""
    out = subprocess.run(['rpm', '-qp', '--nosignature', '--qf', '%{NAME}|%{VERSION}|%{RELEASE}|%{SOURCEPACKAGE}',
                          str(path)], check=True, capture_output=True, text=True).stdout
    name, version, release, source = out.split('|')
    return name, version, release, source == '1'


def check_signature(path, dbpath):
    """The signing key ID if rpm -Kv passes every check against the dedicated keyring; ValueError otherwise."""
    check = subprocess.run(['rpm', '--dbpath', str(dbpath), '-Kv', str(path)], capture_output=True, text=True)
    lines = [line.strip() for line in check.stdout.splitlines()[1:] if line.strip()]
    if check.returncode != 0 or not lines or not all(line.endswith(': OK') for line in lines):
        raise ValueError('signature check failed: ' + check.stdout.strip() + check.stderr.strip())
    keys = {m.lower() for m in re.findall(r'Signature, key ID ([0-9a-fA-F]{8}): OK', check.stdout)}
    if len(keys) != 1:
        raise ValueError('no single signing key: ' + check.stdout.strip())
    return keys.pop()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('inventory', type=Path, help='the build\'s candidate-notices/inventory.json')
    p.add_argument('output', type=Path)
    p.add_argument('--revision', required=True, help='public commit the executable was built from')
    p.add_argument('--archive', type=Path, help='the release archive carrying this inventory (digest recorded)')
    p.add_argument('--key-file', type=Path, default=KEY_FILE)
    a = p.parse_args(argv)
    inventory = json.loads(a.inventory.read_text())
    wanted = needed(inventory)
    fingerprints = key_fingerprints(a.key_file)
    if not fingerprints or set(fingerprints) - set(PINNED):
        raise SystemExit(f'{a.key_file}: fingerprints {fingerprints} are not the pinned AlmaLinux 8 keys')
    a.output.mkdir(parents=True, exist_ok=True)
    verified = {}
    with tempfile.TemporaryDirectory() as dbpath:
        subprocess.run(['rpm', '--dbpath', dbpath, '--initdb'], check=True)
        subprocess.run(['rpm', '--dbpath', dbpath, '--import', str(a.key_file)], check=True)
        for file, (name, version, release) in sorted(wanted.items()):
            path = a.output / file
            if not path.is_file():
                subprocess.run(['dnf', '-q', 'download', '--source', '--enablerepo=*-source', '--destdir',
                                str(a.output), f'{name}-{version}-{release}'], check=True)
            if header_identity(path) != (name, version, release, True):
                raise SystemExit(f'{file}: header says {header_identity(path)}, not that source package')
            key = check_signature(path, dbpath)
            fingerprint = next((f for f in fingerprints if f.lower().endswith(key)), None)
            if fingerprint is None:
                raise SystemExit(f'{file}: signed by key {key}, not a pinned key')
            verified[file] = dict(
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(), url=None,
                verification=f'rpm -Kv in a keyring holding only the pinned AlmaLinux keys; signed by {PINNED[fingerprint]} ({fingerprint}); '
                             f'header identity {name} {version}-{release} source package (rpm -qp)')
            print(file, 'OK', key, flush=True)
    binding = dict(executable_sha256=inventory['artifact_sha256'], revision=a.revision,
                   inventory_sha256=hashlib.sha256(a.inventory.read_bytes()).hexdigest())
    if a.archive:
        binding['archive'] = a.archive.name
        binding['archive_sha256'] = hashlib.sha256(a.archive.read_bytes()).hexdigest()
    (a.output / 'VERIFIED.json').write_text(json.dumps(dict(binding=binding, sources=verified), indent=2) + '\n')


if __name__ == '__main__':
    sys.exit(main())
