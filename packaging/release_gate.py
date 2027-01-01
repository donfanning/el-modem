"""Tie a release tag to the exact candidate files that one CI run built and kept.

A passing build is not enough to release from: a run without an encryption recipient builds and tests every
target and keeps none of them. So each target's job writes a receipt once its encrypted files are uploaded, and
a version tag is accepted only when one run of the tagged commit has a matching receipt for every target.

    version VERSION        the candidate version is well formed and is the program's own VERSION
    record ...             in a build job, after the upload: write the target's receipt
    promote ...            in the tag's job: find the runs that qualify and write release-receipt.json
    files RECEIPT DIR      before publishing: DIR holds exactly the files of one qualifying run

A receipt names the version, target, public commit, CI run and attempt, the hash of the archive's MANIFEST.json, the
hash of every file before and after encryption, and the ID and digest of the uploaded artifact. ``promote`` compares
the last two with GitHub's own record, and needs the upload to be still there: it is kept for a few days, the receipt
for longer. Jobs run again upload under their own attempt number, and only a target's latest attempt counts.

``promote`` cannot decrypt anything, so it does not show that the files at hand are the accepted ones. ``files``
does, and is needed before publishing. Nothing here publishes or approves a release.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import zipfile

WORKFLOW = '.github/workflows/build.yml'
TARGETS = ('linux-arm64', 'linux-x86_64', 'macos-arm64', 'macos-x86_64', 'windows-x86_64')
EXTRA = {'linux-arm64': ('-rpm-sources.tar',), 'linux-x86_64': ('-rpm-sources.tar',),
         'windows-x86_64': ('-setup.exe',)}
NOT_PUBLISHED = '-rpm-sources.tar'                          # an input of the source pack
VERSION = re.compile(r'[0-9]+\.[0-9]+\.[0-9]+(-rc[0-9]+)?')
HEX = re.compile(r'[0-9a-f]{64}')
UPLOAD, RECEIPT = 'encrypted-candidate', 'candidate-receipt'               # one artifact of each per target and attempt
RECEIPT_FILE = 'receipt.json'


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def expected_files(version, target):
    return [f'el-modem-{version}-{target}{suffix}' for suffix in ('.zip', *EXTRA.get(target, ()))]


def artifact_name(kind, target, attempt):
    return f'{kind}-{target}-attempt-{attempt}'


def check_version(version, root):
    """The version is well formed and is the one the source at root reports."""
    if not VERSION.fullmatch(version):
        raise ValueError('not a release version: ' + version)
    source = (Path(root) / 'lab/asterisk/modem_dce.py').read_text(encoding='utf-8')
    own = re.search(r'^VERSION = "([^"]+)"', source, re.M)
    if own is None or own[1] != version:
        raise ValueError(f'version {version} is not the version in the source ({own[1] if own else "none"})')


def record(archive, encrypted, version, target, revision, run_id, run_attempt, artifact_id, artifact_digest):
    """The receipt for one target, from the files its job just encrypted and uploaded."""
    names = expected_files(version, target)
    held, wanted = {p.name for p in encrypted.iterdir()}, {n + s for n in names for s in ('.age', '.age.json')}
    if held != wanted:
        raise ValueError(f'encrypted files differ from the expected set: {sorted(held ^ wanted)}')
    files = {}
    for name in names:
        report = json.loads((encrypted / (name + '.age.json')).read_text())
        if digest(encrypted / (name + '.age')) != report['ciphertext_sha256']:
            raise ValueError('encrypted file changed after encryption: ' + name)
        files[name] = dict(sha256=report['plaintext_sha256'], encrypted_sha256=report['ciphertext_sha256'])
    if digest(archive) != files[names[0]]['sha256']:
        raise ValueError('the archive is not the one that was encrypted')
    with zipfile.ZipFile(archive) as bundle:
        raw = bundle.read(f'el-modem-{version}-{target}/MANIFEST.json')
    manifest = json.loads(raw)
    for field, value in (('version', version), ('target', target), ('source_revision', revision)):
        if manifest[field] != value:
            raise ValueError(f'the archive manifest has another {field}: {manifest[field]}')
    receipt = dict(schema=1, version=version, target=target, source_revision=revision, run_id=run_id,
                   run_attempt=run_attempt, manifest_sha256=hashlib.sha256(raw).hexdigest(),
                   executable_sha256=manifest['artifact_sha256'], files=files,
                   artifact=dict(id=artifact_id, name=artifact_name(UPLOAD, target, run_attempt),
                                 sha256=artifact_digest.removeprefix('sha256:')))
    check_receipt(receipt, version, target, revision, run_id, run_attempt)
    return receipt


def check_receipt(receipt, version, target, revision, run_id, run_attempt):
    for field, value in (('schema', 1), ('version', version), ('target', target), ('source_revision', revision),
                         ('run_id', run_id), ('run_attempt', run_attempt)):
        if receipt.get(field) != value:
            raise ValueError(f'{target}: the receipt has {field} {receipt.get(field)}, not {value}')
    if sorted(receipt['files']) != sorted(expected_files(version, target)):
        raise ValueError(f'{target}: the receipt does not cover the expected files')
    hashes = [receipt['manifest_sha256'], receipt['executable_sha256'], receipt['artifact']['sha256']]
    hashes += [h for f in receipt['files'].values() for h in (f['sha256'], f['encrypted_sha256'])]
    if not all(isinstance(h, str) and HEX.fullmatch(h) for h in hashes):
        raise ValueError(f'{target}: the receipt has a missing or malformed hash')


def read_receipt(api, repository, listed):
    data = api(f'repos/{repository}/actions/artifacts/{listed["id"]}/zip')
    if listed['digest'] != 'sha256:' + hashlib.sha256(data).hexdigest():
        raise ValueError(listed['name'] + ': the download does not match its digest')
    with zipfile.ZipFile(io.BytesIO(data)) as bundle:
        if bundle.namelist() != [RECEIPT_FILE]:
            raise ValueError(listed['name'] + ': unexpected contents')
        return json.loads(bundle.read(RECEIPT_FILE))


def latest_pair(artifacts, target, last_attempt):
    """(attempt, upload, receipt) of a target's latest attempt, which must have exactly one of each, not expired."""
    name = re.compile(f'(?:{UPLOAD}|{RECEIPT})-{re.escape(target)}-attempt-([1-9][0-9]*)')
    attempts = [int(m[1]) for m in (name.fullmatch(a['name']) for a in artifacts) if m]
    if not attempts:
        raise ValueError(f'{target}: the run kept no encrypted candidate')
    attempt, pair = max(attempts), []                       # either half counts: an upload may lack its receipt
    if attempt > last_attempt:
        raise ValueError(f'{target}: files from attempt {attempt}, but the run had {last_attempt}')
    for kind in (UPLOAD, RECEIPT):
        listed = [a for a in artifacts if a['name'] == artifact_name(kind, target, attempt)]
        if len(listed) != 1:
            raise ValueError(f'{target}: attempt {attempt} has {len(listed)} {kind} artifacts, not one')
        if listed[0]['expired']:
            raise ValueError(f'{target}: the {kind} of attempt {attempt} has expired')
        pair += listed
    return attempt, *pair


def qualify(api, repository, run, version, revision):
    """{target: receipt} for a run that built and kept every target of this version; ValueError otherwise."""
    for field, value in (('event', 'workflow_dispatch'), ('conclusion', 'success'), ('head_sha', revision),
                         ('path', WORKFLOW)):
        if run[field] != value:
            raise ValueError(f'{field} is {run[field]}')
    if run['head_repository']['full_name'] != repository:
        raise ValueError('it ran for another repository')
    page = json.loads(api(f'repos/{repository}/actions/runs/{run["id"]}/artifacts?per_page=100'))
    artifacts = page['artifacts']
    if page['total_count'] != len(artifacts):
        raise ValueError('more artifacts than one page lists')
    receipts = {}
    for target in TARGETS:                                  # a partial re-run leaves targets at different attempts
        attempt, upload, listed = latest_pair(artifacts, target, run['run_attempt'])
        receipt = read_receipt(api, repository, listed)
        check_receipt(receipt, version, target, revision, run['id'], attempt)
        named = receipt['artifact']
        if (named['id'], named['name'], 'sha256:' + named['sha256']) != (upload['id'], upload['name'], upload['digest']):
            raise ValueError(f'{target}: the receipt is for another upload')
        receipts[target] = receipt
    return receipts


def promote(api, repository, tag, revision, root):
    """(release receipt, reasons the other runs were passed over); ValueError when no run qualifies."""
    if not tag.startswith('v'):
        raise ValueError('not a version tag: ' + tag)
    version = tag[1:]
    check_version(version, root)
    runs = json.loads(api(f'repos/{repository}/actions/workflows/{Path(WORKFLOW).name}/runs?head_sha={revision}'
                          '&event=workflow_dispatch&per_page=100'))['workflow_runs']
    qualifying, refused = [], []
    for run in sorted(runs, key=lambda r: r['created_at'], reverse=True):
        try:
            qualifying.append(dict(run_id=run['id'], targets=qualify(api, repository, run, version, revision)))
        except (ValueError, KeyError, TypeError, zipfile.BadZipFile, subprocess.CalledProcessError) as error:
            refused.append(f'run {run["id"]}: {error if isinstance(error, ValueError) else repr(error)}')
    if not qualifying:
        raise ValueError('\n'.join([f'no run built and kept all {len(TARGETS)} {version} candidates for {revision}; dispatch '
                                    f'build.yml with candidate_version {version} and a candidate_recipient', *refused]))
    return dict(schema=1, tag=tag, version=version, source_revision=revision, runs=qualifying), refused


def published(run):
    return {name: f['sha256'] for receipt in run['targets'].values() for name, f in receipt['files'].items()
            if not name.endswith(NOT_PUBLISHED)}


def check_files(release, directory):
    """(run ID, file names no receipt covers): the directory's candidate files are all from one qualifying run."""
    present = {p.name: digest(p) for p in directory.iterdir() if p.is_file()}
    problems = []
    for run in release['runs']:
        files = published(run)
        wrong = sorted(name for name, expected in files.items() if present.get(name) != expected)
        if not wrong:
            return run['run_id'], sorted(set(present) - set(files))
        problems.append(f'run {run["run_id"]}: missing or different: ' + ', '.join(wrong))
    raise ValueError('\n'.join(['these are not the files one accepted run built', *problems]))


def github(path):
    return subprocess.run(['gh', 'api', path], check=True, stdout=subprocess.PIPE).stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('version')
    p.add_argument('version')
    p.add_argument('--root', type=Path, default=Path('.'))
    p = commands.add_parser('record')
    p.add_argument('archive', type=Path)
    p.add_argument('encrypted', type=Path)
    p.add_argument('output', type=Path)
    for name in ('version', 'target', 'revision', 'artifact-digest'):
        p.add_argument('--' + name, required=True)
    for name in ('run-id', 'run-attempt', 'artifact-id'):
        p.add_argument('--' + name, type=int, required=True)
    p = commands.add_parser('promote')
    p.add_argument('output', type=Path)
    for name in ('repository', 'tag', 'revision'):
        p.add_argument('--' + name, required=True)
    p.add_argument('--root', type=Path, default=Path('.'))
    p = commands.add_parser('files')
    p.add_argument('receipt', type=Path)
    p.add_argument('directory', type=Path)
    a = parser.parse_args()
    try:
        if a.command == 'version':
            check_version(a.version, a.root)
        elif a.command == 'record':
            receipt = record(a.archive, a.encrypted, a.version, a.target, a.revision, a.run_id, a.run_attempt,
                             a.artifact_id, a.artifact_digest)
            a.output.parent.mkdir(parents=True, exist_ok=True)
            a.output.write_text(json.dumps(receipt, indent=2) + '\n')
            print(json.dumps(receipt))
        elif a.command == 'promote':
            release, refused = promote(github, a.repository, a.tag, a.revision, a.root)
            a.output.write_text(json.dumps(release, indent=2) + '\n')
            lines = [f'{a.tag} = {a.revision}']
            for run in release['runs']:
                lines += ['', f'Run {run["run_id"]} qualifies:', '', '```',
                          *(f'{h}  {n}' for n, h in sorted(published(run).items())), '```']
            lines += ['', *('Passed over ' + reason for reason in refused)]
            print('\n'.join(lines))
            if os.environ.get('GITHUB_STEP_SUMMARY'):
                with open(os.environ['GITHUB_STEP_SUMMARY'], 'a', encoding='utf-8') as summary:
                    summary.write('\n'.join(lines) + '\n')
        else:
            run_id, others = check_files(json.loads(a.receipt.read_text()), a.directory)
            print(f'every candidate file is from run {run_id}')
            if others:
                print('not covered by a receipt: ' + ', '.join(others))
    except ValueError as error:
        raise SystemExit(f'release gate: {error}')


if __name__ == '__main__':
    main()
