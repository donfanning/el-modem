# SPDX-License-Identifier: MS-PL
# Copyright (c) 2026 Don Fanning
"""Regenerate overlay.patch and the manifest's result hashes from an edited tree.

The counterpart of prepare_source.py. Give it a project tree (as
prepare_source.py produces, then edited); it fetches the pinned Microsoft
files again, diffs the tree against them, writes overlay.patch, records the
result hashes, and finally proves the round trip by reconstructing into a
fresh directory and comparing every file. Nothing is written when any step
fails.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

from prepare_source import normalized

SOURCE_SUFFIXES = {'.c', '.h', '.inx', '.rc', '.vcxproj', '.sln'}


def fetch_upstream(manifest, target, upstream=None):
    import urllib.request
    for name, expected in manifest['upstream_files'].items():
        if upstream is None:
            url = ('https://raw.githubusercontent.com/microsoft/Windows-driver-samples/'
                   + manifest['revision'] + '/' + manifest['subdirectory'] + '/' + name)
            with urllib.request.urlopen(url, timeout=30) as response:
                data = response.read()
        else:
            data = (upstream / name).read_bytes()
        content = normalized(data)
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError('Upstream source mismatch: ' + name)
        path = target / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)


def tree_files(tree):
    return sorted(p.relative_to(tree).as_posix() for p in tree.rglob('*')
                  if p.is_file() and p.suffix in SOURCE_SUFFIXES)


def make(tree, upstream=None):
    here = Path(__file__).resolve().parent
    manifest = json.loads((here / 'source-manifest.json').read_text())
    with tempfile.TemporaryDirectory() as scratch:
        repo = Path(scratch) / 'repo'
        repo.mkdir()
        fetch_upstream(manifest, repo, upstream)
        git = ['git', '-c', 'core.autocrlf=false', '-c', 'user.name=overlay', '-c', 'user.email=overlay@localhost']
        subprocess.run(git + ['init', '-q'], cwd=repo, check=True)
        subprocess.run(git + ['add', '-A'], cwd=repo, check=True)
        subprocess.run(git + ['commit', '-q', '-m', 'upstream'], cwd=repo, check=True)
        results = {}
        for name in tree_files(tree):
            content = normalized((tree / name).read_bytes())
            target = repo / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
            results[name] = hashlib.sha256(content).hexdigest()
        subprocess.run(git + ['add', '-A'], cwd=repo, check=True)
        patch = subprocess.run(git + ['diff', '--cached', '--no-color', '--no-renames'], cwd=repo,
                               check=True, capture_output=True).stdout
        if not patch:
            raise ValueError('The tree is identical to upstream; nothing to record')

        new_manifest = dict(manifest, result_files=dict(sorted(results.items())))
        staged = Path(scratch) / 'staged'
        staged.mkdir()
        shutil.copy(here / 'prepare_source.py', staged)
        shutil.copy(here / 'LICENSE', staged)
        (staged / 'overlay.patch').write_bytes(patch)
        (staged / 'source-manifest.json').write_text(json.dumps(new_manifest, indent=2) + '\n')

        # Prove it: reconstruct from the staged overlay and compare every file.
        check = Path(scratch) / 'check'
        upstream_witness = Path(scratch) / 'upstream'
        fetch_upstream(manifest, upstream_witness, upstream)
        subprocess.run(['python3', str(staged / 'prepare_source.py'), str(check),
                        '--upstream', str(upstream_witness)], check=True, capture_output=True)
        for name, digest in results.items():
            if hashlib.sha256((check / name).read_bytes()).hexdigest() != digest:
                raise ValueError('Round trip mismatch: ' + name)

        (here / 'overlay.patch').write_bytes(patch)
        (here / 'source-manifest.json').write_text(json.dumps(new_manifest, indent=2) + '\n')
    return dict(status='PASS', result_files=len(results), patch_bytes=len(patch))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tree', type=Path, help='Edited project tree (prepare_source.py layout)')
    parser.add_argument('--upstream', type=Path, help='Offline source witness')
    args = parser.parse_args()
    print(json.dumps(make(args.tree.resolve(), args.upstream), indent=2))
