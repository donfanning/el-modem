"""The release gate accepts only one run's complete, matching receipts; GitHub is a dictionary here."""
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import release_gate as gate

REPO, SHA, VERSION = 'owner/modem', 'a' * 40, '1.2.3'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def zipped(files):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w') as bundle:
        for name, data in files.items():
            bundle.writestr(name, data)
    return buffer.getvalue()


def receipt(target, run_id=7, build='one', attempt=1):
    return dict(schema=1, version=VERSION, target=target, source_revision=SHA, run_id=run_id, run_attempt=attempt,
                manifest_sha256=sha(b'manifest'), executable_sha256=sha(b'exe'),
                files={n: dict(sha256=sha((build + n).encode()), encrypted_sha256=sha(b'age' + n.encode()))
                       for n in gate.expected_files(VERSION, target)},
                artifact=dict(id=run_id * 100 + gate.TARGETS.index(target) + 10 * attempt,
                              name=f'encrypted-candidate-{target}-attempt-{attempt}',
                              sha256=sha((build + target).encode())))


class GitHub:
    """Runs with their artifacts, answering the three requests the gate makes."""
    def __init__(self):
        self.runs, self.artifacts, self.downloads = [], {}, {}

    def add_run(self, run_id=7, receipts=None, **change):
        run = dict(id=run_id, run_attempt=1, event='workflow_dispatch', conclusion='success', head_sha=SHA, path=gate.WORKFLOW,
                   head_repository=dict(full_name=REPO), created_at=f'2026-12-23T00:{run_id:02}:00Z')
        self.runs.append(dict(run, **change))
        self.artifacts[run_id] = []
        for item in [receipt(t, run_id) for t in gate.TARGETS] if receipts is None else receipts:
            self.add_receipt(run_id, item)
        return run_id

    def add_receipt(self, run_id, item):
        kept, number = item['artifact'], item['artifact']['id'] + 50
        self.downloads[number] = data = zipped({gate.RECEIPT_FILE: json.dumps(item)})
        name = kept['name'].replace('encrypted-candidate', 'candidate-receipt')
        self.artifacts[run_id] += [
            dict(id=kept['id'], name=kept['name'], digest='sha256:' + kept['sha256'], expired=False),
            dict(id=number, name=name, digest='sha256:' + sha(data), expired=False)]

    def find(self, name, attempt=1):
        return next(a for a in self.artifacts[7] if a['name'] == f'{name}-attempt-{attempt}')

    def __call__(self, path):
        prefix = f'repos/{REPO}/actions/'
        assert path.startswith(prefix), path
        path = path[len(prefix):]
        if path.startswith('workflows/build.yml/runs?'):
            assert 'head_sha=' + SHA in path
            return json.dumps(dict(workflow_runs=self.runs)).encode()
        kind, number, rest = path.split('/', 2)
        if kind == 'runs' and rest.startswith('artifacts'):
            held = self.artifacts[int(number)]
            return json.dumps(dict(total_count=len(held), artifacts=held)).encode()
        assert (kind, rest) == ('artifacts', 'zip'), path
        return self.downloads[int(number)]


class PromotionTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        (self.root / 'lab/asterisk').mkdir(parents=True)
        (self.root / 'lab/asterisk/modem_dce.py').write_text(f'VERSION = "{VERSION}"\n')
        self.github = GitHub()

    def promote(self, tag='v' + VERSION):
        return gate.promote(self.github, REPO, tag, SHA, self.root)

    def refused(self, reason, **kw):
        with self.assertRaisesRegex(ValueError, reason):
            self.promote(**kw)

    def test_a_complete_run_is_accepted_with_its_hashes(self):
        self.github.add_run()
        release, passed_over = self.promote()
        self.assertEqual((release['version'], release['source_revision'], passed_over), (VERSION, SHA, []))
        self.assertEqual(sorted(gate.published(release['runs'][0])), [
            'el-modem-1.2.3-linux-arm64.zip', 'el-modem-1.2.3-linux-x86_64.zip', 'el-modem-1.2.3-macos-arm64.zip',
            'el-modem-1.2.3-macos-x86_64.zip', 'el-modem-1.2.3-windows-x86_64-setup.exe', 'el-modem-1.2.3-windows-x86_64.zip'])

    def test_a_green_run_that_kept_nothing_is_refused(self):
        self.github.add_run(receipts=[])                    # dispatched without a recipient: every job passed
        self.refused('kept no encrypted candidate')

    def test_no_run_at_all_is_refused(self):
        self.refused('no run built and kept')

    def test_every_target_is_needed(self):
        for missing in gate.TARGETS:
            self.github = GitHub()
            self.github.add_run(receipts=[receipt(t) for t in gate.TARGETS if t != missing])
            self.refused(missing + ': the run kept no encrypted candidate')

    def test_only_a_successful_dispatch_of_this_commit_and_workflow_counts(self):
        for change, reason in ((dict(event='push'), 'event is push'),
                               (dict(event='pull_request'), 'event is pull_request'),
                               (dict(conclusion='failure'), 'conclusion is failure'),
                               (dict(conclusion=None), 'conclusion is None'),
                               (dict(head_sha='b' * 40), 'head_sha is b'),
                               (dict(path='.github/workflows/other.yml'), 'path is'),
                               (dict(head_repository=dict(full_name='fork/modem')), 'another repository')):
            self.github = GitHub()
            self.github.add_run(**change)
            self.refused(reason)

    def test_a_receipt_for_something_else_is_refused(self):
        first, rest = gate.TARGETS[0], [receipt(t) for t in gate.TARGETS[1:]]
        short = receipt(first)
        short['files'].popitem()
        unhashed = receipt(first)
        unhashed['manifest_sha256'] = ''
        for wrong, reason in ((dict(receipt(first), version='1.2.2'), 'has version 1.2.2'),
                              (dict(receipt(first), source_revision='b' * 40), 'has source_revision b'),
                              (dict(receipt(first), run_id=6), 'has run_id 6'),
                              (dict(receipt(first), run_attempt=2), 'has run_attempt 2'),
                              (dict(receipt(first), run_attempt=None), 'has run_attempt None'),
                              (dict(receipt(first), schema=2), 'has schema 2'),
                              (short, 'expected files'), (unhashed, 'malformed hash')):
            self.github = GitHub()
            self.github.add_run(receipts=[wrong, *rest])
            self.refused(reason)
        self.github = GitHub()                              # another target's receipt under this target's name
        self.github.add_run()
        self.github.find('candidate-receipt-macos-arm64')['name'] = 'unused'
        self.github.find('candidate-receipt-macos-x86_64')['name'] = 'candidate-receipt-macos-arm64-attempt-1'
        self.refused('macos-arm64: the receipt has target macos-x86_64')

    def test_the_upload_must_be_the_one_github_recorded(self):
        for change in (dict(digest='sha256:' + '0' * 64), dict(id=1)):
            self.github = GitHub()
            self.github.add_run()
            self.github.find('encrypted-candidate-windows-x86_64').update(change)
            self.refused('windows-x86_64: the receipt is for another upload')
        self.github = GitHub()                              # the receipt names an upload of another name
        renamed = receipt('windows-x86_64')
        self.github.add_run(receipts=[receipt(t) for t in gate.TARGETS if t != 'windows-x86_64'])
        self.github.add_receipt(7, renamed)
        entry = self.github.find('candidate-receipt-windows-x86_64')
        renamed['artifact']['name'] = 'encrypted-candidate-macos-arm64-attempt-1'
        self.github.downloads[entry['id']] = data = zipped({gate.RECEIPT_FILE: json.dumps(renamed)})
        entry['digest'] = 'sha256:' + sha(data)
        self.refused('windows-x86_64: the receipt is for another upload')

    def test_an_altered_receipt_is_refused(self):
        self.github.add_run()
        self.github.find('candidate-receipt-linux-x86_64')['digest'] = 'sha256:' + '0' * 64
        self.refused('does not match its digest')

    def test_an_expired_upload_or_receipt_is_refused(self):
        for kind in ('encrypted-candidate', 'candidate-receipt'):
            for target in gate.TARGETS:
                self.github = GitHub()
                self.github.add_run()
                self.github.find(f'{kind}-{target}')['expired'] = True
                self.refused(f'{target}: the {kind} of attempt 1 has expired')

    def test_a_partial_rerun_counts_each_targets_latest_attempt(self):
        again = receipt('linux-x86_64', build='two', attempt=2)
        for reverse in (False, True):                       # whatever order GitHub lists them in
            self.github = GitHub()
            self.github.add_run(run_attempt=2)
            self.github.add_receipt(7, again)
            self.github.find('encrypted-candidate-linux-x86_64')['expired'] = True       # attempt 1 no longer matters
            if reverse:
                self.github.artifacts[7].reverse()
            targets = self.promote()[0]['runs'][0]['targets']
            self.assertEqual(targets['linux-x86_64'], again)
            self.assertEqual({t: r['run_attempt'] for t, r in targets.items()},
                             dict.fromkeys(gate.TARGETS, 1) | {'linux-x86_64': 2})

    def test_attempts_are_compared_as_numbers(self):
        self.github.add_run(run_attempt=10)
        for attempt in (9, 10):
            self.github.add_receipt(7, receipt('linux-x86_64', build=str(attempt), attempt=attempt))
        self.assertEqual(self.promote()[0]['runs'][0]['targets']['linux-x86_64']['run_attempt'], 10)

    def test_a_later_attempt_missing_one_half_does_not_fall_back(self):
        for missing in ('encrypted-candidate', 'candidate-receipt'):
            self.github = GitHub()
            self.github.add_run(run_attempt=2)
            self.github.add_receipt(7, receipt('linux-x86_64', attempt=2))
            self.github.artifacts[7].remove(self.github.find(missing + '-linux-x86_64', 2))
            self.refused(f'attempt 2 has 0 {missing} artifacts')

    def test_two_artifacts_for_one_attempt_are_refused(self):
        for kind in ('encrypted-candidate', 'candidate-receipt'):
            self.github = GitHub()
            self.github.add_run()
            self.github.artifacts[7].append(dict(self.github.find(kind + '-macos-arm64'), id=999))
            self.refused(f'macos-arm64: attempt 1 has 2 {kind} artifacts')

    def test_an_attempt_the_run_never_had_is_refused(self):
        self.github.add_run()
        self.github.add_receipt(7, receipt('linux-x86_64', attempt=2))
        self.refused('files from attempt 2, but the run had 1')
        self.github = GitHub()
        self.github.add_run()
        del self.github.runs[0]['run_attempt']
        self.refused('run_attempt')

    def test_a_listing_cut_short_is_refused(self):
        self.github.add_run()
        real = self.github
        self.github = lambda path: (json.dumps(dict(total_count=101, artifacts=real.artifacts[7])).encode()
                                    if '/artifacts?' in path else real(path))
        self.refused('more artifacts than one page')

    def test_one_bad_run_does_not_hide_a_good_one(self):
        self.github.add_run(7)
        self.github.add_run(8, receipts=[])
        release, passed_over = self.promote()
        self.assertEqual([r['run_id'] for r in release['runs']], [7])
        self.assertEqual(len(passed_over), 1)
        self.assertIn(f'run 8: {gate.TARGETS[0]}: the run kept no encrypted candidate', passed_over[0])

    def test_a_run_listed_without_a_digest_is_passed_over(self):
        self.github.add_run(8)
        for kind in ('encrypted-candidate', 'candidate-receipt'):
            self.github.runs = self.github.runs[:1]
            self.github.add_run(9)
            entry = next(a for a in self.github.artifacts[9] if a['name'].startswith(kind))
            entry['digest'] = None                          # GitHub's API allows null here
            release, passed_over = self.promote()
            self.assertEqual([r['run_id'] for r in release['runs']], [8])
            self.assertIn('run 9: ', passed_over[0])

    def test_targets_are_never_combined_from_two_runs(self):
        self.github.add_run(7, receipts=[receipt(t, 7) for t in gate.TARGETS[:2]])
        self.github.add_run(8, receipts=[receipt(t, 8) for t in gate.TARGETS[2:]])
        self.refused('no run built and kept')

    def test_the_tag_must_name_the_source_version(self):
        self.github.add_run()
        self.refused('not the version in the source', tag='v1.2.4')
        self.refused('not a release version', tag='v1.2')
        self.refused('not a release version', tag='v1.2.3-beta')
        self.refused('not a version tag', tag='1.2.3')
        (self.root / 'lab/asterisk/modem_dce.py').write_text('VERSION = "1.3.0-rc1"\n')
        gate.check_version('1.3.0-rc1', self.root)
        with self.assertRaisesRegex(ValueError, 'not the version in the source'):
            gate.check_version('1.3.0', self.root)


class ReceiptTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def job(self, target='windows-x86_64', manifest=None):
        """What a build job holds after encrypting: (the archive, the encrypted files' folder). manifest: fields to change."""
        manifest = dict(dict(version=VERSION, target=target, source_revision=SHA, artifact_sha256=sha(b'exe')),
                        **(manifest or {}))
        folder = Path(tempfile.mkdtemp(dir=self.root))
        encrypted = folder / 'encrypted'
        encrypted.mkdir()
        for name in gate.expected_files(VERSION, target):
            plain = zipped({f'el-modem-{VERSION}-{target}/MANIFEST.json': json.dumps(manifest)}) \
                if name.endswith('.zip') else b'plain ' + name.encode()
            (folder / name).write_bytes(plain)
            (encrypted / (name + '.age')).write_bytes(b'encrypted ' + name.encode())
            (encrypted / (name + '.age.json')).write_text(json.dumps(dict(
                plaintext_sha256=sha(plain), ciphertext_sha256=sha(b'encrypted ' + name.encode()))))
        return folder / f'el-modem-{VERSION}-{target}.zip', encrypted

    def record(self, job, target='windows-x86_64', artifact_digest='f' * 64, version=VERSION):
        return gate.record(*job, version, target, SHA, 7, 2, 11, artifact_digest)

    def test_each_target_records_all_its_files(self):
        for target, count in (('linux-arm64', 2), ('linux-x86_64', 2), ('macos-arm64', 1), ('macos-x86_64', 1), ('windows-x86_64', 2)):
            job = self.job(target)
            made = self.record(job, target)
            self.assertEqual(len(made['files']), count)
            self.assertEqual(made['files'][job[0].name]['sha256'], gate.digest(job[0]))
            with zipfile.ZipFile(job[0]) as bundle:
                self.assertEqual(made['manifest_sha256'], sha(bundle.read(bundle.namelist()[0])))
            self.assertEqual((made['run_id'], made['run_attempt']), (7, 2))
            self.assertEqual(made['artifact'], dict(id=11, name=f'encrypted-candidate-{target}-attempt-2', sha256='f' * 64))

    def test_a_missing_or_extra_encrypted_file_is_refused(self):
        archive, encrypted = self.job()
        (encrypted / f'el-modem-{VERSION}-windows-x86_64-setup.exe.age').unlink()
        with self.assertRaisesRegex(ValueError, 'differ from the expected set'):
            self.record((archive, encrypted))
        archive, encrypted = self.job()
        (encrypted / 'plain.zip').write_bytes(b'')
        with self.assertRaisesRegex(ValueError, 'differ from the expected set'):
            self.record((archive, encrypted))

    def test_files_changed_after_encryption_are_refused(self):
        archive, encrypted = self.job()
        archive.write_bytes(b'another archive')
        with self.assertRaisesRegex(ValueError, 'not the one that was encrypted'):
            self.record((archive, encrypted))
        archive, encrypted = self.job()
        next(encrypted.glob('*.zip.age')).write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'changed after encryption'):
            self.record((archive, encrypted))

    def test_the_manifest_inside_must_agree(self):
        for field, value in (('version', '1.2.2'), ('target', 'macos-arm64'), ('source_revision', 'b' * 40)):
            with self.assertRaisesRegex(ValueError, 'another ' + field):
                self.record(self.job(manifest={field: value}))

    def test_an_upload_without_a_digest_is_refused(self):
        with self.assertRaisesRegex(ValueError, 'malformed hash'):
            self.record(self.job(), artifact_digest='')
        self.assertEqual(self.record(self.job(), artifact_digest='sha256:' + 'f' * 64)['artifact']['sha256'], 'f' * 64)


class PublishedFilesTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.release = dict(runs=[dict(run_id=n, targets={t: receipt(t, n, build=build) for t in gate.TARGETS})
                                  for n, build in ((8, 'two'), (7, 'one'))])

    def fill(self, build, targets=gate.TARGETS):
        for target in targets:
            for name in gate.expected_files(VERSION, target):
                (self.folder / name).write_bytes((build + name).encode())
        for name in self.folder.glob('*-rpm-sources.tar'):
            name.unlink()

    def test_the_files_of_either_accepted_run_pass(self):
        for build, run in (('one', 7), ('two', 8)):
            self.fill(build)
            self.assertEqual(gate.check_files(self.release, self.folder), (run, []))

    def test_files_from_two_runs_are_refused(self):
        self.fill('one')
        self.fill('two', ['windows-x86_64'])
        with self.assertRaisesRegex(ValueError, 'not the files one accepted run built'):
            gate.check_files(self.release, self.folder)

    def test_a_missing_file_is_refused_and_an_extra_one_is_named(self):
        self.fill('one')
        (self.folder / 'SHA256SUMS').write_text('')
        self.assertEqual(gate.check_files(self.release, self.folder), (7, ['SHA256SUMS']))
        (self.folder / f'el-modem-{VERSION}-macos-arm64.zip').unlink()
        with self.assertRaisesRegex(ValueError, 'macos-arm64.zip'):
            gate.check_files(self.release, self.folder)


if __name__ == '__main__':
    unittest.main()
