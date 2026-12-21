"""RPM notice fallback and source RPM checks, with rpm/gpg/dnf replaced by fakes (no network, no rpm)."""
from pathlib import Path
import json
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fetch_rpm_sources as fetch
import inventory_portable as inv


def completed(stdout='', returncode=0):
    return subprocess.CompletedProcess([], returncode, stdout, '')


class FakeRpmDb:
    """rpm -qL/-qd/-q --qf %{SOURCERPM} answers from a dict {package: (source rpm, {option: [paths]})}."""
    def __init__(self, packages):
        self.packages = packages

    def __call__(self, cmd, **_kw):
        package = cmd[-1]
        if package not in self.packages:
            return completed('package not installed', 1)
        source, files = self.packages[package]
        if cmd[1] == '-q':
            return completed(source)
        return completed('\n'.join(str(f) for f in files.get(cmd[1], [])))


class NoticeFallback(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def files(self, package, *names):
        out = []
        for name in names:
            path = self.root / package / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(name)
            out.append(path)
        return out

    def test_own_license_files_come_first(self):
        db = FakeRpmDb({'zlib': ('zlib-1.2.11-25.el8.src.rpm', {'-qL': self.files('zlib', 'README')})})
        with patch.object(inv.subprocess, 'run', db):
            files, provider, reason = inv.rpm_license_files('zlib', 'zlib-1.2.11-25.el8.src.rpm')
        self.assertEqual((provider, reason, [f.name for f in files]), ('zlib', 'own %license files', ['README']))

    def test_reviewed_sibling_with_required_files(self):
        gcc = 'gcc-8.5.0-31.el8_10.alma.1.src.rpm'
        db = FakeRpmDb({'libstdc++': (gcc, {}),
                        'aa-docs': (gcc, {'-qL': self.files('aa-docs', 'COPYING')}),
                        'libgcc': (gcc, {'-qL': self.files('libgcc', 'COPYING', 'COPYING3', 'COPYING.RUNTIME')})})
        with patch.object(inv.subprocess, 'run', db):
            files, provider, reason = inv.rpm_license_files('libstdc++', gcc)
        self.assertEqual(provider, 'libgcc')                       # not aa-docs, though it sorts first
        self.assertIn('COPYING.RUNTIME', {f.name for f in files})
        self.assertIn('reviewed same-source sibling libgcc', reason)

    def test_an_unreviewed_package_without_its_own_licence_stays_a_gap(self):
        source = 'foo-1-1.el8.src.rpm'
        db = FakeRpmDb({'foo-libs': (source, {}), 'foo-docs': (source, {'-qL': self.files('foo-docs', 'COPYING')})})
        with patch.object(inv.subprocess, 'run', db):
            self.assertEqual(inv.rpm_license_files('foo-libs', source)[:2], ([], None))

    def test_a_sibling_from_another_build_or_missing_the_runtime_exception_is_refused(self):
        db = FakeRpmDb({'libgomp': ('gcc-8.5.0-31.el8.src.rpm', {}),
                        'libgcc': ('gcc-8.5.0-30.el8.src.rpm', {'-qL': self.files('a', 'COPYING3', 'COPYING.RUNTIME')})})
        with patch.object(inv.subprocess, 'run', db):
            self.assertIn('not installed from', inv.rpm_license_files('libgomp', 'gcc-8.5.0-31.el8.src.rpm')[2])
        db = FakeRpmDb({'libgomp': ('gcc-8.5.0-31.el8.src.rpm', {}),
                        'libgcc': ('gcc-8.5.0-31.el8.src.rpm', {'-qL': self.files('b', 'COPYING3')})})
        with patch.object(inv.subprocess, 'run', db):
            self.assertIn('lacks COPYING.RUNTIME', inv.rpm_license_files('libgomp', 'gcc-8.5.0-31.el8.src.rpm')[2])


class SourceRpmChecks(unittest.TestCase):
    def test_names(self):
        self.assertEqual(fetch.parse('gcc-8.5.0-31.el8_10.alma.1.src.rpm'), ('gcc', '8.5.0', '31.el8_10.alma.1'))
        self.assertEqual(fetch.parse('libstdc++-x-1-2.src.rpm'), ('libstdc++-x', '1', '2'))
        for bad in ('../zlib-1-2.src.rpm', 'a/zlib-1-2.src.rpm', 'zlib-1-2.x86_64.rpm', 'zlib.src.rpm', None,
                    '-1-2.src.rpm', 'zlib-1-2.src.rpm\n'):
            with self.assertRaises(ValueError, msg=repr(bad)):
                fetch.parse(bad)

    def test_inventory_version_must_match_the_source_rpm(self):
        good = dict(format='rpm', version_and_source='1.2.11-25.el8 zlib 1.2.11-25.el8', source_rpm='zlib-1.2.11-25.el8.src.rpm')
        self.assertEqual(fetch.needed(dict(system_packages={'zlib': good})),
                         {'zlib-1.2.11-25.el8.src.rpm': ('zlib', '1.2.11', '25.el8')})
        bad = dict(good, version_and_source='1.2.11-25.el8 zlib 1.2.11-26.el8')
        with self.assertRaisesRegex(ValueError, 'does not match'):
            fetch.needed(dict(system_packages={'zlib': bad}))

    def run_main(self, header, key_ids=('c21ad6ea',), fingerprints=tuple(fetch.PINNED)):
        temp = Path(tempfile.mkdtemp())
        inventory = temp / 'inventory.json'
        inventory.write_text(json.dumps(dict(artifact_sha256='e' * 64, system_packages={'zlib': dict(
            format='rpm', version_and_source='1.2.11-25.el8 zlib 1.2.11-25.el8', source_rpm='zlib-1.2.11-25.el8.src.rpm')})))
        out = temp / 'out'
        out.mkdir()
        (out / 'zlib-1.2.11-25.el8.src.rpm').write_bytes(b'cached')
        signature = ''.join(f'    V4 RSA/SHA256 Signature, key ID {k}: OK\n' for k in key_ids)

        def run(cmd, **_kw):
            if cmd[0] == 'gpg':
                return completed(''.join(f'fpr:::::::::{f}:\n' for f in fingerprints))
            if cmd[:2] == ['rpm', '-qp']:
                return completed(header)
            if '-Kv' in cmd:
                return completed(f'{cmd[-1]}:\n{signature}    Header SHA256 digest: OK\n')
            return completed()
        with patch.object(fetch.subprocess, 'run', run):
            fetch.main([str(inventory), str(out), '--revision', 'a' * 40])
        return json.loads((out / 'VERIFIED.json').read_text())

    def test_a_checked_source_rpm_is_recorded_with_its_binding(self):
        verified = self.run_main('zlib|1.2.11|25.el8|1')
        self.assertEqual(verified['binding']['executable_sha256'], 'e' * 64)
        self.assertIn('E53CF5EF91CEB0AD1812ECB851D6647EC21AD6EA', verified['sources']['zlib-1.2.11-25.el8.src.rpm']['verification'])

    def test_wrong_package_binary_package_unpinned_key_or_foreign_signer_is_refused(self):
        for header in ('zlib-ng|1.2.11|25.el8|1', 'zlib|1.2.11|26.el8|1', 'zlib|1.2.11|25.el8|0'):
            with self.assertRaises(SystemExit, msg=header):
                self.run_main(header)
        with self.assertRaises(SystemExit):
            self.run_main('zlib|1.2.11|25.el8|1', fingerprints=('0' * 40,))
        with self.assertRaises(SystemExit):
            self.run_main('zlib|1.2.11|25.el8|1', key_ids=('deadbeef',))
        with self.assertRaises(ValueError):
            self.run_main('zlib|1.2.11|25.el8|1', key_ids=())


if __name__ == '__main__':
    unittest.main()
