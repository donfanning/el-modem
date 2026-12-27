"""The source pack tool refuses gaps and mismatches; no network."""
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import build_source_pack as tool
except ImportError:                                         # tomllib: Python 3.11+
    tool = None
import verify_binary_sources


def inventory(native='a'):
    return dict(python='3.11.18 (main)', python_distributions=[dict(name='Pygments', version='2.21.0'),
                                                               dict(name='el-modem-iax', version='0.1.0')],
                system_packages={'zlib1g:amd64': dict(version_and_source='1:1.3-2 zlib 1:1.3-2')},
                native_libraries=[dict(name='numpy.libs\\openblas.dll', sha256=native), dict(name='libz.so.1', sha256=native)])


def release(native='a', pins='pyinstaller==6.16.0\npyinstaller-hooks-contrib==2026.10\nmaturin==1.9.4\n'):
    rust = dict(packages=[dict(name='iax2', version='0.2.2')])
    return {t: (inventory(native), rust, pins, {}) for t in tool.ALL}


@unittest.skipIf(tool is None, 'needs Python 3.11+')
class SourcePackTests(unittest.TestCase):
    def test_every_inventoried_component_is_needed_except_our_own_extension(self):
        need = tool.needed(release())
        self.assertEqual(sorted(need), [
            ('cpython', 'cpython', '3.11.18'), ('crate', 'iax2', '0.2.2'), ('pypi', 'maturin', '1.9.4'),
            ('pypi', 'pygments', '2.21.0'), ('pypi', 'pyinstaller', '6.16.0'),
            ('pypi', 'pyinstaller-hooks-contrib', '2026.10'), ('ubuntu', 'zlib', '1:1.3-2')])
        self.assertTrue(all(len(t) == 4 for t in need.values()))

    def test_rpm_system_packages_need_their_source_rpm(self):
        rel = release()
        for target in tool.ALL:
            rel[target][0]['system_packages'] = {'bzip2-libs': dict(
                format='rpm', version_and_source='1.0.6-26.el8 bzip2 1.0.6-26.el8', source_rpm='bzip2-1.0.6-26.el8.src.rpm')}
        need = tool.needed(rel)
        self.assertIn(('rpm', 'bzip2', '1.0.6-26.el8'), need)
        self.assertNotIn(('ubuntu', 'bzip2', '1.0.6-26.el8'), need)

    def test_a_source_rpm_must_be_signature_checked_and_unchanged(self):
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            (temp / 'prev').mkdir()
            (temp / 'prev' / 'source-status.json').write_text('{"sources": []}')
            (temp / 'rpms').mkdir()
            data = b'source rpm bytes'
            (temp / 'rpms' / 'bzip2-1.0.6-26.el8.src.rpm').write_bytes(data)
            good = dict(executable_sha256='e' * 64, revision='a' * 40, inventory_sha256='c' * 64,
                        archive='el-modem-1.0.0-linux-x86_64.zip', archive_sha256='f' * 64)
            sources = {'bzip2-1.0.6-26.el8.src.rpm': dict(
                sha256=hashlib.sha256(data).hexdigest(), verification='rpm -K OK', url=None)}

            def bound(**change):
                binding = {k: v for k, v in dict(good, **change).items() if v is not None}
                (temp / 'rpms' / 'VERIFIED.json').write_text(json.dumps(dict(binding=binding, sources=sources)))
                return temp / 'rpms'
            manifest = dict(artifact_sha256='e' * 64, source_revision='a' * 40,
                            files={'third-party/inventory.json': dict(sha256='c' * 64)})
            linux = {t: ({}, None, '', manifest) for t in tool.ALL}
            sums = {'el-modem-1.0.0-linux-x86_64.zip': 'f' * 64, 'el-modem-1.0.0-windows-x86_64.zip': 'b' * 64}
            for change, error in ((dict(executable_sha256='0' * 64), 'different Linux executable'),
                                  (dict(revision='0' * 40), 'different revision'),
                                  (dict(revision=None), 'different revision'),
                                  (dict(archive='el-modem-1.0.0-windows-x86_64.zip', archive_sha256='b' * 64), 'Linux archive'),
                                  (dict(archive=None, archive_sha256=None), 'Linux archive'),
                                  (dict(archive_sha256='0' * 64), 'Linux archive'),
                                  (dict(inventory_sha256='0' * 64), 'different inventory'),
                                  (dict(inventory_sha256=None), 'different inventory')):
                with self.assertRaisesRegex(ValueError, error, msg=str(change)):
                    tool.read_rpm_sources(bound(**change), linux, sums)
            verified = tool.read_rpm_sources(bound(), linux, sums)
            pack = tool.Pack(temp / 'out', temp / 'prev')
            with self.assertRaisesRegex(ValueError, 'signature-checked'):
                tool.add_rpm(pack, 'zlib', '1.2.11-25.el8', {'linux-x86_64'}, verified)
            tool.add_rpm(pack, 'bzip2', '1.0.6-26.el8', {'linux-x86_64'}, verified)
            self.assertEqual(pack.records[0]['status'], 'SIGNATURE_VERIFIED')
            self.assertEqual((temp / 'out' / 'rpm' / 'bzip2-1.0.6-26.el8.src.rpm').read_bytes(), data)
            (temp / 'rpms' / 'bzip2-1.0.6-26.el8.src.rpm').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'changed after'):
                tool.add_rpm(tool.Pack(temp / 'out2', temp / 'prev'), 'bzip2', '1.0.6-26.el8', {'linux-x86_64'}, verified)

    def test_a_pack_file_is_written_once(self):
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            (temp / 'prev').mkdir()
            (temp / 'prev' / 'source-status.json').write_text('{"sources": []}')
            pack = tool.Pack(temp / 'out', temp / 'prev')
            pack.write('upstream/a.tar.gz', b'one', package='a', version='1')
            with self.assertRaisesRegex(ValueError, 'written twice'):
                pack.write('upstream/a.tar.gz', b'two', package='a', version='1')

    def test_an_unpinned_build_tool_is_an_error(self):
        with self.assertRaisesRegex(ValueError, 'maturin'):
            tool.needed(release(pins='pyinstaller==6.16.0\npyinstaller-hooks-contrib==2026.10\n'))

    def test_carried_sources_need_identical_numerical_libraries(self):
        tool.check_numeric_unchanged(release('a'), release('a'))
        with self.assertRaisesRegex(ValueError, 'numerical libraries changed'):
            tool.check_numeric_unchanged(release('a'), release('b'))

    def test_a_damaged_previous_archive_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = Path(tmp) / 'old'
            (old / 'upstream').mkdir(parents=True)
            (old / 'upstream/x.tar.gz').write_bytes(b'good')
            (old / 'source-status.json').write_text(json.dumps(dict(sources=[
                dict(file='upstream/x.tar.gz', package='x', sha256=hashlib.sha256(b'good').hexdigest())])))
            pack = tool.Pack(Path(tmp) / 'new', old)
            self.assertTrue(pack.reuse('upstream/x.tar.gz', ['linux-x86_64']))
            self.assertFalse(pack.reuse('upstream/y.tar.gz', []))
            (old / 'upstream/x.tar.gz').write_bytes(b'bad')
            with self.assertRaisesRegex(ValueError, 'damaged'):
                pack.reuse('upstream/x.tar.gz', [])

    def test_license_names(self):
        for name in ('LICENSE', 'LICENSE-MIT', 'COPYING.LESSER', 'LICENSES.third-party', 'COPYRIGHT', 'Notice.txt'):
            self.assertTrue(tool.NOTICE.match(name), name)
        for name in ('license_check.py', 'README.md'):
            self.assertFalse(tool.NOTICE.match(name) and Path(name).suffix in tool.TEXT, name)


@unittest.skipIf(tool is None, 'needs Python 3.11+')
class DriverBaselineTests(unittest.TestCase):
    """The Microsoft sample the Windows driver is built from, new or carried over from the previous pack."""
    REVISION = 'c' * 40
    FILE = 'upstream/windows-driver-samples/VirtualSerial2-cccccccc.tar.gz'
    FOLDER = 'Windows-driver-samples-cccccccc/'
    UPSTREAM = {'serial/VirtualSerial2/driver.c': b'\xef\xbb\xbfint main;\r\n',
                'serial/VirtualSerial2/driver.inx': '[Version]\r\n'.encode('utf-16'),
                'LICENSE': b'MS-PL\n'}

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.temp = Path(folder.name)
        self.upstream = dict(self.UPSTREAM)
        prefix = f'https://raw.githubusercontent.com/microsoft/Windows-driver-samples/{self.REVISION}/'
        fetch = patch.object(tool, 'fetch', lambda url: self.upstream[url.removeprefix(prefix)])
        fetch.start()
        self.addCleanup(fetch.stop)
        self.tagged = {'packaging/windows-driver/source-manifest.json': json.dumps(dict(
            revision=self.REVISION, subdirectory='serial/VirtualSerial2', upstream_files={
                'driver.c': hashlib.sha256(b'int main;\n').hexdigest(),
                'driver.inx': hashlib.sha256(b'[Version]\n').hexdigest()})).encode()}

    def previous(self, name, archives=None):
        """A previous pack that holds these archives, with matching checksums in its status file."""
        folder = self.temp / name
        records = []
        for file, data in (archives or {}).items():
            (folder / file).parent.mkdir(parents=True)
            (folder / file).write_bytes(data)
            records.append(dict(file=file, package='windows-driver-samples', version=self.REVISION, size=len(data),
                                sha256=hashlib.sha256(data).hexdigest(), targets=['windows-driver'], status='CHECKSUM_VERIFIED'))
        folder.mkdir(exist_ok=True)
        (folder / 'source-status.json').write_text(json.dumps(dict(sources=records)))
        return folder

    def build(self, out, previous):
        """As main(): carry the previous pack's upstream archives over, then add the baseline."""
        pack = tool.Pack(self.temp / out, previous)
        for name, record in pack.old.items():
            pack.reuse(name, record['targets'])
        tool.add_driver_baseline(pack, self.tagged)
        return pack

    def archive(self, members, mtime):
        """An archive with the same layout as the tool's, but other timestamps, so other bytes."""
        buffer = io.BytesIO()
        with gzip.GzipFile(fileobj=buffer, mode='wb', mtime=mtime) as packed, tarfile.open(fileobj=packed, mode='w') as bundle:
            for name, data in members.items():
                info = tarfile.TarInfo(self.FOLDER + name)
                info.size, info.mtime = len(data), mtime
                bundle.addfile(info, io.BytesIO(data))
        return buffer.getvalue()

    def test_a_new_archive_is_reproducible(self):
        empty = self.previous('previous')
        built = [self.build(name, empty).out / self.FILE for name in ('one', 'two')]
        data = built[0].read_bytes()
        self.assertEqual(data, built[1].read_bytes())
        self.assertEqual(data[4:8], bytes(4))                              # no build time in the gzip header
        with tarfile.open(built[0]) as bundle:
            self.assertEqual({m.name: bundle.extractfile(m).read() for m in bundle},
                             {self.FOLDER + name: text for name, text in self.UPSTREAM.items()})

    def test_a_carried_over_archive_is_kept_as_it_was(self):
        old = self.archive(self.UPSTREAM, mtime=1700000000)
        pack = self.build('out', self.previous('previous', {self.FILE: old}))
        self.assertNotEqual((self.build('fresh', self.previous('empty')).out / self.FILE).read_bytes(), old)
        self.assertEqual((pack.out / self.FILE).read_bytes(), old)
        self.assertEqual([r['file'] for r in pack.records], [self.FILE])
        (pack.out / 'source-status.json').write_text(json.dumps(dict(errors=[], sources=pack.records)))
        self.assertEqual(verify_binary_sources.verify(pack.out)['archives_verified'], 1)

    def test_a_carried_over_archive_with_other_contents_is_refused(self):
        changed = {**self.UPSTREAM, 'LICENSE': b'another licence\n'}      # the pack's own checksum still matches it
        missing = {name: data for name, data in self.UPSTREAM.items() if name != 'LICENSE'}
        extra = {**self.UPSTREAM, 'serial/VirtualSerial2/other.c': b''}
        for number, members in enumerate((changed, missing, extra)):
            previous = self.previous(f'previous{number}', {self.FILE: self.archive(members, mtime=0)})
            with self.assertRaisesRegex(ValueError, 'driver baseline differs'):
                self.build(f'out{number}', previous)

    def test_upstream_files_must_match_the_pinned_manifest(self):
        self.upstream['serial/VirtualSerial2/driver.c'] = b'int changed;\n'
        with self.assertRaisesRegex(ValueError, 'differs from the pinned manifest: serial/VirtualSerial2/driver.c'):
            self.build('out', self.previous('previous'))


if __name__ == '__main__':
    unittest.main()
