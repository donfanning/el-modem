"""The source pack tool refuses gaps and mismatches; no network."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import build_source_pack as tool
except ImportError:                                         # tomllib: Python 3.11+
    tool = None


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


if __name__ == '__main__':
    unittest.main()
