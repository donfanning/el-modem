import unittest
from inventory_portable import is_native, is_notice, parse_source_rpm, project_license_notice
from pathlib import Path
from tempfile import TemporaryDirectory


class Classify(unittest.TestCase):
    def test_component_notices_include_plural_names(self):
        for name in ('LICENSES.third-party', 'LICENSE.thirdparty', 'LICENSE.txt',
                     'package.dist-info/NOTICES', 'COPYING', 'COPYRIGHTS'):
            self.assertTrue(is_notice(name),name)
        for name in ('licensed_module.py', 'notices_api.py', 'licensee.txt'):
            self.assertFalse(is_notice(name),name)

    def test_magic(self):
        self.assertTrue(is_native('a.dll', b'MZ\x90\x00'))
        self.assertTrue(is_native('libx', b'\x7fELF\x02'))
        self.assertTrue(is_native('Python', b'\xcf\xfa\xed\xfe....'))
        self.assertTrue(is_native('fat', b'\xca\xfe\xba\xbe....'))

    def test_data_files_are_not_native(self):
        for name, data in (('textual\\tree-sitter\\highlights\\bash.scm', b'(comment)'),
                           ('base_library.zip', b'PK\x03\x04'), ('el-modem-build.json', b'{"a":1}'),
                           ('textual-0.89.1.dist-info\\LICENSE', b'MIT'), ('', b'')):
            self.assertFalse(is_native(name, data))

    def test_project_extension_uses_repository_agpl_notice(self):
        with TemporaryDirectory() as temp:
            root=Path(temp)
            license_file=root/'LICENSE'
            license_file.write_text('AGPL text')
            self.assertEqual(project_license_notice('el-modem-iax', 'AGPL-3.0-or-later', root),
                             license_file)
            self.assertIsNone(project_license_notice('other', 'AGPL-3.0-or-later', root))
            self.assertIsNone(project_license_notice('el-modem-iax', 'MIT', root))
            license_file.unlink()
            self.assertIsNone(project_license_notice('el-modem-iax', 'AGPL-3.0-or-later', root))


    def test_source_rpm_names(self):
        self.assertEqual(parse_source_rpm('bzip2-1.0.6-26.el8.src.rpm'), ('bzip2', '1.0.6-26.el8'))
        self.assertEqual(parse_source_rpm('python3.11-3.11.13-2.el8_10.src.rpm'), ('python3.11', '3.11.13-2.el8_10'))
        self.assertEqual(parse_source_rpm('util-linux-2.32.1-46.el8.src.rpm'), ('util-linux', '2.32.1-46.el8'))
        for name in ('(none)', 'bzip2-1.0.6-26.el8.x86_64.rpm', 'bzip2.src.rpm', '-1-2.src.rpm'):
            self.assertIsNone(parse_source_rpm(name), name)


if __name__ == '__main__':
    unittest.main()
