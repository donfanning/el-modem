import tempfile
import unittest
import zipfile
from pathlib import Path
from audit_windows_install import audit


class WindowsInstallAuditTests(unittest.TestCase):
    def test_exact_install_and_uninstaller_exceptions(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);installed=root/'installed';installed.mkdir()
            archive=root/'package.zip'
            with zipfile.ZipFile(archive,'w') as data:
                data.writestr('modem/el-modem.exe',b'exe')
                data.writestr('modem/packaging/serial/COPYING',b'license')
            (installed/'el-modem.exe').write_bytes(b'exe')
            (installed/'packaging/serial').mkdir(parents=True)
            (installed/'packaging/serial/COPYING').write_bytes(b'license')
            for name in ('unins000.exe','unins000.dat'):(installed/name).write_bytes(b'generated')
            self.assertTrue(audit(archive,installed)['valid'])
            (installed/'packaging/serial/COPYING').unlink()
            self.assertEqual(audit(archive,installed)['missing'],['packaging/serial/copying'])
            (installed/'el-modem.exe').write_bytes(b'wrong')
            self.assertEqual(audit(archive,installed)['changed'],['el-modem.exe'])
            (installed/'driver').mkdir();(installed/'driver/runner.log').write_bytes(b'private')
            self.assertEqual(audit(archive,installed)['extra'],['driver/runner.log'])

    def test_directory_source_is_installed_file_for_file(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);installed=root/'installed';bundle=root/'bundle'
            for base in (installed,bundle):
                (base/'driver').mkdir(parents=True)
                (base/'driver/VirtualSerial2um.dll').write_bytes(b'dll')
                (base/'SHA256SUMS').write_bytes(b'sums')
            (installed/'unins000.exe').write_bytes(b'generated')
            self.assertTrue(audit(bundle,installed)['valid'])
            (installed/'driver/wudf.cat').write_bytes(b'catalog')
            self.assertEqual(audit(bundle,installed)['extra'],['driver/wudf.cat'])
            (installed/'driver/wudf.cat').unlink();(installed/'driver/VirtualSerial2um.dll').write_bytes(b'other')
            self.assertEqual(audit(bundle,installed)['changed'],['driver/virtualserial2um.dll'])

    def test_unsafe_or_duplicate_package_paths_fail(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);archive=root/'package.zip'
            for names in (('modem/../bad',),('modem/APP','modem/app'),('one/app','two/app')):
                with zipfile.ZipFile(archive,'w') as data:
                    for name in names:data.writestr(name,b'file')
                with self.assertRaises(ValueError):audit(archive,root)


if __name__=='__main__':unittest.main()
