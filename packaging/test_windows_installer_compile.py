"""Compile both Windows installers from stand-in payloads, without installing anything."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT=Path(__file__).parent
BUNDLE=('driver/virtualserial2um.inf','driver/VirtualSerial2um.dll','elmodem-drvinst.exe','LICENSE-driver-MS-PL.txt',
        'LICENSE-elmodem-drvinst-AGPL-3.0.txt','PROTOCOL.md','README.md','SHA256SUMS')


def expand(compiler,iss,defines,folder,name):
    """Compile iss and return the preprocessed script's Source: lines."""
    expanded=folder/(name+'.expanded.iss');script=folder/(name+'.iss')
    script.write_text(iss.read_text()+'\n#expr SaveToFile("'+str(expanded)+'")\n')
    result=subprocess.run([compiler,'/Q','/DOutputDir='+str(folder/name),*defines,str(script)],
                          capture_output=True,text=True,timeout=120)
    if result.returncode:raise AssertionError(result.stdout+result.stderr)
    text=expanded.read_text(encoding='utf-8-sig')
    return text,[line for line in text.splitlines() if line.startswith('Source:')]


@unittest.skipUnless(os.name=='nt','Inno compiler runs on Windows')
class InstallerCompileTests(unittest.TestCase):
    def setUp(self):
        self.compiler=shutil.which('ISCC.exe') or r'C:\Program Files (x86)\Inno Setup 6\ISCC.exe'
        self.assertTrue(Path(self.compiler).is_file(),'Install Inno Setup before this gate')

    def test_el_modem_installer_carries_no_driver(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);package=root/'package'
            for name in ('el-modem.exe','LICENSE','NOTICE','CREDITS.md','README.txt','MANIFEST.json',
                         'docs/readme.txt','third-party/notice.txt','packaging/serial/COPYING'):
                p=package/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b'test payload')
            text,sources=expand(self.compiler,ROOT/'windows'/'el-modem.iss',
                                ['/DSourceDir='+str(package),'/DAppVersion=0.1.0'],root,'el-modem')
            self.assertFalse([line for line in sources if '\\driver' in line])
            self.assertIn('Type: filesandordirs; Name: "{app}\\driver"',text)
            self.assertIn('RemoveRc1Driver',text)

    def test_driver_installer_takes_exactly_the_bundle(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);bundle=root/'bundle'
            for name in BUNDLE+('MUST-NOT-SHIP.pfx','driver/wudf.cat','runner.log'):
                p=bundle/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b'test only')
            text,sources=expand(self.compiler,ROOT/'windows-driver'/'el-modem-driver.iss',
                                ['/DBundleDir='+str(bundle),'/DAppVersion=0.1.0'],root,'driver')
            self.assertEqual(len(sources),len(BUNDLE))
            for name in BUNDLE:
                self.assertTrue(any(name.replace('/','\\')+'"' in line for line in sources),name)
            self.assertTrue(all('*' not in line for line in sources))
            for name in ('MUST-NOT-SHIP','wudf.cat','runner.log'):self.assertNotIn(name,'\n'.join(sources))
            self.assertTrue((root/'driver'/'el-modem-driver-0.1.0-windows-x86_64-setup.exe').is_file())


if __name__=='__main__':unittest.main()
