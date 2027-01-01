"""Every module that is loaded before a call has to be in the packaged program."""
import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def packaged_modules():
    """The names el_modem.spec puts into the program: its own search, run as it stands there."""
    text = (ROOT / 'packaging' / 'el_modem.spec').read_text(encoding='utf-8')
    names = dict(ast=ast, root=ROOT, source=ROOT / 'lab' / 'asterisk')
    exec(text[text.index('modules = {'):text.index('manifest_directory = ')], names)
    return names['reachable'], names['modules']


def preloaded_modules():
    tree = ast.parse((ROOT / 'lab' / 'asterisk' / 'modem_dce.py').read_text(encoding='utf-8'))
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'preimport_v34_modules')
    loop = next(n for n in function.body if isinstance(n, ast.For))
    return ast.literal_eval(loop.iter)


class PreloadTests(unittest.TestCase):
    def test_what_is_loaded_before_a_call_is_packaged(self):
        packaged, ours = packaged_modules()
        names = preloaded_modules()
        self.assertGreater(len(names), 20)
        self.assertEqual([n for n in names if n in ours and n not in packaged], [])


if __name__ == '__main__':
    unittest.main()
