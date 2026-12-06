"""Focused safety and reconciliation tests for the Asterisk adapter."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import json

import modem_provision
from modem_provision import (AsteriskPjsipAdapter, DIALPLAN_INCLUDE, INCLUDE_NAME, POOL, QUEUE_INCLUDE,
                             ProvisionError)
from modem_provisioning import (
    ModemSipAccount, ProvisionRequest, ProvisionTarget,
    read_saved_network_profile,
)


class AsteriskProvisioningTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='elmodem-provision-test-')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.main = self.root / 'pjsip.conf'
        self.extensions = self.root / 'extensions.conf'
        self.original_main = (
            '[udp-transport]\n'
            'type=transport\n'
            'protocol=udp\n'
            'bind=127.0.0.1:5060\n'
        ).encode()
        self.main.write_bytes(self.original_main)
        self.main.chmod(0o640)
        self.original_extensions = b'[from-modems]\n'
        self.extensions.write_bytes(self.original_extensions)
        self.adapter = AsteriskPjsipAdapter()
        self.target = ProvisionTarget('asterisk', 'pbx.example.lan:5060', {
            'host': 'pbx.example.lan', 'port': 5060,
            'context': 'from-modems', 'transport': 'udp-transport',
            'config_dir': str(self.root),
        })
        self.account = ModemSipAccount(
            modem_id='modem-1', username='modemuser',
            password='test-password-value',
            registrar='pbx.example.lan:5060',
        )
        self.request = ProvisionRequest(self.target, (self.account,))

    def plan(self):
        return self.adapter.plan(self.request)

    def test_apply_check_and_rollback_are_limited_to_owned_files(self):
        self.target.settings['pool'] = 'none'        # endpoints only: extensions.conf stays untouched
        plan = self.plan()
        self.assertNotIn(self.account.password, repr(plan))
        self.assertNotIn(self.account.password, repr(self.request))
        self.assertIn('endpoint modemuser', plan.summary[0])

        backups = self.adapter.apply(plan)
        fragment = self.root / INCLUDE_NAME
        self.assertEqual(fragment.read_text(encoding='utf-8').count(self.account.password), 1)
        self.assertEqual(fragment.stat().st_mode & 0o027, 0)
        self.assertEqual(self.extensions.read_bytes(), self.original_extensions)
        self.assertTrue(all(path.stat().st_mode & 0o777 == 0o600 for path in backups))
        self.assertTrue(self.adapter.check(plan).consistent)

        restored = self.adapter.rollback(self.target)
        self.assertCountEqual(restored, [self.main, fragment])
        self.assertEqual(self.main.read_bytes(), self.original_main)
        self.assertFalse(fragment.exists())
        self.assertEqual(self.extensions.read_bytes(), self.original_extensions)

    def test_refuses_unowned_include_and_unmarked_fragment(self):
        self.main.write_text(self.main.read_text() + f'#include {INCLUDE_NAME}\n')
        with self.assertRaisesRegex(ProvisionError, 'without El-Modem ownership markers'):
            self.plan()

        self.main.write_bytes(self.original_main)
        fragment = self.root / INCLUDE_NAME
        fragment.write_text('[handwritten]\ntype=endpoint\n')
        with self.assertRaisesRegex(ProvisionError, 'not marked as El-Modem-managed'):
            self.plan()

    def test_apply_revalidates_context_after_plan(self):
        plan = self.plan()
        self.extensions.write_text('[changed-context]\n')
        with self.assertRaisesRegex(ProvisionError, 'context .* disappeared'):
            self.adapter.apply(plan)
        self.assertFalse((self.root / INCLUDE_NAME).exists())

    def test_live_check_requires_loaded_endpoint_and_contact(self):
        plan = self.plan()
        self.adapter.apply(plan)
        bin_dir = self.root / 'bin'
        bin_dir.mkdir()
        cli = bin_dir / 'asterisk'
        cli.write_text(
            '#!/usr/bin/env python3\n'
            'import sys\n'
            'command = sys.argv[-1]\n'
            'if command.startswith("pjsip show aor"):\n'
            ' print("Contact: modemuser/sip:modemuser@127.0.0.1 1 Avail")\n'
            'else:\n'
            ' print("Endpoint: modemuser")\n'
            ' print("InAuth: elmodem_modem_1_auth/modemuser")\n'
            ' print("Aor: modemuser")\n'
            ' print("Transport: udp-transport")\n'
            ' print(" context : from-modems")\n'
            ' print(" auth : elmodem_modem_1_auth")\n'
            ' print(" aors : modemuser")\n'
        )
        cli.chmod(0o700)
        with patch.dict(os.environ, {'PATH': str(bin_dir) + os.pathsep + os.environ.get('PATH', '')}):
            report = self.adapter.check(plan, live=True)
        self.assertTrue(report.consistent, report)
        self.assertEqual(report.registrations, (
            ('modem-1', 'registered contact present (Avail)'),
        ))
        self.assertEqual(report.runtime, (('modem-1', 'runtime endpoint matches'),))

    def test_profile_loader_rejects_symlinked_instance_root(self):
        config_dir = self.root / 'user-config'
        config_dir.mkdir()
        config = config_dir / 'config.json'
        config.write_text('{}')
        instances = config_dir / 'instances'
        profile_dir = instances / 'modem-1'
        profile_dir.mkdir(parents=True)
        profile = profile_dir / 'profiles.json'
        profile.write_text('{"profiles":{"0":{"net":{"102":"user"}}}}')
        profile.chmod(0o600)
        self.assertEqual(read_saved_network_profile(config, 'modem-1'), {'102': 'user'})

        outside = self.root / 'outside'
        outside.mkdir()
        (profile_dir / 'profiles.json').unlink()
        (outside / 'modem-1').mkdir()
        (outside / 'modem-1' / 'profiles.json').write_text(
            '{"profiles":{"0":{"net":{"102":"redirected"}}}}')
        instances.rename(config_dir / 'instances-real')
        instances.symlink_to(outside, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, 'must not be symlinks'):
            read_saved_network_profile(config, 'modem-1')




class PoolTests(unittest.TestCase):
    """S6: the rotary group (inbound calls to the first free modem, in order) and its multi-file transaction."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='elmodem-pool-test-')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.files = {'pjsip.conf': '[udp-transport]\ntype=transport\nprotocol=udp\nbind=127.0.0.1:5060\n',
                      'extensions.conf': '[from-modems]\n[from-trunk]\nexten => _X.,1,NoOp()\n'}
        for name, text in self.files.items():
            (self.root / name).write_text(text)
            (self.root / name).chmod(0o640)
        self.settings = {'host': 'pbx.example.lan', 'port': 5060, 'context': 'from-modems',
                         'transport': 'udp-transport', 'config_dir': str(self.root)}
        accounts = tuple(ModemSipAccount(modem_id=f'modem-{n}', username=f'30{n}', password=f'pw-{n}-value',
                                         registrar='pbx.example.lan:5060') for n in (3, 1, 2))
        self.request = ProvisionRequest(ProvisionTarget('asterisk', 'pbx.example.lan:5060', self.settings), accounts)
        self.adapter = AsteriskPjsipAdapter()

    def snapshot(self):
        return {p.name: p.read_bytes() for p in self.root.glob('*.conf')}

    def test_hunt_walks_the_modems_in_order_and_rolls_back_all_files(self):
        before = self.snapshot()
        plan = self.adapter.plan(self.request)
        self.assertEqual(plan.artifacts[0]['pool'], 'hunt')            # no queues.conf here
        self.assertIn(f'Goto({POOL},s,1)', ' '.join(plan.summary))
        self.adapter.apply(plan)
        dialplan = (self.root / DIALPLAN_INCLUDE).read_text()
        order = [dialplan.index(f'PJSIP/30{n},20') for n in (1, 2, 3)]
        self.assertEqual(order, sorted(order), 'modem-1 first, then modem-2, then modem-3')
        self.assertIn('DEVICE_STATE(PJSIP/301)', dialplan)
        self.assertIn(f'#include {DIALPLAN_INCLUDE}', (self.root / 'extensions.conf').read_text())
        self.assertIn('[from-trunk]', (self.root / 'extensions.conf').read_text(), 'the PBX\'s own dialplan stays')
        self.assertTrue(self.adapter.check(plan).consistent)
        restored = self.adapter.rollback(self.request.target)
        self.assertEqual(len(restored), 4)
        self.assertEqual(self.snapshot(), before)

    def test_queue_when_app_queue_is_set_up(self):
        (self.root / 'queues.conf').write_text('[general]\n')
        (self.root / 'queues.conf').chmod(0o640)
        plan = self.adapter.plan(self.request)
        self.assertEqual(plan.artifacts[0]['pool'], 'queue')
        self.adapter.apply(plan)
        queue = (self.root / QUEUE_INCLUDE).read_text()
        self.assertIn('strategy=linear', queue)
        self.assertIn('ringinuse=no', queue)
        members = [line for line in queue.splitlines() if line.startswith('member')]
        self.assertEqual(members, ['member => PJSIP/301', 'member => PJSIP/302', 'member => PJSIP/303'])
        self.assertIn(f'Queue({POOL}', (self.root / DIALPLAN_INCLUDE).read_text())
        self.assertIn(f'#include {QUEUE_INCLUDE}', (self.root / 'queues.conf').read_text())
        self.assertTrue(self.adapter.check(plan).consistent)

    def test_a_pool_name_the_pbx_already_uses_is_refused(self):
        (self.root / 'extensions.conf').write_text(self.files['extensions.conf'] + f'[{POOL}]\nexten => s,1,Hangup()\n')
        with self.assertRaisesRegex(ProvisionError, 'already exists'):
            self.adapter.plan(self.request)

    def test_a_failure_part_way_puts_every_file_back(self):
        before = self.snapshot()
        plan = self.adapter.plan(self.request)
        real = modem_provision._atomic_write
        calls = []

        def flaky(path, *args, **kwargs):
            calls.append(path.name)
            if len(calls) == 3:
                raise OSError('disk full')
            return real(path, *args, **kwargs)
        with patch.object(modem_provision, '_atomic_write', side_effect=flaky):
            with self.assertRaises(OSError):
                self.adapter.apply(plan)
        self.assertEqual(self.snapshot(), before)
        self.assertEqual(list(self.root.glob('.elmodem-provision-*.json')), [])
        self.assertFalse((self.root / DIALPLAN_INCLUDE).exists())

    def test_an_older_receipt_still_rolls_back(self):
        before = self.snapshot()
        self.settings['pool'] = 'none'
        self.adapter.apply(self.adapter.plan(self.request))
        pointer = json.loads((self.root / '.elmodem-provision-current.json').read_text())
        receipt = self.root / pointer['receipt']
        record = json.loads(receipt.read_text())
        files = {entry.pop('name'): entry for entry in record.pop('files')}
        record.update(schema=2, main=files['pjsip.conf'], fragment=files[INCLUDE_NAME])
        receipt.write_text(json.dumps(record))
        self.adapter.rollback(self.request.target)
        self.assertEqual(self.snapshot(), before)



class IdentifyWarningTests(PoolTests):
    """An identify by source address in the PBX takes every request from that address (seen live on the lab PBX)."""

    def test_an_identify_matching_the_modems_address_is_warned_about(self):
        main = self.root / 'pjsip.conf'
        main.write_text(main.read_text() + '\n[winhost-identify]\ntype = identify\nendpoint = 201\n'
                                           'match = 192.0.2.16\n')
        self.settings['modem_addresses'] = ['192.0.2.16']
        plan = self.adapter.plan(self.request)
        self.assertTrue(any('winhost-identify' in w and "201's password" in w for w in plan.warnings), plan.warnings)
        self.settings['modem_addresses'] = ['192.0.2.99']
        self.assertEqual([w for w in self.adapter.plan(self.request).warnings if 'identify' in w], [])

    def test_a_subnet_match_counts(self):
        main = self.root / 'pjsip.conf'
        main.write_text(main.read_text() + '\n[lan]\ntype = identify\nendpoint = trunk\nmatch = 192.0.2.0/24\n')
        self.settings['modem_addresses'] = ['192.0.2.16']
        self.assertTrue(any('[lan]' in w for w in self.adapter.plan(self.request).warnings))

if __name__ == '__main__':
    unittest.main()
