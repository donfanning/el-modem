import asyncio
import json
import os
import socket
import sys
import tempfile
from unittest import mock
import unittest
from pathlib import Path
from unittest.mock import patch
from modem_dce import AtDce
from modem_settings import set_value,snapshot
from modem_supervisor import Supervisor
from modem_control import Channel
from el_modem import worker_profile_settings, worker_runtime_environment

class SettingsTests(unittest.TestCase):
    def test_timing_setting_default_matches_qualified_engine_default(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop('V34_TIMING_MODE',None)
            d=AtDce()
            rows={row['name']:row for row in snapshot(d)}
            self.assertEqual(rows['dsp.timing_mode']['value'],'data-gradient')
            self.assertEqual(rows['dsp.timing_mode']['active'],'data-gradient')

    def test_worker_environment_isolates_v42_and_applies_profile_override(self):
        parent={'PATH':'/usr/bin','V42_CERROR_RECOVERY':'1',
                'V34_TIMING_MODE':'centroid','MODEM_DEBUG':'1',
                'EL_MODEM_TIMING_TRACE':'1'}
        default=worker_runtime_environment(parent,{})
        self.assertEqual(default['PATH'],'/usr/bin')
        self.assertEqual(default['V42_CERROR_RECOVERY'],'0')
        self.assertEqual(default['V34_TIMING_MODE'],'data-gradient')
        self.assertNotIn('MODEM_DEBUG',default)
        self.assertEqual(default['EL_MODEM_TIMING_TRACE'],'1')
        d=AtDce()
        rows={row['name']:row for row in snapshot(d)}
        self.assertEqual(rows['v42.cerror_recovery']['value'],'0')
        self.assertEqual(set_value(d,'v42.cerror_recovery','1'),'restart')
        with tempfile.TemporaryDirectory() as root:
            profile=Path(root)/'profiles.json'
            profile.write_text(json.dumps({'profiles':{'0':{'extended_settings':
                d.extended_settings}}}))
            saved=worker_profile_settings(root)
        self.assertEqual(saved['v42.cerror_recovery'],'1')
        opted_in=worker_runtime_environment(parent,saved)
        self.assertEqual(opted_in['V42_CERROR_RECOVERY'],'1')

    def test_pipe_backend_hayes_profile_roundtrip(self):
        backend='pipe' if sys.platform=='win32' else 'device'
        endpoint='ElModemSecond' if backend=='pipe' else '/dev/ttyUSB1'
        with tempfile.TemporaryDirectory() as root:
            d=AtDce();d.load_profiles(root+'/profile.json')
            self.assertIn(b'OK',d._execute(f'AT+CFG="serial.backend","{backend}"'))
            self.assertIn(b'OK',d._execute(f'AT+CFG="serial.device","{endpoint}"'))
            self.assertIn(b'OK',d._execute('AT&W'))
            loaded=AtDce();loaded.load_profiles(root+'/profile.json')
            self.assertEqual(loaded.extended_settings['serial.backend'],backend)
            self.assertEqual(loaded.extended_settings['serial.device'],endpoint)
    def test_hayes_roundtrip_and_case_preservation(self):
        d=AtDce()
        self.assertIn(b'OK',d._execute('AT+CFG="sip.user","MixedCase"'))
        self.assertEqual(d.net[102],'MixedCase')
        self.assertIn(b'MixedCase',d._execute('AT+CFG?'))
        self.assertIn(b'ERROR',d._execute('AT+CFG="dsp.eq_span","0"'))
        self.assertIn(b'ERROR',d._execute('AT+CFG="unknown","1"'))
    def test_trunk_choice_is_a_validated_switch(self):
        d=AtDce()
        self.assertEqual(set_value(d,'network.trunk','1'),'idle')
        rows={row['name']:row for row in snapshot(d)}
        self.assertEqual(rows['network.trunk']['value'],'1')
        with self.assertRaisesRegex(ValueError,'expected one of'):
            set_value(d,'network.trunk','2')
    def test_settings_do_not_touch_online_data(self):
        d=AtDce();d.online=True
        with self.assertRaises(ValueError):set_value(d,'sip.server','example.invalid')
        with self.assertRaises(ValueError):set_value(d,'modem.echo',0)
        self.assertTrue(d.echo)
        d.online=False
        with self.assertRaises(ValueError):set_value(d,'modem.compression',2)
    def test_secret_is_masked(self):
        d=AtDce();set_value(d,'sip.password','secret-for-test')
        self.assertNotIn('secret-for-test',json.dumps(snapshot(d)))
    def test_profile_pending_and_active(self):
        with tempfile.TemporaryDirectory() as root:
            d=AtDce();d.load_profiles(root+'/profile.json')
            set_value(d,'dsp.eq_span',12);d._store_profile(0)
            loaded=AtDce();loaded.load_profiles(root+'/profile.json')
            self.assertEqual(loaded.extended_settings['dsp.eq_span'],'12')
            if os.name=='posix':self.assertEqual(os.stat(root+'/profile.json').st_mode&0o777,0o600)
            else:self.assertTrue(os.access(root+'/profile.json',os.R_OK|os.W_OK)) # Windows access follows directory ACL, not POSIX mode bits.
    def test_save_failure_returns_error(self):
        d=AtDce();d.profile_path='/nonexistent/test'
        with patch('modem_storage.atomic_json',side_effect=OSError('denied')):
            self.assertIn(b'ERROR',d._execute('AT&W'))
            self.assertNotIn(0,d.profiles)
    def test_profile_validator_and_factory_compatibility(self):
        d=AtDce();self.assertEqual(d.ms['max'],14400)
        set_value(d,'modem.max_rate','33600');self.assertEqual(d.ms['max'],33600)
        with self.assertRaises(ValueError):set_value(d,'modem.modulation','bogus')
        with patch.dict(os.environ,{'EL_MODEM_FACTORY_NATIVE':'1'}):
            native=AtDce();self.assertEqual(native.ms['max'],33600);self.assertEqual(native.error_control,3)
    def test_invalid_port_and_bind(self):
        d=AtDce()
        for name,value in [('sip.port','0'),('sip.bind_host','no address'),('sip.bind_port','65536')]:
            with self.assertRaises(ValueError):set_value(d,name,value)

class WorkerEnvironmentTests(unittest.TestCase):
    def test_only_explicit_trace_recording_and_experiment_switches_survive(self):
        from el_modem import worker_passthrough_environment
        source={'EL_MODEM_TIMING_TRACE':'1','EL_MODEM_TX_WATCHDOG':'1',
                'EL_MODEM_RECORDING':'0','EL_MODEM_RECORDING_SECONDS':'30',
                'V34_GAP_FEEDBACK':'observe','V34_NATIVE_FEEDBACK':'1',
                'V34_SYMBOL_INTERP_NATIVE':'1','MODEM_DEBUG':'1',
                'EL_MODEM_METRICS_FILE':'/tmp/should-not-leak'}
        self.assertEqual(worker_passthrough_environment(source),{
            'EL_MODEM_TIMING_TRACE':'1','EL_MODEM_TX_WATCHDOG':'1',
            'EL_MODEM_RECORDING':'0','EL_MODEM_RECORDING_SECONDS':'30',
            'V34_GAP_FEEDBACK':'observe','V34_NATIVE_FEEDBACK':'1',
            'V34_SYMBOL_INTERP_NATIVE':'1'})
    def test_compiled_signal_processing_is_on_unless_the_modem_says_no(self):
        from el_modem import worker_runtime_environment
        from native_runtime import COMPILED_MODES
        for settings,want in (({},'1'),({'dsp.compiled':'1'},'1'),({'dsp.compiled':'0'},'0'),({'dsp.compiled':0},'0')):
            with self.subTest(settings=settings):
                result=worker_runtime_environment({'V34_NATIVE':'5','V32_NATIVE':'5'},settings)
                self.assertEqual({result[name] for name in COMPILED_MODES},{want})
        from el_modem import use_compiled_modes
        for environ,want in (({},'1'),({'EL_MODEM_COMPILED':'0'},'0')):          # flags on the command line: this process
            with patch.dict(os.environ,environ,clear=True):
                use_compiled_modes();self.assertEqual({os.environ[name] for name in COMPILED_MODES},{want})
        with patch.dict(os.environ,{'V34_NATIVE':'0'},clear=True):
            use_compiled_modes();self.assertEqual((os.environ['V34_NATIVE'],os.environ['V32_NATIVE']),('0','1'))
        import re
        from pathlib import Path
        used={name for path in Path(__file__).parent.glob('**/*.py') if not path.name.startswith('test_')
              for name in re.findall(r"""module\(["'](\w+)["']""",path.read_text(encoding='utf-8'))}
        self.assertEqual(used,set(COMPILED_MODES))
    def test_setup_shows_the_factory_settings_a_modem_has(self):
        import config_schema
        import el_modem
        import modem_setup
        table=config_schema.keys()
        names=[n for n,k in table.items() if k.scope=='defaults' and n not in config_schema.modem_settings.ENV]
        with patch.dict(os.environ,el_modem.worker_runtime_environment({})):
            modem=AtDce();expected={n:config_schema.read(modem,n,table) for n in names}
        with patch.dict(os.environ),patch.dict(modem_setup._FACTORY,clear=True):
            el_modem.use_factory_settings()
            self.assertEqual({n:modem_setup.factory_value(n,table,'tcp') for n in names},expected)
            self.assertEqual(modem_setup.factory_value('modem.ifc',table,'driver'),'2,2')

class SupervisorTests(unittest.TestCase):
    @unittest.skipUnless(os.name=='posix','POSIX serial backend only')
    def test_native_device_backend_uses_character_tty(self):
        import pty
        import select
        from modem_serial_device import DeviceSerial, SUPPORTED_BAUDS
        master,slave=pty.openpty();path=os.ttyname(slave)
        try:
            serial=DeviceSerial(path,115200)
            try:
                os.write(master,b'AT\r')
                readable,_,_=select.select(serial.fds(),[],[],.2)
                data,dropped=serial.service(readable,[])
                self.assertEqual(data,b'AT\r');self.assertFalse(dropped)
                serial.write(b'OK\r\n')
                self.assertEqual(os.read(master,5),b'OK\r\n')
                self.assertEqual(serial.name,path)
                self.assertIn(115200,SUPPORTED_BAUDS)
                terminal=serial.open_terminal()
                serial.terminal_write(b'ATI')
                self.assertEqual(serial.service([],[])[0],b'ATI')
                serial.write(b'EL-MODEM')
                self.assertEqual(serial.terminal_read(),b'EL-MODEM')
                serial.release_terminal(terminal)
            finally:serial.close()
        finally:os.close(master);os.close(slave)

    @unittest.skipUnless(os.name=='posix','POSIX serial backend only')
    def test_device_backend_config_is_switchable_and_exclusive(self):
        import pty
        with tempfile.TemporaryDirectory() as root:
            master,slave=pty.openpty();path=os.ttyname(slave)
            try:
                s=Supervisor(root+'/config.json');one=s.add(serial='device',device=path,baud=115200)
                self.assertEqual(one.serial,'device');self.assertEqual(one.serial_device,path)
                with self.assertRaisesRegex(ValueError,'colliding serial devices'):
                    s.add(serial='device',device=path)
                s.configure(one,{'serial':'pty','serial_device':''})
                self.assertEqual(s.specs[0].serial,'pty')
                self.assertEqual(Supervisor(root+'/config.json').specs[0].serial,'pty')
            finally:os.close(master);os.close(slave)

    @unittest.skipUnless(sys.platform=='win32','Windows named-pipe backend only')
    def test_pipe_names_are_exclusive_normalized_and_case_insensitive(self):
        from modem_serial_pipe import DEFAULT_PIPE_NAME
        with tempfile.TemporaryDirectory() as root:
            s=Supervisor(root+'/config.json');s.add(serial='pipe')
            for name in (DEFAULT_PIPE_NAME,'elmodemserial'):
                with self.assertRaisesRegex(ValueError,'colliding serial pipes'):
                    s.add(serial='pipe',device=name)
                self.assertEqual(len(s.specs),1)
            s.add(serial='pipe',device='OtherModem')
            self.assertEqual(len(Supervisor(root+'/config.json').specs),2)
            with self.assertRaisesRegex(ValueError,'colliding serial pipes'):
                s.configure(s.specs[1],{'serial_device':DEFAULT_PIPE_NAME})
    def test_unnamed_pipe_modems_take_the_driver_port_pipes_in_order(self):
        from modem_serial_pipe import DEFAULT_PIPE_NAME, normalize_pipe_name
        with tempfile.TemporaryDirectory() as root:
            s=Supervisor(root+'/config.json')
            s.add(serial='pipe',device='ElModemSerial2')
            names=[normalize_pipe_name(s.add(serial='pipe').serial_device) for _ in range(3)]
            self.assertEqual(names,[DEFAULT_PIPE_NAME,normalize_pipe_name('ElModemSerial3'),
                                    normalize_pipe_name('ElModemSerial4')])
            self.assertEqual(len(Supervisor(root+'/config.json').specs),4)
    def test_worker_health_reads_the_realtime_stats_a_call_keeps(self):
        # A call's status report runs this on every poll: it once read fields RealtimeStats no longer
        # has, and every call through the supervisor crashed its worker as it began.
        from types import SimpleNamespace
        from modem_control import WorkerControl
        from v34_realtime import RealtimeStats
        stats=RealtimeStats()
        session=SimpleNamespace(realtime=stats)
        self.assertEqual(WorkerControl.health(session),dict(mean_dsp_ms=0,maximum_sender_lateness_ms=0))
        for tx,rx in ((.002,.001),(.004,.003)):
            stats.add('tx_seconds',tx,data=True);stats.add('rx_seconds',rx,data=True)
        stats.add('sender_lateness_seconds',.007,data=True);stats.add('sender_lateness_seconds',.0015,data=True)
        self.assertEqual(WorkerControl.health(session),dict(mean_dsp_ms=5.0,maximum_sender_lateness_ms=7.0))
        self.assertEqual(WorkerControl.health(None),dict(mean_dsp_ms=0,maximum_sender_lateness_ms=0))
    def test_instances_isolated_and_retained_ids_not_reused(self):
        with tempfile.TemporaryDirectory() as root:
            s=Supervisor(root+'/config.json');one=s.add(serial='pty');two=s.add(serial='tcp')
            self.assertNotEqual(one.sip_port,two.sip_port)
            (s.root/one.id).mkdir(parents=True)
            s.remove(one.id);three=s.add(serial='pty');self.assertNotEqual(three.id,one.id)
            self.assertEqual(len(Supervisor(root+'/config.json').specs),2)
    def test_runtime_port_repick_is_persisted_over_profile_override(self):
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/'config.json';s=Supervisor(path)
            spec=s.add(serial='tcp');other=s.add(serial='tcp')
            # el-modem.toml holds the one copy of the port (a worker's AT&W of serial.tcp_port lands there too).
            old_port=spec.serial_port
            # The configured port became unavailable after add(). The first
            # alternative is reserved by another, not-yet-started modem; skip it.
            with patch.object(s,'_bindable',side_effect=[False,False,True,True]):
                chosen=s._refresh_ports_for_start(spec.id)
            self.assertNotEqual(chosen.serial_port,old_port)
            self.assertNotEqual(chosen.serial_port,other.serial_port)
            self.assertEqual(s.specs[0].serial_port,chosen.serial_port)
            import config_file
            saved=config_file.modem_spec_values(config_file.load(s.toml).modems[0])
            self.assertEqual(saved['serial_port'],chosen.serial_port)
            reloaded=Supervisor(path)
            self.assertEqual(reloaded.effective(reloaded.specs[0]).serial_port,chosen.serial_port)
    @unittest.skipIf(os.name=='nt','TIME_WAIT does not block binds on Windows')
    @unittest.skipUnless(sys.platform.startswith('linux'),'needs a second loopback address')
    def test_serial_port_is_probed_where_it_will_listen(self):
        with tempfile.TemporaryDirectory() as root,socket.socket() as taken:
            taken.bind(('127.0.0.2',0));taken.listen(1);port=taken.getsockname()[1]
            s=Supervisor(root+'/config.json');s.add(serial='rfc2217')
            s.configure(s.specs[0],{'serial_port':port})
            self.assertEqual(s._refresh_ports_for_start('modem-1').serial_port,port)       # free on 127.0.0.1
            self.assertIsNone(s.open_port_warning(s.specs[0]))
            s.configure(s.specs[0],{'serial_host':'127.0.0.2'})
            self.assertNotEqual(s._refresh_ports_for_start('modem-1').serial_port,port)
            s.configure(s.specs[0],{'serial_host':'0.0.0.0'})
            self.assertIn('without a password',s.open_port_warning(s.specs[0]))
            s.configure(s.specs[0],{'serial_host':'192.0.2.1'})
            with self.assertRaisesRegex(ValueError,'serial.tcp_host'):s._refresh_ports_for_start('modem-1')
    def test_tcp_serial_port_in_time_wait_is_kept(self):
        # A modem that just quit leaves its accepted connection in TIME_WAIT.
        # The listener binds with SO_REUSEADDR, so the configured port is still
        # usable; the start-time probe must agree and not move (and save) it.
        listener=socket.socket();listener.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        listener.bind(('127.0.0.1',0));listener.listen(1);port=listener.getsockname()[1]
        client=socket.create_connection(('127.0.0.1',port));accepted,_=listener.accept()
        accepted.close();client.close();listener.close()
        plain=socket.socket()
        try:
            plain.bind(('127.0.0.1',port))
        except OSError:
            pass
        else:
            plain.close();self.skipTest('this host did not leave the port in TIME_WAIT')
        finally:
            plain.close()
        with tempfile.TemporaryDirectory() as root:
            s=Supervisor(root+'/config.json');spec=s.add(serial='tcp')
            s.configure(s.specs[0],{'serial_port':port})
            chosen=s._refresh_ports_for_start(spec.id)
            self.assertEqual(chosen.serial_port,port)
            self.assertEqual(Supervisor(root+'/config.json').effective(s.specs[0]).serial_port,port)
    def test_worker_nonzero_exit_after_ready_is_still_failure(self):
        with tempfile.TemporaryDirectory() as root:
            s=Supervisor(root+'/config.json');spec=s.add(serial='pty');s.started.add(spec.id)
            class Process:
                def poll(self): return 1
            state=s._exit_status(spec.id,Process())
            self.assertEqual(state['state'],'failed')
            self.assertIn('status 1',state['error'])
            class CleanProcess:
                def poll(self): return 0
            self.assertEqual(s._exit_status(spec.id,CleanProcess())['state'],'stopped')
            s.started.clear()
            self.assertEqual(s._exit_status(spec.id,CleanProcess())['state'],'failed')
    def test_duplicate_and_lock(self):
        with tempfile.TemporaryDirectory() as root:
            s=Supervisor(root+'/config.json');s.acquire();m=s.add(serial='pty')
            try:
                with self.assertRaises(ValueError):Supervisor(root+'/config.json').acquire()
                s.specs.append(m)
                with self.assertRaises(ValueError):s.validate()
            finally:s.close()
    def test_bounded_ipc(self):
        a,b=socket.socketpair();left,right=Channel(a),Channel(b)
        try:
            left.send(dict(id=1,action='settings'));left.flush()
            self.assertEqual(right.receive()[0]['id'],1)
            with self.assertRaises(BufferError):left.send({'large':'a'*Channel.LIMIT})
        finally:left.close();right.close()

async def until(pilot,check,timeout=5.0):
    """Wait for the screen to reach a state. A fixed pause is too short on a slow CI runner: the dashboard draws
    at 80x25 until its first layout, then redraws at its real size on the next tick."""
    loop=asyncio.get_running_loop();deadline=loop.time()+timeout
    while not check() and loop.time()<deadline:await pilot.pause(.05)

async def enter_value(test,pilot,dialog,value):
    """Answer an EditDialog: pick the value from its list, or type it when it has none."""
    from textual.widgets import Input,OptionList
    if dialog.options is not None:
        values=[v for v,_ in dialog.options]
        test.assertIn(value,values)
        dialog.query_one('#edit-list',OptionList).highlighted=values.index(value)
    else:
        dialog.query_one('#edit-value',Input).value=value
    await pilot.press('enter');await pilot.pause()


class UITests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        # The dashboard's own tests: a fresh modem would otherwise open setup's first run on top of it.
        from modem_tui import ModemApp
        patcher=patch.object(ModemApp,'FIRST_RUN',False);patcher.start();self.addCleanup(patcher.stop)
    def test_serial_choices_are_platform_specific(self):
        from modem_tui import serial_backend_choices
        self.assertEqual(serial_backend_choices('win32'),('tcp','rfc2217','pipe','com'))
        self.assertEqual(serial_backend_choices('darwin'),('pty','tcp','rfc2217','device'))
        self.assertEqual(serial_backend_choices('linux'),('driver','pty','tcp','rfc2217','device'))
    async def test_dial_prompt_typing_replaces_the_last_number(self):
        # Demo finding 3: the prompt was pre-filled with the last number and typing appended to it.
        from modem_tui import DialPrompt, ModemApp
        with tempfile.TemporaryDirectory() as root:
            s=Supervisor(root+'/config.json');s.add(serial='pty');app=ModemApp(s)
            dialled=[]
            async with app.run_test(size=(80,25)) as pilot:
                await pilot.pause()
                app.push_screen(DialPrompt('*613234365249',dialled.append));await pilot.pause()
                await pilot.press('1','0','5','enter');await pilot.pause()
                app.push_screen(DialPrompt('*613234365249',dialled.append));await pilot.pause()
                await pilot.press('enter');await pilot.pause()
                app.push_screen(DialPrompt('',dialled.append));await pilot.pause()
                await pilot.press('enter');await pilot.pause()
        self.assertEqual(dialled,['105','*613234365249'])
    async def test_one_modem_is_a_front_panel_not_a_stack(self):
        from modem_tui import ModemApp
        from textual.widgets import Static
        names=('HS','AA','CD','OH','RD','SD','TR','MR','DC','CS','EC','ARQ')
        for size in ((120,34),(80,25)):
            with self.subTest(size=size),tempfile.TemporaryDirectory() as root:
                s=Supervisor(root+'/config.json');s.add(serial='pty');app=ModemApp(s)
                async with app.run_test(size=size) as pilot:
                    await pilot.pause()
                    await until(pilot,lambda:len(str(app.query_one('#view',Static).renderable).splitlines())==size[1])
                    text=str(app.query_one('#view',Static).renderable)
                    rows=text.splitlines()
                    self.assertIn('Modem 1',rows[0])
                    self.assertNotIn('STACK',text.upper())
                    self.assertNotIn('[1/1]',text)
                    self.assertNotIn('nodes',rows[0],'one modem is a front panel, not a rack')
                    labels=[r for r in rows if all(n in r for n in names)]
                    self.assertEqual(len(labels),1,'all twelve lamps sit on one row, labels over lamps')
                    # Switched off: MR is the power lamp, so the whole panel is dark, not a third state.
                    lamps=rows[rows.index(labels[0])+1]
                    self.assertEqual(lamps.count('\u00b7'),12)
                    self.assertNotIn('(.)',text)
                    self.assertIn('switched off',rows[5]);self.assertIn('OFF',rows[5])
                    self.assertEqual(len(rows),size[1])
                    self.assertLessEqual(max(map(len,rows)),size[0])
                    self.assertIn('8Setup',rows[-1])
                s.close()

    async def test_lamps_follow_the_worker_and_go_dark_when_it_stops(self):
        from modem_tui import ModemApp
        from textual.widgets import Static
        with tempfile.TemporaryDirectory() as root:
            s=Supervisor(root+'/config.json');spec=s.add(serial='pty');app=ModemApp(s)
            async with app.run_test(size=(80,25)) as pilot:
                await pilot.pause()
                s.poll=lambda:None
                s.workers[spec.id]=None          # running, as far as the dashboard can tell
                try:
                    for compression in (False,True):
                        s.states[spec.id]={'state':'idle','port':'COM3','serial':r'\\.\pipe\ElModemSerial',
                                          'lights':{'MR':True,'DC':compression,'EC':True,'ARQ':True,'CTS':True}}
                        app.tick()
                        rows=str(app.query_one('#view',Static).renderable).splitlines()
                        self.assertIn('COM3','\n'.join(rows))
                        self.assertNotIn('ElModemSerial','\n'.join(rows))
                        labels=next(r for r in rows if 'ARQ' in r and 'HS' in r)
                        lamps=rows[rows.index(labels)+1]
                        lit={name for name in ('HS','AA','CD','OH','RD','SD','TR','MR','DC','CS','EC','ARQ')
                             if lamps[labels.index(name)+(len(name)-1)//2]=='\u25a0'}
                        self.assertEqual(lit,{'MR','EC','ARQ','CS'}|({'DC'} if compression else set()))
                finally:
                    s.workers.clear()
                app.tick()
                lamps=str(app.query_one('#view',Static).renderable).splitlines()
                self.assertNotIn('\u25a0','\n'.join(lamps[:6]),'a stopped worker leaves a dark panel')
            s.close()

    async def test_only_the_rows_that_changed_are_drawn_again(self):
        # The whole page ten times a second cost more than the call: 15 % of a core and 115 KB/s to the terminal.
        import datetime as clock_module
        from modem_dashboard import draw_panel
        from modem_tui import ModemApp,Page
        from textual.geometry import Region
        at=[1798650000.]
        class Clock(clock_module.datetime):
            @classmethod
            def now(cls,tz=None):return cls.fromtimestamp(at[0],tz)
        def up(rd=False,received=100,connected=1798649993.):
            return dict(state='connected',port='COM3',lights={'MR':True,'TR':True,'CTS':True,'RD':rd},
                        call=dict(number='5505105',result_text='CONNECT 26400/LAPM',elapsed=at[0]-connected,
                                  chars_received=received,chars_sent=0))
        with tempfile.TemporaryDirectory() as root,patch('datetime.datetime',Clock):
            s=Supervisor(root+'/config.json');spec=s.add(serial='pty');app=ModemApp(s);s.poll=lambda:None
            async with app.run_test(size=(80,25)) as pilot:
                await pilot.pause()
                s.workers[spec.id]=None;drawn=[];render=Page.render_line
                async def rows(state=None):
                    """The rows drawn for this state. What the screen kept of the others has to be right as well."""
                    drawn.clear()
                    if state is not None:s.states[spec.id]=state
                    app.tick();await pilot.pause();seen=sorted(set(drawn))
                    page=app.query_one('#view',Page)
                    kept=[strip.text for strip in page.render_lines(Region(0,0,80,25))]
                    whole=draw_panel(app.nodes()[0],list(s.log),Clock.now(),80,25,None,'classic').text()
                    self.assertEqual(kept,whole.plain.split('\n'))
                    self.assertEqual(page.renderable,whole)
                    return seen
                with patch.object(Page,'render_line',lambda page,y:(drawn.append(y),render(page,y))[1]):
                    try:
                        await rows(up())
                        self.assertEqual(await rows(up()),[],'nothing changed')
                        at[0]+=.4
                        self.assertEqual(await rows(up()),[],'the same second')
                        self.assertEqual(await rows(up(rd=True)),[3],'one lamp')
                        self.assertEqual(await rows(up(rd=True,received=90000)),[9],'data')
                        at[0]+=1
                        self.assertEqual(await rows(up()),[0,3,5,9],'the clock, the lamp, the length of the call, data')
                        self.assertEqual(await rows(up(connected=1798649983.)),[5,10],'its length and its start')
                        await pilot.resize_terminal(70,20);await pilot.pause();app.tick();await pilot.pause()
                        page=app.query_one('#view',Page)
                        self.assertEqual((page.grid.w,page.grid.h),(70,20))
                    finally:s.workers.clear()
            s.close()

    async def test_two_modems_are_a_rack_and_enter_opens_a_front_panel(self):
        from modem_tui import ModemApp
        from textual.widgets import Static
        with tempfile.TemporaryDirectory() as root:
            s=Supervisor(root+'/config.json');s.add(serial='pty');s.add(serial='pty');app=ModemApp(s)
            async with app.run_test(size=(80,25)) as pilot:
                await pilot.pause()
                view=lambda:str(app.query_one('#view',Static).renderable)
                self.assertIn('2 nodes',view().splitlines()[0])
                self.assertIn('STATE',view())
                self.assertLessEqual(max(map(len,view().splitlines())),80)
                await pilot.press('down');await pilot.press('enter');await pilot.pause()
                self.assertIn('Node 2 of 2',view().splitlines()[0])
                self.assertIn('RECENT CALLS',view())
                self.assertIn('10Back',view().splitlines()[-1],'F10 goes back from a nested panel')
                await pilot.press('escape');await pilot.pause()
                self.assertIn('2 nodes',view().splitlines()[0])
                await pilot.press('1');await pilot.press('enter');await pilot.pause()
                self.assertIn('Node 1 of 2',view().splitlines()[0])
                # The selection is the modem, not the row: removing modem 1 leaves modem 2 selected.
                await pilot.press('escape');await pilot.press('2');await pilot.pause()
                self.assertEqual(app.selected(),s.specs[1].id)
                s.remove(s.specs[0].id);s.add(serial='pty');app.tick()
                self.assertEqual(app.selected(),'modem-2')
            s.close()

    async def test_setup_opens_on_the_selected_modem_and_removes_only_it(self):
        from modem_tui import ModemApp
        from modem_setup import SetupScreen
        with tempfile.TemporaryDirectory() as root:
            s=Supervisor(root+'/config.json');s.add(serial='pty');s.add(serial='pty');app=ModemApp(s)
            async with app.run_test(size=(100,30)) as pilot:
                await pilot.pause()
                await pilot.press('2');await pilot.press('f8');await pilot.pause()
                self.assertIsInstance(app.screen,SetupScreen)
                self.assertEqual(app.screen.state.scope,'modem-2')
                app.selected_row=0                 # the selection moves while setup is open
                await pilot.press('f7');await pilot.pause()
                self.assertEqual([x.id for x in s.specs],['modem-1'],'setup removes the modem it was opened for')
                self.assertIsNone(app.screen.state.scope)
                await pilot.press('escape');await pilot.pause()
                self.assertIs(app.screen,app.dashboard)
            s.close()

    async def test_list_screens_close_with_escape(self):
        # Regression: the dashboard-key gate also blocked the lists' own app.pop_screen, so Esc did nothing.
        from modem_tui import ModemApp,ListScreen
        with tempfile.TemporaryDirectory() as root:
            s=Supervisor(root+'/config.json');s.add(serial='pty');app=ModemApp(s)
            async with app.run_test(size=(100,30)) as pilot:
                await pilot.pause()
                for key in ('f6','f7'):
                    await pilot.press(key);await pilot.pause()
                    self.assertIsInstance(app.screen,ListScreen,key)
                    await pilot.press('escape');await pilot.pause()
                    self.assertIs(app.screen,app.dashboard,key)
            s.close()

    async def test_dashboard_keys_do_not_fire_inside_dialogs(self):
        from modem_tui import ModemApp
        from modem_setup import SetupScreen
        with tempfile.TemporaryDirectory() as root:
            s=Supervisor(root+'/config.json');s.add(serial='pty');app=ModemApp(s)
            async with app.run_test(size=(80,25)) as pilot:
                await pilot.pause()
                await pilot.press('f8');await pilot.pause()
                self.assertIsInstance(app.screen,SetupScreen)
                from modem_setup import render_editor
                page=render_editor(app.screen.state,80,25).plain
                self.assertIn('no account yet ',page,'a reason that does not fit at 80 columns shows its gist')
                self.assertNotIn('set th',page,'never cut mid-word')
                await pilot.press('p');await pilot.pause()
                self.assertEqual(s.workers,{},'P inside setup must not switch the modem on')
                from modem_tui import TelephonySetupScreen
                self.assertIsInstance(app.screen,TelephonySetupScreen,'P in setup is PBX provisioning')
                await pilot.press('escape');await pilot.pause()
                self.assertIsInstance(app.screen,SetupScreen)
                await pilot.press('escape');await pilot.pause()
                self.assertIs(app.screen,app.dashboard)
            s.close()

    async def test_first_run_wizard_sets_up_a_new_modem(self):
        from modem_tui import ModemApp
        ModemApp.FIRST_RUN=True                  # restored by setUp's patcher
        """A modem nobody has set up opens setup's first run on the dashboard; its answers land in one write."""
        from modem_tui import ModemApp,serial_backend_choices
        from modem_setup import WizardScreen,EditDialog
        from textual.widgets import Input
        import config_file
        from secret_store import FileStore
        import modem_ports
        # No virtual COM driver here: with it installed (a Windows developer's machine), its ports come first.
        with tempfile.TemporaryDirectory() as root, mock.patch.dict(os.environ,{'EL_MODEM_SECRET_STORE':'file'}), \
             mock.patch.object(modem_ports.Driver,'available',return_value=False):
            s=Supervisor(root+'/config.json');s.add(serial='pty');app=ModemApp(s)
            async with app.run_test(size=(100,30)) as pilot:
                await pilot.pause();await pilot.pause()
                self.assertIsInstance(app.screen,WizardScreen)
                wizard=app.screen
                self.assertCountEqual(wizard.state.backends,serial_backend_choices())    # the first one works here
                async def answer(row,value):
                    wizard.state.row=row;wizard.redraw()
                    await pilot.press('enter');await pilot.pause()
                    self.assertIsInstance(app.screen,EditDialog)
                    await enter_value(self,pilot,app.screen,value)
                await pilot.press('f3');await pilot.pause()               # Line: SIP
                await pilot.press('f3');await pilot.pause()               # Account: refused, nothing typed
                self.assertEqual(wizard.state.step,1)
                self.assertIn('needed',wizard.state.message)
                await answer(0,'pbx.lab');await answer(2,'301');await answer(3,'pw-301')
                await pilot.press('f3');await pilot.pause()
                await pilot.press('f3');await pilot.pause()               # Port: as found
                self.assertEqual(wizard.state.answers['modem.error_control'],'3','V.42, not MNP, unless asked')
                wizard.state.row=2;wizard.redraw()                         # error control is picked, never typed
                await pilot.press('enter');await pilot.pause()
                self.assertEqual([v for v,_ in app.screen.options],['3','2','0'])
                self.assertFalse(app.screen.query('#edit-value'))
                await pilot.press('escape');await pilot.pause()
                await answer(0,'V34')
                self.assertEqual(wizard.state.answers['modem.max_rate'],'33600','a new standard starts at its top rate')
                await answer(0,'V92');await answer(3,'0')                  # Modem: V.92, never answer
                await pilot.press('f3');await pilot.pause()
                self.assertEqual(wizard.state.step,4)                     # Test: skipped here (no DSP on this host)
                await pilot.press('f3');await pilot.pause()
                self.assertEqual(wizard.state.step,5)
                await pilot.press('enter');await pilot.pause()            # Save
                self.assertIs(app.screen,app.dashboard)
            config=config_file.load(s.toml)
            modem=config.modems[0];values=modem.profiles[0].values
            self.assertEqual(config.accounts[modem.profiles[0].account],{'sip.server':'pbx.lab','sip.port':'5060'})
            self.assertEqual((values['sip.user'],values['s0'],values['modem.error_control']),('301',0,3))
            self.assertEqual((values['modem.modulation'],values['modem.max_rate']),('V92',56000))
            self.assertEqual(FileStore(Path(root)/'secrets.json').get(values['sip.password']),'pw-301')
            self.assertNotIn('pw-301',s.toml.read_text())
            s.close()

    async def test_cancelling_the_first_run_writes_nothing(self):
        from modem_tui import ModemApp
        ModemApp.FIRST_RUN=True                  # restored by setUp's patcher
        from modem_tui import ModemApp
        from modem_setup import WizardScreen
        with tempfile.TemporaryDirectory() as root:
            s=Supervisor(root+'/config.json');s.add(serial='pty');app=ModemApp(s)
            before=s.toml.read_bytes()
            async with app.run_test(size=(80,25)) as pilot:
                await pilot.pause();await pilot.pause()
                self.assertIsInstance(app.screen,WizardScreen)
                await pilot.press('escape');await pilot.pause()
                self.assertIs(app.screen,app.dashboard)
            self.assertEqual(s.toml.read_bytes(),before)
            s.close()

    async def test_setup_editor_groups_and_an_edit_reaches_the_file(self):
        # Driven by setting key and group, not by on-screen labels (a relabelling once broke the packaged harness):
        # every group has rows, and Enter / type / Enter writes the selected key for the modem setup was opened on.
        from modem_tui import ModemApp
        from modem_setup import SetupScreen,EditDialog
        from textual.widgets import Input
        import config_file
        with tempfile.TemporaryDirectory() as root:
            s=Supervisor(root+'/config.json');s.add(serial='pty');app=ModemApp(s)
            async with app.run_test(size=(120,34)) as pilot:
                await pilot.pause()
                await pilot.press('f8');await pilot.pause()
                screen=app.screen
                self.assertIsInstance(screen,SetupScreen)
                for i,(name,_) in enumerate(screen.state.groups):
                    screen.state.group=i
                    self.assertTrue(screen.state.rows(),name)
                screen.state.group=[n for n,_ in screen.state.groups].index('Responses')
                screen.state.row=[r.name for r in screen.state.rows()].index('modem.echo');screen.redraw()
                await pilot.press('enter');await pilot.pause()
                self.assertIsInstance(app.screen,EditDialog)
                self.assertEqual(app.screen.options,[('0','commands not echoed'),('1','commands echoed')])
                await enter_value(self,pilot,app.screen,'0')
                self.assertIs(app.screen,screen)
                block=config_file.load(s.toml).modems[0]
                self.assertEqual(block.profiles[0].values['modem.echo'],0)
                self.assertIn('saved',screen.state.message)
                await pilot.press('u');await pilot.pause()           # inherit again
                self.assertNotIn('modem.echo',config_file.load(s.toml).modems[0].profiles[0].values)
                await pilot.press('s');await pilot.pause()           # All modems
                self.assertIsNone(screen.state.scope)
            s.close()
    def test_ascii_controls_and_bounds(self):
        from modem_tui import AsciiBuffer
        b=AsciiBuffer(limit=2)
        self.assertEqual(b.feed(b'abc\rX\nq\x08Y\x1b'),'Xbc\nY<1B>')
        self.assertEqual(b.feed(b'\nend'),'Y<1B>\nend')

class WizardInputTests(unittest.TestCase):
    def state(self, backends=('tcp','pipe','com')):
        import config_file,config_schema
        from modem_setup import WizardState
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        s=Supervisor(self.tmp.name+'/el-modem.toml');s.add(serial='tcp');s.close()
        table=config_schema.keys()
        return WizardState(config_file.load(s.toml,table),table,'modem-1',backends)

    def test_a_port_the_supervisor_would_refuse_is_refused_at_the_port_step(self):
        from modem_setup import WIZARD_STEPS
        w=self.state();w.step=WIZARD_STEPS.index('Port')
        w.answer('serial.backend','com');w.answers['serial.device']='1'
        self.assertFalse(w.next())
        self.assertIn("invalid COM port '1'",w.message)
        w.answers['serial.device']='COM5'
        self.assertTrue(w.next())

    def test_changing_the_port_type_clears_the_port(self):
        w=self.state()
        w.answer('serial.backend','com');w.answers['serial.device']='COM5'
        w.answer('serial.backend','pipe')
        self.assertEqual(w.answers['serial.device'],'')

    def test_lists_for_fixed_values(self):
        from modem_setup import WizardField
        w=self.state()
        options,_=w.options(WizardField('serial.backend','Port type',choices=('pipe','tcp')))
        self.assertEqual([v for v,_ in options],['pipe','tcp'])
        self.assertIn('El-Modem',options[0][1])
        w.step=3
        rates=next(f for f in w.fields() if f.name=='modem.max_rate')
        self.assertEqual(rates.choices[0],'33600')
        w.answer('modem.modulation','V92')
        rates=next(f for f in w.fields() if f.name=='modem.max_rate')
        self.assertEqual(rates.choices[0],'56000')
        with mock.patch('modem_ports.port_choices',return_value=[('COM5','COM5  x')]) as probe:
            w.answer('serial.backend','com')
            self.assertEqual(w.options(WizardField('serial.device','Port'))[0],[('COM5','COM5  x')])
            self.assertEqual(probe.call_args.args[0],'com')

    def test_help_fits_80_columns(self):
        from modem_setup import WIZARD_STEPS
        w=self.state()
        for step in range(len(WIZARD_STEPS)-2):
            for field in w.fields(step):
                with self.subTest(field=field.name):self.assertLessEqual(len(field.help),76)

    def test_defaults_are_the_factory_v34_and_v42(self):
        # 56k is off by default (KNOWN_LIMITATIONS); the wizard offers V92 but does not pick it.
        w=self.state()
        self.assertEqual((w.answers['modem.modulation'],w.answers['modem.max_rate'],w.answers['modem.error_control']),
                         ('V34','33600','3'))
        field=next(f for f in w.fields(3) if f.name=='modem.modulation')
        self.assertEqual(field.choices[0],'V34')

    def test_a_lower_rate_picked_for_v92_is_saved(self):
        # The wizard used to save 56000 whenever V.92 was picked with 33600, even when the user picked 33600.
        w=self.state()
        w.answers.update(server='pbx.lab',user='301')
        def saved():return {key.name:value for key,*_,value in w.changes()[0]}['modem.max_rate']
        w.answer('modem.modulation','V92')
        self.assertEqual(saved(),'56000')
        w.answer('modem.max_rate','33600')
        self.assertEqual(saved(),'33600')
        w.answer('modem.modulation','V34')
        self.assertEqual(saved(),'33600')

    def test_default_answers_save_v34_not_v92(self):
        w=self.state()
        w.answers.update(server='pbx.lab',user='301')
        changes,_=w.changes()
        saved={key.name:value for key,*_,value in changes}
        self.assertEqual((saved['modem.modulation'],saved['modem.max_rate']),('V34','33600'))

    def test_a_broken_modem_in_the_file_is_named(self):
        with tempfile.TemporaryDirectory() as root:
            s=Supervisor(root+'/el-modem.toml');s.add(serial='tcp');s.close()
            import re
            text=re.sub(r'serial\.device = "[^"]*"','serial.device = "1"',
                        s.toml.read_text().replace('serial.backend = "tcp"','serial.backend = "com"'))
            s.toml.write_text(text)
            with self.assertRaises(ValueError) as caught:Supervisor(root+'/el-modem.toml')
            self.assertIn("modem-1",str(caught.exception))
            self.assertIn("invalid COM port '1'",str(caught.exception))


class TerminalUITests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        # The dashboard's own tests: a fresh modem would otherwise open setup's first run on top of it.
        from modem_tui import ModemApp
        patcher=patch.object(ModemApp,'FIRST_RUN',False);patcher.start();self.addCleanup(patcher.stop)
    async def test_ascii_keys_do_not_trigger_dashboard_shortcuts(self):
        from modem_tui import ModemApp,TerminalScreen
        with tempfile.TemporaryDirectory() as root:
            s=Supervisor(root+'/config.json');s.add(serial='pty')
            sent=[]
            def request(ident,action,**fields):
                s.sequence+=1;sent.append((action,fields));s.responses[s.sequence]=dict(ok=True,value='done');return s.sequence
            s.request=request
            app=ModemApp(s)
            async with app.run_test(size=(120,40)) as pilot:
                app.action_terminal();await pilot.pause(.2)
                # Focus may rest on the output pane for a tick before the screen moves it to the input.
                await until(pilot,lambda:isinstance(app.screen,TerminalScreen)
                            and app.focused is app.screen.query_one('#term-input'))
                self.assertIsInstance(app.screen,TerminalScreen)
                self.assertIs(app.focused,app.screen.query_one('#term-input'))
                await pilot.press('a','t','q');await pilot.pause(.1)
                self.assertEqual(app.screen.query_one('#term-input').value,'atq')
                self.assertEqual(str(app.screen.query_one('#term-label').renderable),'DTE >')
                app.screen.data(b'REMOTE TEXT\r\n');await pilot.pause()
                self.assertIn('REMOTE TEXT',str(app.screen.query_one('#terminal-output').renderable))
                await pilot.press('enter','ctrl+c');await pilot.pause(.2)
                data=b''.join(bytes.fromhex(fields['hex']) for action,fields in sent if action=='terminal.write')
                self.assertEqual(data,b'atq\r\x03')
                self.assertIsInstance(app.screen,TerminalScreen)
                await pilot.press('f10');await pilot.pause(.2)
                self.assertFalse(isinstance(app.screen,TerminalScreen))
            s.close()

class BootSettingsTests(unittest.TestCase):
    def test_hayes_boot_overrides_and_instance_edit_are_consistent(self):
        with tempfile.TemporaryDirectory() as root:
            s=Supervisor(root+'/config.json');spec=s.add(serial='pty')
            from config_nvram import TomlNvram
            from secret_store import FileStore
            d=AtDce();d.attach_nvram(TomlNvram(s.toml,spec.id,FileStore(Path(root)/'secrets.json')))
            set_value(d,'sip.bind_port',5200);d._store_profile(0)       # the worker's AT+CFG ... AT&W0
            self.assertEqual(s.effective(spec).sip_port,5200)
            s.configure(spec,{'sip_port':5202})
            self.assertEqual(s.effective(s.specs[0]).sip_port,5202)
            other=s.add(serial='pty')
            s.specs[1].sip_port=5202
            with self.assertRaises(ValueError):s.validate()
