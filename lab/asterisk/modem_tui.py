"""Textual dashboard. UI never runs in a DSP worker."""
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, VerticalScroll, Vertical
from textual.geometry import Region
from textual.screen import ModalScreen, Screen
from textual.strip import Strip
from textual.widgets import Button, DataTable, Footer, Input, Label, Select, Static

def serial_backend_choices(platform=None):
    import sys
    platform=platform or sys.platform
    if platform=='win32':return ('tcp','rfc2217','pipe','com')
    if platform.startswith('linux'):return ('driver','pty','tcp','rfc2217','device')
    return ('pty','tcp','rfc2217','device')

class AsciiBuffer:
    def __init__(self,limit=1000): self.lines=[''];self.limit=limit
    def feed(self,data):
        for byte in data:
            if byte==13: self.cursor=0
            elif byte==10: self.lines.append('');self.cursor=0
            elif byte in (8,127):
                self.cursor=max(0,getattr(self,'cursor',len(self.lines[-1]))-1)
                self.lines[-1]=self.lines[-1][:self.cursor]+self.lines[-1][self.cursor+1:]
            else:
                text=(' '* (8-getattr(self,'cursor',len(self.lines[-1]))%8) if byte==9 else
                      chr(byte) if 32<=byte<127 else f'<{byte:02X}>')
                position=getattr(self,'cursor',len(self.lines[-1]))
                self.lines[-1]=self.lines[-1][:position]+text+self.lines[-1][position+len(text):]
                self.cursor=position+len(text)
            if len(self.lines)>self.limit: del self.lines[:-self.limit]
            if len(self.lines[-1])>4096: self.lines[-1]=self.lines[-1][-4096:];self.cursor=len(self.lines[-1])
        return '\n'.join(self.lines)

class Confirm(ModalScreen):
    def __init__(self,text,callback):super().__init__();self.text=text;self.callback=callback
    def compose(self):
        with Vertical(id='confirm-window'):
            yield Static('+-- CONFIRM ----------------------------------------------------------+')
            yield Label(self.text)
            with Horizontal():yield Button('Confirm',id='yes',variant='warning');yield Button('Cancel',id='no')
            yield Static('+-----------------------------------------------------------------------+')
    def on_button_pressed(self,event):
        event.stop()
        self.dismiss()
        if event.button.id=='yes':self.callback()

class TelephonySetupScreen(ModalScreen):
    """Small per-modem Asterisk setup flow; account secrets stay in the profile."""
    BINDINGS=[('escape','back','Back')]
    FIELDS=(('host','PBX host'),('port','SIP port'),('context','Call context'),
            ('transport','Transport'),('asterisk_dir','Asterisk config dir'))
    def __init__(self,ident):super().__init__();self.ident=ident;self.account={}
    def compose(self):
        with Vertical(id='provision-window'):
            yield Static(f'{self.ident.upper()}  /  ASTERISK SETUP',id='provision-title')
            yield Static('Account credentials stay in this modem profile.',id='provision-note')
            yield Static('Checking saved SIP account…',id='provision-account')
            for name,label in self.FIELDS:
                with Horizontal(classes='field'):
                    yield Label(label)
                    yield Input(id=name,placeholder=label)
            with Horizontal():
                yield Button('SIP settings',id='sip')
                yield Button('Refresh',id='refresh')
                yield Button('List contexts',id='contexts')
                yield Button('Save map',id='save-map')
                yield Button('Preview',id='preview')
            with Horizontal():
                yield Button('Apply to Asterisk',id='apply',variant='warning')
                yield Button('Check link',id='check')
                yield Button('Rollback last change',id='rollback')
                yield Button('Close',id='close')
            yield Static('Save SIP user, password and registrar in SIP Settings first.',id='provision-status')
    def on_mount(self):
        self.load_existing_map()
        self.refresh_account()
    def load_existing_map(self):
        import json
        from pathlib import Path
        path=self.app.supervisor.path.parent/'telephony-map.json'
        if not path.is_file():
            defaults={'host':'','port':'5060','context':'','transport':'udp-transport','asterisk_dir':''}
            for name,value in defaults.items():self.query_one('#'+name,Input).value=value
            return
        try:
            saved=json.loads(path.read_text(encoding='utf-8'))
            if not isinstance(saved,dict):raise ValueError('saved map must be an object')
            pbx=saved.get('pbx',{})
            if not isinstance(pbx,dict):raise ValueError('saved PBX settings must be an object')
            values={'host':pbx.get('host',''),'port':str(pbx.get('port',5060)),
                    'context':pbx.get('context','from-internal'),
                    'transport':pbx.get('transport','udp-transport'),
                    'asterisk_dir':pbx.get('config_dir','')}
            for name,value in values.items():self.query_one('#'+name,Input).value=str(value)
        except (OSError,ValueError,TypeError):
            self.query_one('#provision-status',Static).update('Saved telephony map is unreadable; repair it before continuing.')
    def refresh_account(self):
        from modem_provisioning import read_saved_network_profile
        profile_error=None
        try:
            net=read_saved_network_profile(self.app.supervisor.path,self.ident)
        except ValueError as exc:
            net={}
            profile_error=str(exc)
        user=str(net.get('102','')).strip()
        registrar=str(net.get('104','')).strip()
        password=str(net.get('103',''))
        if profile_error:
            state=profile_error
        elif user and password and registrar:
            state=f'Saved SIP account {user}  /  registrar {registrar}'
        else:
            state='SIP account incomplete. Set user, password and registrar in SIP Settings, then save profile.'
        self.query_one('#provision-account',Static).update(state)
        if registrar:
            host,sep,port=registrar.rpartition(':')
            self.query_one('#host',Input).value=host if sep and port.isdigit() else registrar
            if sep and port.isdigit():self.query_one('#port',Input).value=port
    def _mapping(self):
        import json
        from pathlib import Path
        host=self.query_one('#host',Input).value.strip()
        try:port=int(self.query_one('#port',Input).value)
        except ValueError as exc:raise ValueError('SIP port must be a number from 1 to 65535') from exc
        if not host or not 1<=port<=65535:raise ValueError('Enter a PBX host and SIP port')
        context=self.query_one('#context',Input).value.strip()
        if not context:raise ValueError('Enter an existing Asterisk dialplan context that you have reviewed')
        transport=self.query_one('#transport',Input).value.strip()
        config_dir=self.query_one('#asterisk_dir',Input).value.strip()
        path=self.app.supervisor.path.parent/'telephony-map.json'
        if path.is_file():
            current=json.loads(path.read_text(encoding='utf-8'))
            if not isinstance(current,dict):raise ValueError('Saved telephony map must contain an object')
            if current.get('schema')!=1:raise ValueError('Unsupported telephony map version')
            pbx=current.get('pbx',{})
            bindings=current.get('bindings',[])
            if not isinstance(pbx,dict):raise ValueError('Saved PBX settings are malformed')
            if not isinstance(bindings,list) or any(not isinstance(item,dict) for item in bindings):
                raise ValueError('Saved modem bindings are malformed')
            new_pbx=dict(type='asterisk',host=host,port=port,context=context,transport=transport)
            if config_dir:new_pbx['config_dir']=config_dir
            if bindings and {k:pbx.get(k) for k in ('type','host','port','context','transport')} != {
                    k:new_pbx.get(k) for k in ('type','host','port','context','transport')}:
                raise ValueError('This map already targets another Asterisk setup; keep its binding and use a separate map for this PBX.')
        else:
            current={'schema':1,'pbx':{},'bindings':[]}
            new_pbx=dict(type='asterisk',host=host,port=port,context=context,transport=transport)
            if config_dir:new_pbx['config_dir']=config_dir
            bindings=[]
        bindings=list(current.get('bindings',[]))
        if not any(item.get('modem')==self.ident for item in bindings):bindings.append({'modem':self.ident})
        return path,dict(schema=1,pbx=new_pbx,bindings=bindings)
    def save_map(self):
        import tempfile
        from pathlib import Path
        from modem_storage import atomic_json
        from modem_provision import adapter_for, build_provision_request
        path,mapping=self._mapping()
        # Validate the profile against this PBX target before replacing the
        # durable map; the temporary map contains no secrets.
        with tempfile.TemporaryDirectory(prefix='el-modem-map-',dir=path.parent) as tempdir:
            temporary=Path(tempdir)/'map.json'
            atomic_json(temporary,mapping)
            adapter_for(mapping['pbx']['type'])
            build_provision_request(self.app.supervisor.path,temporary)
        atomic_json(path,mapping)
        self.query_one('#provision-status',Static).update('Map saved privately. Preview or apply to update Asterisk.')
        return mapping
    async def plan_current_map(self):
        import asyncio
        import tempfile
        from pathlib import Path
        from modem_storage import atomic_json
        from modem_provision import adapter_for, build_provision_request
        path,mapping=self._mapping()
        config_dir=self.query_one('#asterisk_dir',Input).value.strip()
        target=Path(config_dir).expanduser().resolve() if config_dir else None
        with tempfile.TemporaryDirectory(prefix='el-modem-map-',dir=path.parent) as tempdir:
            temporary=Path(tempdir)/'map.json'
            atomic_json(temporary,mapping)
            adapter=adapter_for(mapping['pbx']['type'])
            request=build_provision_request(self.app.supervisor.path,temporary,target)
            plan=await asyncio.to_thread(adapter.plan,request)
            if not self.is_mounted:return None
            # Return only the safe summary/target outside the temporary map's
            # lifetime. The secret-bearing plan artifacts are not needed here.
            return mapping,plan.adapter_id,plan.target_id,plan.summary,plan.warnings
    async def list_contexts(self):
        import asyncio
        from pathlib import Path
        from modem_provision import _defined_dialplan_contexts
        try:
            directory_text=self.query_one('#asterisk_dir',Input).value.strip()
            if not directory_text:raise ValueError('Enter the Asterisk config directory first')
            dialplan=Path(directory_text).expanduser().resolve()/'extensions.conf'
            self.query_one('#provision-status',Static).update('Reading statically included dialplan contexts…')
            contexts=await asyncio.to_thread(_defined_dialplan_contexts,dialplan)
            if not self.is_mounted:return
            if not contexts:message='No static contexts found in extensions.conf or its includes.'
            else:message='Review one of these existing contexts, then enter it above: '+', '.join(sorted(contexts))
            self.query_one('#provision-status',Static).update(message)
        except (ValueError,OSError,TypeError) as exc:
            if self.is_mounted:self.query_one('#provision-status',Static).update(str(exc))
    def apply_map(self):
        import json
        from pathlib import Path
        from modem_storage import atomic_json
        from modem_provision import adapter_for, build_provision_request
        try:
            config_dir=self.query_one('#asterisk_dir',Input).value.strip()
            if not config_dir:raise ValueError('Enter the Asterisk config directory before applying')
            directory=Path(config_dir).expanduser().resolve()
            map_path=self.app.supervisor.path.parent/'telephony-map.json'
            if map_path.is_symlink():raise ValueError('Telephony map must not be a symlink')
            previous_map=json.loads(map_path.read_text(encoding='utf-8')) if map_path.is_file() else None
            mapping=self.save_map()
            adapter=adapter_for(mapping['pbx']['type'])
            try:
                plan=adapter.plan(build_provision_request(self.app.supervisor.path,map_path,directory))
                backups=adapter.apply(plan)
            except Exception as apply_error:
                try:
                    if previous_map is None:map_path.unlink(missing_ok=True)
                    else:atomic_json(map_path,previous_map)
                except (OSError,TypeError,ValueError) as restore_error:
                    raise RuntimeError(
                        f'PBX apply failed ({apply_error}); restoring the previous telephony map also failed '
                        f'({restore_error}). Check both the map and Asterisk files before retrying.') from apply_error
                if isinstance(apply_error,PermissionError):
                    self.query_one('#provision-status',Static).update(
                        'Asterisk config is not writable by this user. Previous map restored. Keep the TUI unprivileged; '
                        'run the documented `el-modem provision apply` command with administrator rights.')
                    return
                raise
            backup_text=(' Backups: '+', '.join(path.name for path in backups)) if backups else ''
            self.query_one('#provision-status',Static).update(
                'Asterisk files updated. Review, then reload PJSIP: asterisk -rx "pjsip reload".'+backup_text)
        except (ValueError,OSError,TypeError,RuntimeError) as exc:
            if self.is_mounted:self.query_one('#provision-status',Static).update(str(exc))
    async def check_link(self):
        import asyncio
        import tempfile
        from pathlib import Path
        from modem_storage import atomic_json
        from modem_provision import adapter_for, build_provision_request, load_plan_inputs
        try:
            map_path,mapping=self._mapping()
            directory_text=self.query_one('#asterisk_dir',Input).value.strip()
            if not directory_text:raise ValueError('Enter the Asterisk config directory before checking')
            directory=Path(directory_text).expanduser().resolve()
            adapter=adapter_for(mapping['pbx']['type'])
            self.query_one('#provision-status',Static).update('Checking current form values against PBX; saved map will not change…')
            with tempfile.TemporaryDirectory(prefix='el-modem-check-',dir=map_path.parent) as tempdir:
                temporary=Path(tempdir)/'map.json'
                atomic_json(temporary,mapping)
                request=build_provision_request(self.app.supervisor.path,temporary,directory)
                plan=await asyncio.to_thread(adapter.plan,request)
                if not self.is_mounted:return
                report=await asyncio.to_thread(adapter.check,plan,live=True)
                if not self.is_mounted:return
                details=['mapped PBX resources: '+('consistent' if report.consistent else 'inconsistent')]
                details.extend(report.details)
                details.extend([f'{modem}: {status}' for modem,status in report.registrations])
                details.extend([f'{modem} loaded endpoint: {status}' for modem,status in report.runtime])
                _,_,endpoints=load_plan_inputs(self.app.supervisor.path,temporary)
                account=next(item for item in endpoints if item['modem']==self.ident)
                registrations=dict(report.registrations)
                runtime=dict(report.runtime)
            if self.ident in self.app.supervisor.workers:
                self.query_one('#provision-status',Static).update('Checking live modem account, PBX endpoint and contact…')
                self.app.command(self.ident,'settings',
                    lambda rows:self.finish_live_check(rows,details,registrations,runtime,account))
            else:
                details.append(f'{self.ident} modem worker is stopped; live modem registration unavailable')
                self.query_one('#provision-status',Static).update('  |  '.join(details))
        except (ValueError,OSError,TypeError) as exc:
            if self.is_mounted:self.query_one('#provision-status',Static).update(str(exc))
    def rollback_map(self):
        from pathlib import Path
        from modem_provision import adapter_for
        from modem_provisioning import ProvisionTarget
        try:
            directory_text=self.query_one('#asterisk_dir',Input).value.strip()
            if not directory_text:raise ValueError('Enter the Asterisk config directory before rollback')
            directory=Path(directory_text).expanduser().resolve()
            target=ProvisionTarget('asterisk',str(directory),{'config_dir':str(directory)})
            try:
                restored=adapter_for('asterisk').rollback(target)
            except PermissionError:
                self.query_one('#provision-status',Static).update(
                    'Asterisk config is not writable by this user. Keep the TUI unprivileged; '
                    'run `el-modem provision rollback` with administrator rights.')
                return
            if restored:
                message='Restored '+', '.join(path.name for path in restored)+'. Review, then reload PJSIP.'
            else:
                message='No files needed restoring; the latest El-Modem transaction was already at its prior state.'
            self.query_one('#provision-status',Static).update(message)
        except (ValueError,OSError,TypeError) as exc:
            self.query_one('#provision-status',Static).update(str(exc))
    def finish_live_check(self,rows,details,registrations,runtime,account):
        from textual.css.query import NoMatches
        try:status=self.query_one('#provision-status',Static)
        except NoMatches:return
        active={item['name']:str(item['value']) for item in rows}
        user_match=active.get('sip.user','')==account['username']
        registrar_match=active.get('sip.registrar','').strip().casefold()==account['registrar'].strip().casefold()
        password_set=bool(active.get('sip.password',''))
        modem_registration=self.app.supervisor.states.get(self.ident,{}).get('registration','unknown')
        pbx_registration=registrations.get(self.ident,'not queried')
        pbx_runtime=runtime.get(self.ident,'not queried')
        if user_match and registrar_match and password_set:
            details.append(f'{self.ident} active SIP username/registrar match saved profile; password is set but masked, so value equality is not checked')
        else:
            details.append(f'{self.ident} active SIP username/registrar/password presence DIFFERS from saved profile')
        details.append(f'{self.ident} modem: {modem_registration}; PBX: {pbx_registration}; loaded endpoint: {pbx_runtime}')
        if (user_match and registrar_match and password_set and modem_registration=='registered'
                and pbx_registration.startswith('registered contact present (')
                and pbx_runtime=='runtime endpoint matches'):
            details.append('saved profile, active SIP identity, loaded PBX endpoint, and registration states agree; password values remain masked and are not compared')
        else:
            details.append('end-to-end registration consistency is not confirmed')
        status.update('  |  '.join(details))
    async def preview_plan(self):
        try:
            planned=await self.plan_current_map()
            if planned is None:return
            mapping,adapter_id,target,summary,warnings=planned
            self.query_one('#provision-status',Static).update(
                f'Plan: {adapter_id} at {target or "config directory not set"}: '
                + '  |  '.join(summary)+('  |  '+'  |  '.join(warnings) if warnings else ''))
        except (ValueError,OSError,TypeError) as exc:
            if self.is_mounted:self.query_one('#provision-status',Static).update(str(exc))
    async def on_button_pressed(self,event):
        event.stop()
        if event.button.id=='close':self.action_back()
        elif event.button.id=='refresh':self.refresh_account()
        elif event.button.id=='sip':
            from modem_setup import SetupScreen               # the editor opens on Phone line, this modem
            self.app.push_screen(SetupScreen(self.app.supervisor.toml,self.ident))
        elif event.button.id=='save-map':
            try:self.save_map()
            except (ValueError,OSError,TypeError) as exc:self.query_one('#provision-status',Static).update(str(exc))
        elif event.button.id=='preview':await self.preview_plan()
        elif event.button.id=='contexts':await self.list_contexts()
        elif event.button.id=='apply':
            self.app.push_screen(Confirm('Update only El-Modem managed PJSIP resources?',self.apply_map))
        elif event.button.id=='check':await self.check_link()
        elif event.button.id=='rollback':
            self.app.push_screen(Confirm('Restore the last El-Modem change if PBX files are unchanged?',self.rollback_map))
    def action_back(self):self.app.pop_screen()

class TerminalScreen(Screen):
    BINDINGS=[Binding('f10','close','Release terminal',priority=True),Binding('f9','hangup','Hang up',priority=True)]
    def __init__(self,ident):super().__init__();self.ident=ident;self.buffer=AsciiBuffer();self.typed=''
    def compose(self):
        yield Static('EL-MODEM // ASCII TERMINAL     F9 HANGUP   F10 RELEASE   Ctrl-C BREAK',id='term-head')
        with VerticalScroll(id='terminal'):
            yield Static('',id='terminal-output')
        with Horizontal(id='term-entry'):
            yield Static('DTE >',id='term-label')
            yield Input(placeholder='Type to modem; Enter sends CR',id='term-input')
        yield Footer()
    def data(self,data):
        self.query_one('#terminal-output',Static).update(self.buffer.feed(data))
        self.query_one('#terminal',VerticalScroll).scroll_end(animate=False)
    def on_mount(self):
        # Claim DTE focus as soon as the screen mounts, then reassert it after
        # layout. On slower event loops the first rendered frame can otherwise
        # leave focus on the scroll pane long enough for an initial key to be
        # lost or handled by the dashboard.
        self.focus_input()
        self.call_after_refresh(self.focus_input)
    def focus_input(self):
        """Set DTE focus after the screen is laid out so the first key is not lost."""
        self.query_one('#term-input',Input).focus()
    def action_send_control(self, byte):
        self.app.command(self.ident,'terminal.write',None,hex=bytes([byte]).hex())
    async def on_key(self,event):
        mapping={'tab':9,'escape':27,'ctrl+space':0}
        byte=mapping.get(event.key)
        if event.key.startswith('ctrl+') and len(event.key)==6 and 'a'<=event.key[-1]<='z':byte=ord(event.key[-1])-96
        if byte is not None:
            event.stop();event.prevent_default()
            self.app.command(self.ident,'terminal.write',None,hex=bytes([byte]).hex())
    def on_input_changed(self,event):
        # Printable keys are sent immediately; this line is the local DTE echo
        # and editing surface, fixed below the scrolling receive display.
        value=event.value
        if value.startswith(self.typed):
            added=value[len(self.typed):]
            for char in added:
                if ord(char)<128:self.app.command(self.ident,'terminal.write',None,hex=char.encode('ascii').hex())
        elif self.typed.startswith(value):
            for _ in range(len(self.typed)-len(value)):self.app.command(self.ident,'terminal.write',None,hex=b'\x08'.hex())
        else:
            # An edit inside the line is represented as a backspace-and-retype
            # sequence on the DTE, which is the closest useful serial behavior.
            for _ in range(len(self.typed)):self.app.command(self.ident,'terminal.write',None,hex=b'\x08'.hex())
            for char in value:
                if ord(char)<128:self.app.command(self.ident,'terminal.write',None,hex=char.encode('ascii').hex())
        self.typed=value
    def on_input_submitted(self,event):
        self.app.command(self.ident,'terminal.write',None,hex=b'\r'.hex())
        self.typed=''
        self.query_one('#term-input',Input).value=''
    def action_hangup(self):self.app.destructive(self.ident,lambda:self.app.command(self.ident,'hangup'))
    def action_close(self):self.app.command(self.ident,'terminal.close',lambda _:self.app.pop_screen())


class DialPrompt(ModalScreen):
    """F2: one line for the number, Enter dials, Esc cancels. The last number is offered as the placeholder and
    Enter on an empty line redials it. It used to be pre-filled, and typing appended to it, so "105" became the last
    PSTN number with 105 on the end."""
    BINDINGS=[Binding('escape','cancel','Cancel')]
    def __init__(self,number,callback):super().__init__();self.number=number;self.callback=callback
    def compose(self):
        with Vertical(id='dial-window'):
            yield Static('DIAL  number, then Enter; Esc cancels',id='dial-title')
            hint=f'Enter alone redials {self.number}' if self.number else 'number or extension'
            yield Input('',id='dial-number',placeholder=hint)
    def on_mount(self):self.query_one('#dial-number',Input).focus()
    def on_input_submitted(self,event):
        number=event.value.strip() or self.number
        self.dismiss()
        if number:self.callback(number)
    def action_cancel(self):self.dismiss()

class TextPanel(ModalScreen):
    BINDINGS=[Binding('escape,f10,enter,q,f1','dismiss_panel','Close')]
    def __init__(self,title,rows,width=78):super().__init__();self.title_text=title;self.rows=rows;self.width=width
    def compose(self):
        from modem_dashboard import frame
        yield Static(frame(self.title_text,self.rows,self.width),id='text-panel')
    def action_dismiss_panel(self):self.dismiss()

class ListScreen(Screen):
    """F6 call history and F7 event log, full screen. Esc goes back."""
    BINDINGS=[Binding('escape,f10,f6,f7','app.pop_screen','Back')]
    def __init__(self,title,rows):super().__init__();self.title_text=title;self.rows=rows
    def compose(self):yield Static('',id='view')
    def on_mount(self):self.redraw()
    def on_resize(self,event):self.redraw()
    def redraw(self):
        from datetime import datetime
        from modem_dashboard import render_list
        self.query_one('#view',Static).update(render_list(self.title_text,self.rows,datetime.now(),
                                                          self.size.width or 80,self.size.height or 25))

class Page(Static):
    """The dashboard's page: a grid of cells as large as the screen. Only rows that look different are drawn again and
    sent to the terminal, which may be at the end of a serial line or SSH: most of the time that is the clock's row."""
    grid=None
    def show(self,grid):
        rows,resized=grid.changed(self.grid),self.grid is None or (grid.w,grid.h)!=(self.grid.w,self.grid.h)
        self.grid=grid
        if resized:self.refresh()
        elif rows:self.refresh(*(Region(0,r,grid.w,1) for r in rows))
    @property
    def renderable(self):return self.grid.text() if self.grid is not None else ''
    def render_line(self,y):
        width,style=self.size.width,self.rich_style
        if self.grid is None or y>=self.grid.h:return Strip.blank(width,style)
        row=self.grid.line(y)
        return Strip(row.render(self.app.console),row.cell_len).apply_style(style).adjust_cell_length(width,style)

class ModemApp(App):
    """The dashboard. One modem: its front panel. Two or more: a rack of nodes, and Enter opens a node's front
    panel. It shows state and acts on calls; F8 leads to configuration."""
    TITLE='EL-MODEM'
    CSS='''
    Screen { background: #080d08; color: #c4d7b2; }
    Footer { background: #152315; color: #b9ca9d; }
    #view { width: 1fr; height: 1fr; }
    #setup-menu, #text-panel { width: auto; height: auto; background: #101810; }
    #dial-window { width: 50; height: auto; padding: 1 2; border: ascii $warning; background: #101810; }
    #dial-title { height: 1; color: #f3c969; }
    #dial-number { height: 3; }
    #term-head { height: 3; padding: 0 1; color: #f3c969; border: ascii $success; }
    #terminal { height: 1fr; border: ascii $success; padding: 0 1; color: #c4d7b2; }
    #terminal-output { width: 1fr; height: auto; color: #c4d7b2; }
    #term-entry { height: 3; margin-top: 1; border: ascii $warning; background: #101810; }
    #term-label { width: 7; height: 1; padding: 0 1; color: #f3c969; }
    #term-input { width: 1fr; height: 1; border: none; background: #101810; color: #f3c969; }
    ModalScreen { align: center middle; background: #000000 75%; }
    #settings-window, #instance-window, #confirm-window, #provision-window { width: 86%; max-width: 96; max-height: 90%; padding: 1 2; border: ascii $warning; background: #101810; }
    #settings-title, #instance-title { height: 1; color: #f3c969; text-style: bold; }
    #settings-toolbar { height: 3; margin: 1 0 0 0; }
    #category-label { width: 8; height: 3; content-align: left middle; color: #8fa17e; }
    #category { width: 1fr; height: 3; }
    #settings-window DataTable { height: 1fr; border: none; background: #101810; }
    #settings-window DataTable > .datatable--header { color: #8fa17e; }
    #field-editor { height: 3; margin-top: 1; }
    #value-label { width: 18; height: 3; content-align: left middle; color: #f3c969; }
    #settings-window #value { width: 1fr; }
    #field-status { height: 1; color: #8fa17e; }
    # Textual's Input draws a tall border. At height 1 both rows are border and
    # the text has nowhere to render, so the field looked empty and untypable.
    #settings-window Input, #instance-window Input { height: 3; }
    #instance-window .field { height: 3; }
    #instance-note { height: 1; color: #8fa17e; }
    #instance-window .field Label { width: 18; content-align: left middle; }
    #instance-window .field Input, #instance-window .field Select { width: 1fr; }
    #instance-window .field Select { height: 3; }
    #instance-window { overflow-y: auto; }
    #provision-title { height: 1; color: #f3c969; text-style: bold; }
    #provision-note, #provision-account { height: 1; color: #8fa17e; }
    #provision-status { height: auto; max-height: 4; color: #8fa17e; }
    #provision-window { overflow-y: auto; }
    #provision-window .field { height: 3; }
    #provision-window .field Label { width: 18; content-align: left middle; color: #f3c969; }
    #provision-window .field Input { width: 1fr; height: 3; }
    #provision-window Button, #settings-window Button, #instance-window Button, #confirm-window Button { margin: 0 1; }
    '''
    BINDINGS=[Binding('ctrl+c','interrupt',show=False,priority=True),
              Binding('f1,question_mark','help','Help'),Binding('f2,d','dial','Dial'),
              Binding('f3,a','answer','Answer'),Binding('f4,b','busy','Busy'),
              Binding('f5,t','terminal','Terminal'),Binding('f6,c','calls','Calls'),Binding('f7,l','log','Log'),
              Binding('f8,s','setup','Setup'),Binding('f9,h','hangup','Hang up'),Binding('f10,escape','back','Back'),
              Binding('q','quit_checked','Quit'),Binding('p','power','Power'),Binding('n','create','New modem'),
              Binding('enter','open','Open'),Binding('up,k','move(-1)',show=False),Binding('down,j','move(1)',show=False),
              Binding('left,pageup','flip(-1)',show=False),Binding('right,pagedown','flip(1)',show=False),
              ]+[Binding(str(i),f'pick({i})',show=False) for i in range(1,10)]
    def __init__(self,supervisor):
        super().__init__();self.supervisor=supervisor;self.callbacks={}
        self.selected_ident=None;self.panel_open=False;self.shows=None
    @property
    def selected_row(self):
        """The selection is a modem, not a row: adding or removing another modem never moves it to a neighbour."""
        ids=[s.id for s in self.supervisor.specs]
        if self.selected_ident not in ids:
            self.selected_ident=ids[0] if ids else None
        return ids.index(self.selected_ident) if self.selected_ident in ids else 0
    @selected_row.setter
    def selected_row(self,row):
        ids=[s.id for s in self.supervisor.specs]
        self.selected_ident=ids[max(0,min(len(ids)-1,row))] if ids else None
    def compose(self):yield Page('',id='view')
    def on_mount(self):
        self.dashboard=self.screen
        self.view=self.query_one('#view',Page)
        self.set_interval(.1,self.tick);self.tick()
        self.call_after_refresh(self.offer_first_run)
    FIRST_RUN=True          # tests of the dashboard itself turn the first-run wizard off
    def offer_first_run(self,ident=None):
        """A modem nobody has set up (no line, nothing saved): el-modem setup's first run, once per start."""
        if not self.FIRST_RUN:return
        if getattr(self.supervisor,'mode','json')!='toml' or not self.supervisor.toml.exists():return
        import config_file
        from modem_setup import WizardScreen,needs_first_run
        ident=ident or self.selected()
        if ident is None or ident in getattr(self,'_first_run_offered',set()):return
        self._first_run_offered=getattr(self,'_first_run_offered',set())|{ident}
        try:config=config_file.load(self.supervisor.toml)
        except (OSError,ValueError):return
        if needs_first_run(config,ident):
            self.push_screen(WizardScreen(self.supervisor.toml,ident,on_done=self.after_first_run))
    def after_first_run(self,ident,saved):
        """Its line and port changed: a running modem restarts to take them up."""
        if not saved:return
        if ident in self.supervisor.workers:
            def restart():
                self.supervisor.stop(ident);self.supervisor.start(ident)
            self.guard(restart)
        self.notify(f'{ident} set up')
    def on_resize(self,event):
        if getattr(self,'view',None) is not None and self.view.is_mounted:self.call_after_refresh(self.redraw)
    # The dashboard's own keys. On any other screen (a dialog, the terminal, a list) they are not commands: a letter
    # typed there must not switch a modem off. Other actions, such as a list's Esc (app.pop_screen), still run.
    DASHBOARD_ACTIONS=frozenset({'help','dial','busy','answer','terminal','calls','log','setup','hangup','back',
                                 'quit_checked','power','create','open','move','flip','pick'})
    def check_action(self,action,parameters):
        if action not in self.DASHBOARD_ACTIONS:return True
        return self.screen is getattr(self,'dashboard',self.screen)
    # --------------------------------------------------------------- model
    def nodes(self):
        from modem_dashboard import Node
        out=[]
        for i,spec in enumerate(self.supervisor.specs,1):
            node=Node.from_supervisor(i,spec,self.supervisor.states.get(spec.id),spec.id in self.supervisor.workers,
                                      self.supervisor.calls(spec.id))
            node.name=self.supervisor.shown_name(spec);out.append(node)
        return out
    @property
    def multi(self):return len(self.supervisor.specs)>1
    def selected(self):
        if not self.supervisor.specs:raise ValueError('add a modem first (N)')
        return self.supervisor.specs[self.selected_row].id
    def guard(self,action):
        try:action()
        except (ValueError,OSError) as exc:self.notify(str(exc),severity='error')
    # --------------------------------------------------------------- worker traffic and drawing
    def command(self,ident,action,callback=None,**fields):
        try:
            request=self.supervisor.request(ident,action,**fields);self.callbacks[request]=(callback,__import__('time').monotonic()+5)
        except (ValueError,OSError,BufferError) as exc:self.notify(str(exc),severity='error')
    def tick(self):
        import time
        self.supervisor.poll()
        for request,(callback,deadline) in list(self.callbacks.items()):
            response=self.supervisor.responses.pop(request,None)
            if response is not None:
                del self.callbacks[request]
                if response['ok']:
                    if callback:callback(response.get('value'))
                else:self.notify(response['error'],severity='error')
            elif time.monotonic()>deadline:
                del self.callbacks[request];self.notify('Worker request timed out',severity='error')
        for ident,data in self.supervisor.events:
            if isinstance(self.screen,TerminalScreen) and self.screen.ident==ident:self.screen.data(bytes.fromhex(data))
        self.supervisor.events.clear()
        self.redraw()
    def redraw(self):
        from datetime import datetime
        from modem_dashboard import draw_panel,draw_rack,draw_welcome
        view=getattr(self,'view',None)
        if view is None or not view.is_mounted:return
        w,h=self.dashboard.size.width or 80,self.dashboard.size.height or 25
        now=datetime.now();nodes=self.nodes();log=list(self.supervisor.log)
        layout=getattr(self.supervisor,'display',{}).get('lamps','classic')
        rack=self.multi and not self.panel_open
        shows=(now.replace(microsecond=0),w,h,layout,rack,self.selected_row,len(log),log[-1:],[n.shown() for n in nodes])
        if shows==self.shows:return             # ten times a second, and most times nothing on it is new
        self.shows=shows
        if not nodes:view.show(draw_welcome(now,w,h))
        elif rack:view.show(draw_rack(nodes,self.selected_row,log,now,w,h,layout))
        else:view.show(draw_panel(nodes[self.selected_row],log,now,w,h,len(nodes) if self.multi else None,layout))
    # --------------------------------------------------------------- navigation
    def action_move(self,step):
        if self.multi and not self.panel_open:
            self.selected_row=self.selected_row+step;self.redraw()
    def action_flip(self,step):
        if self.multi:self.selected_row=(self.selected_row+step)%len(self.supervisor.specs);self.redraw()
    def action_pick(self,number):
        if self.multi and number<=len(self.supervisor.specs):self.selected_row=number-1;self.redraw()
    def action_open(self):
        if self.multi:self.panel_open=True;self.redraw()
    def action_back(self):
        if self.multi and self.panel_open:self.panel_open=False;self.redraw()
        else:self.action_quit_checked()
    # --------------------------------------------------------------- acting on the selected modem
    def action_dial(self):
        def ask():
            ident=self.selected()
            state=self.supervisor.states.get(ident,{})
            if state.get('state')!='idle':raise ValueError('the modem is not idle')
            if state.get('owner') in ('external','dashboard'):raise ValueError('a terminal program holds the port; dial from there')
            last=(list(self.supervisor.calls(ident)) or [{}])[-1].get('number','') if self.supervisor.calls(ident) else ''
            self.push_screen(DialPrompt(last,lambda number:self.command(ident,'dial',number=number)))
        self.guard(ask)
    def action_busy(self):
        def toggle():
            ident=self.selected()
            if self.supervisor.states.get(ident,{}).get('state') not in ('idle','busy'):raise ValueError('a call is in progress')
            self.command(ident,'busy')
        self.guard(toggle)
    def action_answer(self):
        self.guard(lambda:self.command(self.selected(),'answer'))
    def action_hangup(self):
        def hang():
            ident=self.selected()
            if self.supervisor.states.get(ident,{}).get('state') not in ('connected','dialing','ringing'):
                raise ValueError('no call to hang up')
            self.push_screen(Confirm('Hang up the call?',lambda:self.command(ident,'hangup')))
        self.guard(hang)
    def action_power(self):self.guard(self.toggle_selected)
    def toggle_selected(self):
        ident=self.selected()
        if ident in self.supervisor.workers:self.destructive(ident,lambda:self.supervisor.stop(ident))
        else:self.supervisor.start(ident)
    def action_terminal(self):
        def open_terminal():
            ident=self.selected()
            self.command(ident,'terminal.open',lambda _:self.push_screen(TerminalScreen(ident)))
        self.guard(open_terminal)
    def action_calls(self):
        from datetime import datetime
        from modem_dashboard import call_rows
        def show():
            now=datetime.now()
            if self.multi and not self.panel_open:
                tagged=sorted(((c,i) for i,spec in enumerate(self.supervisor.specs,1)
                               for c in self.supervisor.calls(spec.id)),key=lambda x:x[0].get('wall') or 0)
                node_of={id(c):i for c,i in tagged}
                rows=call_rows([c for c,_ in tagged],now,number=lambda c:node_of.get(id(c),''))
            else:
                rows=call_rows(list(self.supervisor.calls(self.selected())),now)
            self.push_screen(ListScreen('Call history',rows[::-1]))
        self.guard(show)
    def action_log(self):
        from modem_dashboard import log_rows
        def show():
            entries=list(self.supervisor.log)
            if self.multi and not self.panel_open:
                rows=log_rows(entries,{s.id:i for i,s in enumerate(self.supervisor.specs,1)})
            else:
                ident=self.selected();rows=log_rows([e for e in entries if e[1]==ident])
            self.push_screen(ListScreen('Event log',rows))
        self.guard(show)
    def action_setup(self):
        """F8: the settings editor (el-modem setup) on the selected modem; Esc comes back to the dashboard."""
        def show():
            from modem_setup import SetupScreen
            ident=self.selected()
            self.push_screen(SetupScreen(self.supervisor.toml,ident,
                                         pbx=lambda modem:self.push_screen(TelephonySetupScreen(modem)),
                                         remove=self.remove_from_setup))
        self.guard(show)
    def remove_from_setup(self,ident,done):
        def remove():
            self.supervisor.remove(ident);done()
        self.destructive(ident,remove)
    def action_help(self):
        from modem_dashboard import help_rows
        self.push_screen(TextPanel('Help',help_rows(),min(78,max(40,self.size.width-2))))
    def action_telephony_setup(self):self.push_screen(TelephonySetupScreen(self.selected()))
    def remove_selected(self):self.remove_modem(self.selected())
    def remove_modem(self,ident):self.destructive(ident,lambda:self.supervisor.remove(ident))
    def action_create(self):
        # N: a modem like the selected one (next ports, next extension, its own password to set). With no modem yet,
        # the connection dialog asks for everything.
        if self.supervisor.specs:
            import sys
            source=next(s for s in self.supervisor.specs if s.id==self.selected())
            if sys.platform=='win32' and source.serial=='pipe':
                self.add_with_port(source.id);return
            def add():
                spec,notes=self.supervisor.add_like(self.selected())
                self.selected_ident=spec.id
                self.notify(f'{spec.name} added' + (': ' + ', '.join(notes) if notes else '') + '; P switches it on')
            self.guard(add);return
        self.create_from_dialog()
    def add_with_port(self,like):
        """N on Windows: the new modem gets its own COM port, created by the driver installer if no free one exists
        (one Windows prompt), in a thread so the dashboard keeps running while the prompt waits."""
        import modem_ports
        self.notify('Adding a modem: Windows may ask to allow the El-Modem driver installer')
        def work():
            try:
                spec,notes=modem_ports.add_modem(self.supervisor,like=like)
            except (modem_ports.PortError,ValueError,OSError,TimeoutError) as exc:
                self.call_from_thread(self.notify,f'Modem not added: {exc}',severity='error');return
            def done():
                self.selected_ident=spec.id
                self.notify(f'{spec.name} added: '+', '.join(notes)+'; P switches it on')
            self.call_from_thread(done)
        self.run_worker(work,thread=True,exclusive=True,group='add-port')
    def create_from_dialog(self):
        """No modem yet: add one (ports chosen automatically) and run setup's first run on it."""
        def add():
            spec=self.supervisor.add();self.selected_ident=spec.id
            self.offer_first_run(spec.id)
        self.guard(add)
    def configure_spec(self,spec,changes):
        self.supervisor.configure(spec,changes)
    def destructive(self,ident,callback):
        state=self.supervisor.states.get(ident,{}).get('state')
        if state in ('connected','dialing','ringing'):self.push_screen(Confirm('This will end the call in progress.',callback))
        else:callback()
    def action_interrupt(self):
        if isinstance(self.screen,TerminalScreen):self.screen.action_send_control(3)
        else:self.action_quit_checked()
    def action_quit_checked(self):
        active=any(x.get('state') in ('connected','dialing','ringing') for x in self.supervisor.states.values())
        if active:self.push_screen(Confirm('Hang up all calls and exit?',self.exit))
        else:self.exit()
