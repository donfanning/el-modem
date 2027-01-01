"""Real prerequisite-driver tests; explicitly opt in after setup."""
import array
import fcntl
import os
import select
import termios
import time
import unittest
from unittest import mock
from modem_serial import DriverSerial,GET_REMOTE
from modem_serial_device import CLEAR_BREAK,SET_BREAK


class DriverOutputQueueTests(unittest.TestCase):
    def test_output_pending_includes_driver_queue_and_tty_queue(self):
        serial = object.__new__(DriverSerial)
        serial.fd = 17
        serial.pending = bytearray(b"queued")
        serial._shadow = bytearray()

        def ioctl(_fd, _request, queue, _mutate):
            queue[0] = 5
            return 0

        with mock.patch("modem_serial.fcntl.ioctl", side_effect=ioctl):
            self.assertEqual(serial.output_pending(), 11)

    def test_output_pending_reports_unknown_when_tty_query_fails(self):
        serial = object.__new__(DriverSerial)
        serial.fd = 17
        serial.pending = bytearray()
        with mock.patch("modem_serial.fcntl.ioctl", side_effect=OSError("unsupported")):
            self.assertIsNone(serial.output_pending())


@unittest.skipUnless(os.environ.get('EL_MODEM_TEST_DRIVER')=='1','requires installed patched serialsim driver')
class DriverTests(unittest.TestCase):
    def setUp(self):self.serial=DriverSerial(None);self.client=self.serial.open_terminal();time.sleep(.05)
    def tearDown(self):os.close(self.client);self.serial.close()
    def read(self,fd,timeout=.3):
        if select.select([fd],[],[],timeout)[0]:return os.read(fd,65536)
        return b''
    def test_signal_mapping_and_exclusive(self):
        self.assertEqual(self.serial.get_open_count(),1)
        with self.assertRaises(OSError):os.open(self.serial.client,os.O_RDWR|os.O_NONBLOCK|os.O_NOCTTY)
        self.serial.update_lines(True,True,True,True)
        time.sleep(.05)
        bits=array.array('I',[0]);fcntl.ioctl(self.client,termios.TIOCMGET,bits,True)
        for mask in (termios.TIOCM_CAR,termios.TIOCM_DSR,termios.TIOCM_RNG,termios.TIOCM_CTS):self.assertTrue(bits[0]&mask)
        fcntl.ioctl(self.client,termios.TIOCMBIC,array.array('I',[termios.TIOCM_DTR]))
        time.sleep(.05);self.assertFalse(self.serial.signals()['TR'])
    def test_cts_stops_client_then_preserves_payload(self):
        attrs=termios.tcgetattr(self.client);attrs[2]|=termios.CRTSCTS
        termios.tcsetattr(self.client,termios.TCSANOW,attrs)
        self.serial.update_lines(False,False,True,True,backlog=50000);time.sleep(.05)
        payload=bytes(range(128))*8;self.assertEqual(os.write(self.client,payload),len(payload))
        self.assertEqual(self.read(self.serial.fd),b'')
        self.serial.update_lines(False,False,True,True,backlog=0)
        received=b'';deadline=time.monotonic()+3
        while len(received)<len(payload) and time.monotonic()<deadline:received+=self.read(self.serial.fd)
        self.assertEqual(received,payload)
    def test_rts_stops_modem_then_preserves_payload(self):
        self.serial.update_lines(False,False,True,True)
        fcntl.ioctl(self.client,termios.TIOCMBIC,array.array('I',[termios.TIOCM_RTS]));time.sleep(.05)
        payload=b'modem-output'*30;self.serial.write(payload)
        self.assertEqual(self.read(self.client),b'')
        fcntl.ioctl(self.client,termios.TIOCMBIS,array.array('I',[termios.TIOCM_RTS]));time.sleep(.05)
        self.serial._flush()
        received=b'';deadline=time.monotonic()+3
        while len(received)<len(payload) and time.monotonic()<deadline:received+=self.read(self.client)
        self.assertEqual(received,payload)
    def service(self,length,timeout=3):
        """What the modem gets, and the BREAKs it saw."""
        data,breaks,deadline=b'',0,time.monotonic()+timeout
        while len(data)<length and time.monotonic()<deadline:
            ready=select.select([self.serial.fd],[],[],.05)[0]
            data+=self.serial.service(ready)[0];breaks+=self.serial.take_break_events()
        return data,breaks
    def mark_breaks(self):
        attrs=termios.tcgetattr(self.client);attrs[0]=attrs[0]&~(termios.IGNBRK|termios.BRKINT)|termios.PARMRK
        termios.tcsetattr(self.client,termios.TCSANOW,attrs)
    def collect(self,length,timeout=3):
        """What the terminal gets while the modem's loop runs."""
        data,deadline=b'',time.monotonic()+timeout
        while len(data)<length and time.monotonic()<deadline:
            self.serial.service([],self.serial.write_fds());data+=self.read(self.client,.02)
        return data
    def test_every_byte_value_crosses_both_ways(self):
        payload=bytes(range(256))*4+b'\xff\x00\x00\xff\xff'
        os.write(self.client,payload);self.assertEqual(self.service(len(payload)),(payload,0))
        self.serial.write(payload);self.assertEqual(self.collect(len(payload)),payload)
    def test_the_terminals_break_arrives_behind_its_data(self):
        for turn in range(20):
            text=b'before %02d '%turn*6;os.write(self.client,text)
            termios.tcdrain(self.client)
            fcntl.ioctl(self.client,SET_BREAK);time.sleep(.002)
            fcntl.ioctl(self.client,CLEAR_BREAK);os.write(self.client,b'after')
            raw,deadline=b'',time.monotonic()+2
            while len(raw)<len(text)+8 and time.monotonic()<deadline:raw+=self.read(self.serial.fd,.05)
            self.assertEqual(raw,text+b'\xff\x00\x00after')
    def test_a_break_is_an_event_not_data(self):
        os.write(self.client,b'x');termios.tcsendbreak(self.client,0);os.write(self.client,b'y')
        self.assertEqual(self.service(2),(b'xy',1))
        self.assertEqual(self.service(1,.3),(b'',0))
    def test_the_modems_break_holds_what_follows(self):
        self.mark_breaks()
        self.serial.write(b'first');self.assertEqual(self.collect(5),b'first')
        self.assertTrue(self.serial.send_break(200));self.serial.write(b'second')
        started=time.monotonic();self.assertEqual(self.collect(9),b'\xff\x00\x00second')
        self.assertGreater(time.monotonic()-started,.15)
    def test_a_break_can_overtake_or_discard_what_the_terminal_has_not_taken(self):
        self.mark_breaks()
        fcntl.ioctl(self.client,termios.TIOCMBIC,array.array('I',[termios.TIOCM_RTS]));time.sleep(.05)
        self.serial.update_lines(False,False,True,True)
        self.serial.write(b'waiting')
        self.assertTrue(self.serial.place_break_before_pending_output());self.serial.send_break(20)
        fcntl.ioctl(self.client,termios.TIOCMBIS,array.array('I',[termios.TIOCM_RTS]))
        self.assertEqual(self.collect(10),b'\xff\x00\x00waiting')
        fcntl.ioctl(self.client,termios.TIOCMBIC,array.array('I',[termios.TIOCM_RTS]));time.sleep(.05)
        self.serial.write(b'gone');self.assertTrue(self.serial.discard_output());self.assertEqual(self.serial.output_pending(),0)
        fcntl.ioctl(self.client,termios.TIOCMBIS,array.array('I',[termios.TIOCM_RTS]));time.sleep(.05)
        self.serial.write(b'new');self.assertEqual(self.collect(3),b'new')
    def test_the_terminals_speed_is_known(self):
        for baud in (1200,9600,57600,115200):
            attrs=termios.tcgetattr(self.client);attrs[4]=attrs[5]=getattr(termios,f'B{baud}')
            termios.tcsetattr(self.client,termios.TCSANOW,attrs)
            self.assertEqual(self.serial.get_dte_baud(),baud)
    def test_a_real_serial_port_sends_a_break_too(self):
        """The `device` port type, on the other end of this cable."""
        from modem_serial_device import DeviceSerial
        os.close(self.client)
        device=DeviceSerial(self.serial.client)
        try:
            self.assertTrue(device.send_break(50));device.write(b'behind')
            deadline=time.monotonic()+.3
            while time.monotonic()<deadline:device.service([],device.write_fds());time.sleep(.01)
            self.assertEqual(self.service(6),(b'behind',1))
        finally:
            device.close();self.client=self.serial.open_terminal()
    def test_dtr_and_break_keep_their_place(self):
        order=[]
        os.write(self.client,b'one');termios.tcdrain(self.client);termios.tcsendbreak(self.client,0)
        os.write(self.client,b'two');termios.tcdrain(self.client)
        fcntl.ioctl(self.client,termios.TIOCMBIC,array.array('I',[termios.TIOCM_DTR]))
        time.sleep(.02)
        for _ in range(6):
            data,dropped=self.serial.service(select.select([self.serial.fd],[],[],.02)[0])
            order+=[data] if data else [];order+=['BREAK']*self.serial.take_break_events();order+=['DTR'] if dropped else []
        self.assertEqual(order,[b'one','BREAK',b'two','DTR'])
    def test_the_last_words_before_closing_arrive_before_dtr_falls(self):
        for turn in range(20):
            text=b'goodbye %02d '%turn*20;os.write(self.client,text)
            os.close(self.client)
            got,dropped=b'',False
            while not dropped:
                data,dropped=self.serial.service(select.select([self.serial.fd],[],[],.02)[0]);got+=data
            self.assertEqual(got,text)
            self.client=self.serial.open_terminal();time.sleep(.01)
    def test_what_was_sent_before_the_call_ended_is_no_command(self):
        import threading
        for size in (5,3000,200000):                                # the last is a write the driver cannot take at once
            with self.subTest(size=size):
                self.serial.hold_input(False,True,call_up=True)
                os.set_blocking(self.client,True)
                writer=threading.Thread(target=os.write,args=(self.client,b'A'*size));writer.start();time.sleep(.02)
                self.serial.data_mode_over(False)
                deadline=time.monotonic()+2
                while self.serial._stale and time.monotonic()<deadline:self.assertEqual(self.pass_(False,False),(b'',False))
                writer.join(2);self.assertFalse(writer.is_alive())
                os.write(self.client,b'ATI\r');self.assertEqual(self.service(4),(b'ATI\r',0))
    def test_commands_behind_an_escape_are_kept(self):
        self.serial.hold_input(False,True,call_up=True)
        os.write(self.client,b'ATH\r');time.sleep(.02)
        self.serial.data_mode_over(True)                            # +++ : the call is up, this is a command
        self.assertEqual(self.service(4),(b'ATH\r',0))
        os.write(self.client,b'ATZ\r');time.sleep(.02)
        self.serial.data_mode_over(False)                           # it was not data when the call ended
        self.assertEqual(self.service(4),(b'ATZ\r',0))
    def pass_(self,data_mode,call_up,dtr_ends_it=True):
        """One pass of the modem's loop."""
        self.serial.hold_input(False,data_mode,call_up=call_up,dtr_ends_it=dtr_ends_it)
        return self.serial.service(select.select([self.serial.fd],self.serial.write_fds(),[],.02)[0])
    def drop_dtr(self):fcntl.ioctl(self.client,termios.TIOCMBIC,array.array('I',[termios.TIOCM_DTR]))
    def test_a_command_right_behind_a_dtr_drop_is_one_and_the_file_before_it_is_not(self):
        for size in (0,3,40,3000):
            with self.subTest(size=size):
                fcntl.ioctl(self.client,termios.TIOCMBIS,array.array('I',[termios.TIOCM_DTR]))
                self.pass_(True,True)
                text=bytes(97+i%26 for i in range(size))
                if text:os.write(self.client,text)
                self.drop_dtr();os.write(self.client,b'ATZ\r')          # nothing waited for
                got,dropped=b'',False
                while not dropped:data,dropped=self.pass_(True,True);got+=data
                self.assertTrue(text.startswith(got))                   # and what the port had sent came first
                self.serial.data_mode_over(False)
                got,deadline=b'',time.monotonic()+1
                while time.monotonic()<deadline and len(got)<4:got+=self.pass_(False,False)[0]
                self.assertEqual(got+self.pass_(False,False)[0],b'ATZ\r')
    def test_a_dtr_drop_that_changes_nothing_loses_nothing(self):
        text=bytes(range(200))*15;self.pass_(True,True)                 # as with &D0
        os.write(self.client,text);self.drop_dtr();os.write(self.client,b'more')
        got,drops,deadline=b'',0,time.monotonic()+3
        while len(got)<len(text)+4 and time.monotonic()<deadline:data,dropped=self.pass_(True,True);got+=data;drops+=dropped
        self.assertEqual((got,drops),(text+b'more',1))
    def test_a_command_behind_its_own_dtr_drop_survives_the_far_ends_hangup(self):
        self.pass_(True,True);os.write(self.client,b'file'*500);self.drop_dtr();os.write(self.client,b'ATZ\r')
        self.serial.data_mode_over(False)
        got,drops,deadline=b'',0,time.monotonic()+1
        while time.monotonic()<deadline:data,dropped=self.pass_(False,False);got+=data;drops+=dropped
        self.assertEqual((got,drops),(b'ATZ\r',1))
    def test_what_a_program_takes_back_does_not_cost_a_later_command(self):
        self.pass_(True,True);self.serial.update_lines(True,False,True,True,backlog=50000)
        attrs=termios.tcgetattr(self.client);attrs[2]|=termios.CRTSCTS;termios.tcsetattr(self.client,termios.TCSANOW,attrs)
        time.sleep(.02);os.write(self.client,b'file'*500);self.drop_dtr()
        termios.tcflush(self.client,termios.TCOFLUSH);os.write(self.client,b'ATZ\r')
        while not self.pass_(True,True)[1]:pass
        self.serial.data_mode_over(False);self.serial.update_lines(False,False,True,True)
        got,deadline=b'',time.monotonic()+.5
        while time.monotonic()<deadline:got+=self.pass_(False,False)[0]
        self.assertEqual(got,b'ATZ\r')
    def test_a_program_that_closes_and_opens_between_two_passes_has_dropped_dtr(self):
        os.close(self.client);self.client=self.serial.open_terminal();time.sleep(.02)
        self.assertEqual([self.pass_(False,False) for _ in range(3)],[(b'',True),(b'',False),(b'',False)])
    def test_every_break_to_a_slow_terminal_counts(self):
        self.mark_breaks()
        attrs=termios.tcgetattr(self.client);attrs[4]=attrs[5]=termios.B300;termios.tcsetattr(self.client,termios.TCSANOW,attrs)
        os.write(self.serial.fd,b'slowly');time.sleep(.005)
        for _ in range(20):
            fcntl.ioctl(self.serial.fd,SET_BREAK);fcntl.ioctl(self.serial.fd,CLEAR_BREAK)
        self.assertEqual(self.collect(66,2),b'slowly'+b'\xff\x00\x00'*20)
    def test_a_break_that_overtakes_running_output_repeats_and_loses_nothing(self):
        self.mark_breaks()
        for turn in range(30):
            text=bytes(1+(i*7+turn)%250 for i in range(2500))
            self.serial.write(text);time.sleep(.001*(turn%9))
            self.assertTrue(self.serial.place_break_before_pending_output());self.serial.send_break(5)
            got=self.collect(len(text)+3)
            self.assertEqual(got.count(b'\xff\x00\x00'),1)
            self.assertEqual(got.replace(b'\xff\x00\x00',b''),text)
    def raise_dtr(self):fcntl.ioctl(self.client,termios.TIOCMBIS,array.array('I',[termios.TIOCM_DTR]))
    def send_break(self):fcntl.ioctl(self.client,SET_BREAK);fcntl.ioctl(self.client,CLEAR_BREAK)
    def events(self,seconds=.3,call_up=False,data_mode=False):
        """All that service() tells, in its order; data put together."""
        order,deadline=[],time.monotonic()+seconds
        while time.monotonic()<deadline:
            data,dropped=self.pass_(data_mode,call_up)
            if data:
                if order and isinstance(order[-1],bytes):order[-1]+=data
                else:order.append(data)
            order+=['BREAK']*self.serial.take_break_events()
            if dropped:order.append('DTR')
        return order
    def cts(self,on):
        attrs=termios.tcgetattr(self.client);attrs[2]|=termios.CRTSCTS;termios.tcsetattr(self.client,termios.TCSANOW,attrs)
        self.serial.update_lines(True,False,True,True,backlog=0 if on else 50000);time.sleep(.02)
    def test_dtr_drops_again_before_the_file_has_left_the_port(self):
        for drops in (2,3,9,200):
            with self.subTest(drops=drops):
                self.raise_dtr();self.pass_(True,True);self.cts(False);os.write(self.client,b'file'*500)
                for _ in range(drops):self.raise_dtr();self.drop_dtr()
                os.write(self.client,b'ATZ\r')
                self.assertEqual(self.events(),['DTR']*drops)
                self.cts(True);self.assertEqual(self.events(),[b'ATZ\r'])
    def test_signals_with_nothing_between_them_keep_their_order(self):
        for turn in range(20):
            self.raise_dtr();os.write(self.client,b'x')
            if turn%2:termios.tcdrain(self.client)
            else:time.sleep(.01)
            self.drop_dtr();self.send_break();self.raise_dtr();self.send_break();self.drop_dtr()
            self.assertEqual(self.events(.05),[b'x','DTR','BREAK','BREAK','DTR'])
    def test_no_signal_is_lost_while_the_modem_does_not_look(self):
        want=[]
        for turn in range(100):
            text=b'%03d'%turn;os.write(self.client,text);time.sleep(.003)
            self.raise_dtr();self.drop_dtr();self.send_break();want+=[text,'DTR','BREAK']
        self.assertEqual(self.events(.5),want)
    def test_more_at_one_place_than_there_is_room_for(self):
        self.cts(False);os.write(self.client,b'x')
        attrs=termios.tcgetattr(self.serial.fd);attrs[4]=attrs[5]=termios.B50;termios.tcsetattr(self.serial.fd,termios.TCSANOW,attrs)
        self.cts(True);os.write(self.client,b'y'*8);time.sleep(.01)
        for _ in range(300):self.raise_dtr();self.drop_dtr();self.send_break()
        got=self.events(3)
        self.assertEqual((got.count('DTR'),got.count('BREAK')),(300,300));self.assertEqual(b''.join(i for i in got if isinstance(i,bytes)),b'x'+b'y'*8)
    def test_a_modem_that_does_not_read_for_long_loses_neither_data_nor_signals(self):
        import threading
        attrs=termios.tcgetattr(self.serial.fd);attrs[4]=attrs[5]=termios.B4000000;termios.tcsetattr(self.serial.fd,termios.TCSANOW,attrs)
        text=bytes(range(250))*1000;os.set_blocking(self.client,True)
        def terminal():os.write(self.client,text);termios.tcdrain(self.client);self.drop_dtr();self.send_break()
        thread=threading.Thread(target=terminal);thread.start();time.sleep(5)
        order,deadline=b'',time.monotonic()+30;tail=[]
        while len(tail)<2 and time.monotonic()<deadline:
            data,dropped=self.pass_(False,False);order+=data;tail+=['DTR']*dropped+['BREAK']*self.serial.take_break_events()
        thread.join(1);self.assertEqual(len(order),len(text));self.assertTrue(order==text);self.assertEqual(tail,['DTR','BREAK'])
    def test_a_program_that_waits_for_ring_or_dsr_hears_it(self):
        import threading
        for mask,change in ((termios.TIOCM_RNG,dict(ring=True,ready=True)),(termios.TIOCM_DSR,dict(ring=False,ready=False))):
            self.serial.update_lines(False,False,True,False);time.sleep(.02)
            waiter=threading.Thread(target=fcntl.ioctl,args=(self.client,termios.TIOCMIWAIT,mask),daemon=True);waiter.start();time.sleep(.05)
            self.serial.update_lines(False,change['ring'],change['ready'],False)
            waiter.join(1);self.assertFalse(waiter.is_alive())
    def test_a_dtr_drop_the_modem_ignores_does_not_end_the_file(self):
        for seen in (False,True):                                   # the drop: before the call ends, or while the rest is dropped
            with self.subTest(seen=seen):
                self.raise_dtr();self.pass_(True,True,False);self.cts(False)
                os.write(self.client,b'file'*500);self.drop_dtr();os.write(self.client,b'more'*100);time.sleep(.02)
                dropped=self.pass_(True,True,False)[1] if seen else False
                self.serial.data_mode_over(False)
                self.cts(True);got,deadline=b'',time.monotonic()+.5
                while time.monotonic()<deadline:data,again=self.pass_(False,False,False);got+=data;dropped|=again
                self.assertEqual((got,dropped),(b'',True))
                os.write(self.client,b'ATI\r');self.assertEqual(self.events(.1),[b'ATI\r'])
    def test_a_simulated_line_error_is_no_signal(self):
        for error in (1<<2,1<<3):                                   # frame, parity
            for value in range(4):
                fcntl.ioctl(self.serial.fd,0x54e6,error);os.write(self.client,bytes([value])+b'x')
                self.assertEqual(self.events(.05),[bytes([value])+b'x'])
        os.write(self.client,b'y');termios.tcdrain(self.client);self.drop_dtr();self.assertEqual(self.events(.05),[b'y','DTR'])
    def test_a_break_behind_a_dtr_drop_counts_while_the_file_before_it_is_dropped(self):
        import threading
        self.pass_(True,True);self.cts(False);os.write(self.client,b'file'*500);self.drop_dtr()
        thread=threading.Thread(target=self.send_break,daemon=True);thread.start()        # Linux waits until all before it is sent
        while not self.pass_(True,True)[1]:pass                      # &D1: command mode, the call stays up
        self.assertEqual(self.events(.1,call_up=True),[])
        self.cts(True);self.assertEqual(self.events(call_up=True),['BREAK']);thread.join(1)
        os.write(self.client,b'ATO\r');self.assertEqual(self.events(.1,call_up=True),[b'ATO\r'])
    def test_a_break_right_behind_another_is_the_second(self):
        self.mark_breaks()
        self.serial.write(b'a');self.assertEqual(self.collect(1),b'a')
        self.serial.send_break(1);time.sleep(.01);self.serial.send_break(1);self.serial.write(b'b')      # no service() between
        self.assertEqual(self.collect(8),b'\xff\x00\x00'*2+b'b')
    def slow_output(self):
        """Seconds of output are with our port already: the terminal is slow."""
        self.mark_breaks()
        attrs=termios.tcgetattr(self.client);attrs[4]=attrs[5]=termios.B19200;termios.tcsetattr(self.client,termios.TCSANOW,attrs)
        self.serial.write(b'one'*1000);time.sleep(.05)
    def test_a_break_never_waits_for_a_slow_terminal(self):
        self.slow_output();self.serial.write(b'two')
        started=time.monotonic();self.serial.send_break(5);self.serial.write(b'three');self.serial.send_break(5);self.serial.write(b'four')
        self.serial.service([],[self.serial.fd]);self.assertLess(time.monotonic()-started,.05)
        mark=b'\xff\x00\x00';want=b'one'*1000+b'two'+mark+b'three'+mark+b'four'
        self.assertEqual(self.collect(len(want),5),want)
    def test_a_break_that_overtakes_goes_before_waiting_output_and_no_other_is_lost(self):
        self.slow_output();self.serial.write(b'two');self.serial.send_break(5);self.serial.write(b'three')
        self.assertTrue(self.serial.place_break_before_pending_output());self.serial.send_break(5)
        mark=b'\xff\x00\x00'
        got=self.collect(3000+8+6,5);self.assertEqual(got.replace(mark,b''),b'one'*1000+b'twothree')
        self.assertIn(mark*2,got);self.assertLess(got.index(mark),2999)
    def test_a_break_prepared_in_a_call_that_ended_does_not_overtake_in_the_next(self):
        self.mark_breaks();self.assertTrue(self.serial.place_break_before_pending_output())
        self.serial.forget_prepared_breaks()
        self.slow_output();self.serial.send_break(5)
        self.assertEqual(self.collect(3003,5),b'one'*1000+b'\xff\x00\x00')
    def test_a_program_that_closes_during_its_break_leaves_the_next_ones_alone(self):
        fcntl.ioctl(self.client,SET_BREAK);os.close(self.client);self.client=self.serial.open_terminal()
        self.assertEqual(self.events(.1),['BREAK','DTR'])
        self.send_break();self.assertEqual(self.events(.1),['BREAK'])
    def test_a_break_on_a_real_serial_port_waits_for_nobody_either(self):
        from modem_serial_device import DeviceSerial
        os.close(self.client);device=DeviceSerial(self.serial.client,9600)
        attrs=termios.tcgetattr(self.serial.fd);attrs[4]=attrs[5]=termios.B9600;termios.tcsetattr(self.serial.fd,termios.TCSANOW,attrs)
        try:
            device.write(b'one'*500);started=time.monotonic()
            for text in (b'two',b'three'):self.assertTrue(device.send_break(20));device.write(text)
            self.assertLess(time.monotonic()-started,.05)
            order,deadline=[],time.monotonic()+4
            while time.monotonic()<deadline and order[-1:]!=[b'three']:
                device.service([],device.write_fds());time.sleep(.002)
                data,dropped=self.pass_(False,False)
                if data and order and isinstance(order[-1],bytes):order[-1]+=data
                elif data:order.append(data)
                order+=['BREAK']*self.serial.take_break_events()
            self.assertEqual(order,[b'one'*500,'BREAK',b'two','BREAK',b'three'])
        finally:
            device.close();self.client=self.serial.open_terminal()
    def test_a_real_serial_port_closed_during_its_break_ends_it_and_is_free_again(self):
        from modem_serial_device import DeviceSerial
        os.close(self.client)
        for _ in range(20):
            device=DeviceSerial(self.serial.client);self.assertTrue(device.send_break(5000));time.sleep(.005)
            started=time.monotonic();device.close();self.assertLess(time.monotonic()-started,.5)
        self.client=self.serial.open_terminal();self.assertEqual(self.events(.2).count('BREAK'),20)
