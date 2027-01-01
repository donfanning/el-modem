# Changelog

What changed in each El-Modem version, newest first. Each version links to its release, which has the downloads, the full notes and what was tested.

## [1.2.0](https://github.com/donfanning/el-modem/releases/tag/v1.2.0) (2027-01-01)

- **Smaller computers:** the signal processing of every mode is now compiled, and what the modem does for every packet of sound is a fraction of what it was. A call in any mode, from 300 bit/s to V.92, needs about a tenth of the processor time it did, answering a V.90 or V.92 call about a fifteenth, and calls connect and carry data as before. That also holds with data at full speed in both directions in V.22bis and V.34. Connecting takes shorter bursts of work as well, so a slow computer keeps up while V.34 trains. If a call goes wrong and you want to rule this out, set `dsp.compiled` to 0.
- **Dashboard:** it draws only what changed. Without a call it took about 15% of a processor core and sent 115 KB a second to the terminal, more than most calls cost; now it takes about half a percent and sends 250 bytes a second. During a call it takes about 2% where it took 15%. It looks as before, and is much quicker over a slow SSH connection.
- **During a call:** once a second the modem stopped for 2 to 4 ms, longer on a slow computer, to see whether any setting was unsaved. That now takes a tenth of a millisecond. What it checks for every packet, such as the signals of the serial port and the speed of a V.34 call, costs about a third less.
- **V.34:** on a line that sends our own signal back, the search for that echo and for jumps in the network's delay takes a third of the processor time it did, and the longest stops in a call, 6 to 10 ms in one go, are down to about 3 ms.
- **V.34:** when answering, the modem worked for 36 ms in one go while it connected, longer than it has for a packet of sound, and four times as long on a small computer. That work is now done in the time between packets, while it waits for the caller.
- **V.34:** on a line that distorts the sound, working out which speeds it can carry takes less than half the processor time it did. The other modem waits for that answer, and on a small computer it could come too late or not at all, which ended the call.
- **V.34:** when answering, the modem lets the caller finish learning its own echo before it sends its part of the training. It cut in too early, and a caller that needs that time asked for 9600 or 12000 on a line that carries 33600, and then had to ask for many blocks again.
- **Connecting, other modes:** the modem no longer works for 12 to 34 ms in one go when it reads the other modem's menu (V.8), in the steps of V.32's training, or when the data of a V.90 or V.92 call begins. The longest of these is down to about 7 ms, so a small computer keeps up with the sound of the call.
- **V.90 and V.92:** the longest stops when answering, 14 to 17 ms in one go while the call connects and after a break in the sound, are down to about 7 ms.
- **Memory and start:** a modem takes about 70 MB of memory where it took 175 MB or more, and starts in about a second. The first start after an installation took nine, and longer on a small computer, because parts of the signal processing were compiled then and there; now all of it comes compiled.
- **Download:** the programs are about half the size they were. Numba, the library that compiled parts of the signal processing when a modem started, is no longer inside: the modem's own compiled code does that work. With `dsp.compiled = 0` those parts stay compiled and everything else runs in Python as before.
- **Linux on ARM:** there is a download for 64-bit ARM computers (`linux-arm64`), for any Linux with glibc 2.28 or newer. It was tested on an Apple M1 processor, not yet on a small board such as a Raspberry Pi.
- **Network serial port:** programs can use the modem over the network with all its signals: speed, DTR, RTS, DCD, RI, CTS, DSR and BREAK on one connection (RFC 2217). Choose the port type `rfc2217` in setup. It listens on this computer only unless you open it, because the protocol has no password. See the [serial guide](docs/SERIAL.md).
- **Linux serial driver:** it is now one package, `el-modem-serial-dkms`, as `.deb` for Debian and Ubuntu and as `.rpm` for Fedora and AlmaLinux 9 and 10. It builds the driver for your kernel, again after every kernel update, and loads it at every start, also with Secure Boot on. `el-modem setup` says what is missing when the driver cannot be used. See the [driver guide](packaging/serial/README.md).
- **Linux serial driver:** if you built the driver by hand for an earlier version, replace it. The computer could freeze when El-Modem ended while a terminal had the port open, and the modem did not notice a terminal closing while data was arriving, so it did not hang up.
- **Linux serial driver:** BREAK works in both directions and keeps its place among the data, and the modem knows the speed the terminal has set.
- **Real serial ports on Linux and macOS (`device`):** a BREAK from the far end reaches the terminal. It never did.
- **Real serial ports on AlmaLinux 9 and other RHEL 9 systems (`device`):** data with the byte 255 arrives as it was sent. That kernel does not mark the byte as Linux should, and about one file byte in 256 could be lost. On such a kernel a BREAK from the terminal is not seen.
- **Settings:** `serial.tcp_host` sets the address the `tcp` and `rfc2217` ports listen on. The default is still this computer only.
- **Error correction (V.42):** a fast call over a short line carries its full speed. The modem sent blocks so small that it stood waiting for the other side's answers: a 33600 connection carried about 2,000 bytes a second, and now about 3,700.
- **Error correction (V.42):** a modem that answers our offer of error correction late gets it. One wrong character on the line made us give up after 0.75 seconds; the call then ran without error correction, and the late answer appeared on the screen as `ECECEC`.
- **Calls without error correction, V.32 and V.32bis:** when the modems trained again in the middle of data, nothing more arrived until the sender ran out of data, which on a full transfer could be the rest of the call. The data that waits now follows after the short pause the standard asks for, from the first character. Calls with error correction were not affected.
- **Calls without error correction, V.22bis, V.34, V.90 and V.92:** when a new training cut a character in half, its other half went out afterwards, and what followed was garbled, for a few characters or until the next pause. The character is now sent again whole.
- **Calls without error correction, V.22bis:** when the modems changed speed in the middle of data, up to about a hundred characters came out wrong at one end or both, and more the longer the delay on the line. Each modem now listens again as soon as it hears the other at the new speed. What was on its way at that moment is still lost, as only error correction can bring it back.
- **V.22bis calls that got stuck:** a request to change speed or to train again could leave the call hanging, or the two modems at different speeds, when the line had a delay of about a second there and back, or when sound was lost at the wrong moment. Data that happened to look like such a request could stop reception for good. In these cases both modems now come back, at one speed.
- **V.22bis:** sound lost for a few hundredths of a second while the modems train again no longer leaves a good line at 1200 bit/s. What the modem has learned of the line now outlasts a gap, so the data after it also starts clean.
- **V.22 and V.22bis:** when error correction breaks down for good, no stray characters appear before `NO CARRIER`.
- **V.34:** if the other modem stops understanding us while the call is being set up, we notice after three seconds and train again. Until now we kept asking until it hung up.
- **V.34:** when the line trains again before error correction is up, error correction starts from its first message again. We went on where we had stopped, some modems ignored that, and the call ended without a connection.
- **V.34:** automatic speed changes are on by default. In every released version they were off (`AT%E0`) as soon as the settings file held any setting of the modem, so a call on a bad line stayed at a speed the line did not carry. If you saved your settings with `AT&W` in an earlier version, enter `AT%E?`: if it answers 0, enter `AT%E2`, then `AT&W`. `AT&V` now shows this setting.
- **Settings:** on a serial port, RTS/CTS flow control is on from the first start, as `AT&F` sets it. If you saved your settings in an earlier version, enter `AT+IFC=2,2`, then `AT&W`.
- **Settings:** `AT&W` saves what you changed and keeps what other programs or the dashboard changed in the settings file meanwhile. It could undo their changes, lose yours after answering `OK`, or bring back a password you had removed. If someone else changed the same setting and the modem has not read the file since, it answers `ERROR` and leaves the file alone.
- **Settings:** a server and its user name and password are saved together or not at all, so a password never goes to another server.
- **Settings:** `ATZ` answers when the password store does not. It ended the modem.
- **V.34:** the modem no longer offers a top speed that does not exist at the symbol rate in use, such as 33600 at 3200 baud, and with a limited speed range it uses only the symbol rates that have those speeds. It offers nothing above 28800 to a modem that says it cannot take it. Two boards hung up at the end of the start-up on every recorded call with such an offer, and on none without.
- **V.34:** when answering a caller that can use no symbol rate, the modem lets it measure the line again, and ends the start-up if it finds the same. It went on at 2400 baud, which the caller had just ruled out.
- **V.90 and V.92, digital side:** the modem no longer offers upstream speeds that do not exist at a symbol rate, such as 2400 at 3200 baud on a very poor line.
- **V.34 over a long delay:** some boards ask for a new speed during the call and give up after 1.4 seconds. Where the way there and back takes nearly that long, our answer came too late, the board trained the line again, and the same followed ten seconds later: more than half of the call carried no data. The modem now offers such a board, in that training, only the speed it already has, and later offers full speed itself.
- **V.34:** when the two modems find no speed both allow, they measure the line again. The call used to end.
- **V.34:** when the far end ends the call itself during the start-up, the call report says so (`remote-cleardown`). It said that the training had failed.
- **V.90, calling:** the last messages before data now follow the standard in five more points. Some dial-in servers wait for exactly that, and every call to them fell back to V.34.
- **V.22bis:** a training or change of speed in the middle of a call that gets no answer ends the call after 45 seconds, as in V.32. It was tried again for ever.
- **V.90, answering:** a call carries data for as long as it lasts. After about five minutes the data stopped in both directions, while the call stayed up.
- **V.90, answering:** when the first block of data from the caller does not decode, the modem trains again. The call used to stay up without ever hearing the caller.
- **V.90, answering:** when the line has to train again in the middle of a call, the V.42 link carries on, as it does on the caller's side. It used to start over, and data was lost.
- **V.90, answering:** when the network's delay jumps during a call, the modem finds its place again also where the caller sends at 3000 or 3200 symbols a second. It did so at 3429 only; at the others the line had to train again, or nothing arrived until it did.
- **V.90 and V.92:** a long call no longer takes more and more memory.
- **V.90, answering:** when the V.34 that a call fell back to fails, the call ends at once. It waited for the connect timeout.
- **V.34:** when answering, a receiver that reads only noise after connecting is noticed within seconds and trained again. Such a call never got error correction.
- **V.34:** the modem connects to more makes of modem. It now waits out the maker's own signal that some modems send during training, reads training that does not start as the standard says, and accepts training that is turned against the signal before it.
- **BREAK from the other modem:** with error correction, characters that came after a BREAK could reach the terminal before it while the terminal was still busy with earlier ones. Characters between two BREAKs could come after both, and those that came during a BREAK were lost if the other modem ended the link just then. BREAKs and characters now keep their order, also in command mode.
- **V.34 behind an echo canceller in the telephone network:** some lines let the other modem's training through at a tenth of its strength and bring it up in steps over a quarter of a second. The modem now takes those steps out before it learns the line. It learned the wrong strength, could not read what the other modem offered, and one board needed three trainings and 37 seconds to connect at 7200; replayed from the recording, the first training now succeeds.
- **V.34:** our signal keeps its timing over the pause in the middle of the start-up. The far end could measure a worse line than there was and offer 4800.
- **V.34:** the receiver uses a longer filter when the training shows that it helps. Data from some modems came with many damaged blocks at 33600, and was slow because they had to be sent again.
- **V.34, V.90 and V.92:** the short messages at the start of a call now have the signal shape the standard asks for. Ours was too weak at its edges, and some modems did not answer all of them.
- **V.34:** when answering, the modem measures the line also when it weakens the caller's test signal. It missed that signal, and trained blind or not at all.
- **V.34:** when calling, the modem hears the far end's change of tone wherever it falls. On some lines it missed one in twelve and the start-up took longer or failed.
- **V.42:** when a request to send a block again is lost and the far end falls silent, the modem asks again, instead of waiting for ever.
- **V.42:** longer blocks are accepted from a modem that does not agree on a block size.
- **V.34:** a start-up that loses a short stretch of sound recovers with many more modems. When the far end asks for a message again, the modem sends it: some ask and then wait for it for ever, and a real board did. At every other step, a far end that has stopped moving gets a new start-up after a few seconds, where both ends used to wait until the call was given up.
- **V.34:** a few damaged symbols in the first data block no longer cost a new training of about 9 seconds. The modem starts with them, and lowers the speed when the line really does not carry it.
- **V.34:** sound lost during training no longer gives a wrong clock correction, which spoiled the first data block and cost a new training.
- **V.34:** the modem corrects for a far end whose clock runs fast or slow also when that modem trains only briefly. Such a call lost its data a second after connecting.
- **V.34:** the modem learns the echo of its own signal also from the data, not only from the test tones at the start. On lines with an echo canceller of their own the tones show no echo, and the data has one: such a call received at 14400 to 19200 where the line carries 33600.
- **V.8:** sound lost during the answer tone no longer delays our reply, which could then come too late for V.34, and no longer makes the plain answer tone of an older modem look like that of a V.34 modem.
- **V.22:** when the answering modem goes over to V.22 while we offer V.32, we follow it. The call used to end without a connection.
- **V.34:** automatic speed increases wait until error correction is set up. One could stop the far end from starting it.
- **V.42:** error correction starts with more modems that call us. Some gave it up over the length of one field in our answer.
- **V.42:** the modem no longer asks for data it already has. Many boards send their first blocks twice, and the modem answered by asking for them again. When a block is lost a second time, the modem asks for it again instead of waiting for the board's timer, which took up to 6 seconds.
- **V.32:** the modem offers V.32 to boards that send only a short answer tone. It took them for 2400 bit/s modems. Such a board that really has only 2400 or 1200 connects about 2 seconds later.
- **V.32:** a call that loses 0.2 to 0.7 seconds of audio late in its start-up goes straight to clean data. It could connect and then deliver 2 to 4 seconds of garbage before training again, sometimes at a lower speed.
- **V.32:** our audio leaves on time while the modem trains. It stopped for 40 to 80 ms several times during start-up, which moved our own echo at the far end and could ruin the connection that followed.
- **V.32:** the modem checks that it really removes its own echo, and looks for the echo again when it does not. It could settle on the wrong one, or on nothing after the network's delay had changed.
- **V.32bis:** when the other modem asks for another speed during a call, we answer, and the data goes on at the new speed within a second or so. We took its request for damage on the line, went down a speed by ourselves, and the same happened again: on a real call no data came through any more. When a change it asked for fails, both modems train again.
- **V.32 and V.32bis:** the modem finds its own echo again when the network's delay changes by more than expected in the middle of a call, up to about a quarter of a second. On a real call a change of 85 ms made it train again and again, at ever lower speeds.
- **V.32:** our signal leaves at -13.5 dBm0, as in V.34 and V.22bis. It was 4.5 dB weaker, and a noisy line could make the board miss it.
- **V.32 and V.32bis, calling:** when noise makes the modem go down a speed, it stays there. It went back up to the speed that had just failed, lost the line again, and trained up to three times, about seven seconds each without data.
- **V.32 and V.32bis with error correction:** after a disturbance has passed, the modem goes back up. One burst of noise could leave a 14400 call at 9600 to the end. It trains again once the line has had room for the higher speed for long enough to make up for the seconds that costs, and waits twice as long after every try that does not last.
- **Error correction (V.42):** when the far end no longer understands us but we still read it well, the modem trains the line again after 12 to 15 seconds, and the data goes on from where it stopped. It does so in every mode from V.22bis up, except when it answers with V.90 or V.92. Some modems never notice that themselves after a gap in the sound; such a call stood still until one side hung up.
- **V.32:** when the board does not get our last message before data and keeps repeating its own, the modem sends that message again before it starts over. Starting over takes about 10 seconds.
- **V.32:** when the far end starts over and waits for us, the modem answers. It could wait too, until the call ended.
- **V.8:** when the board does not get our last message and keeps repeating its own, the modem sends that message again, except when the two agreed on V.90 or V.92. Both sides waited until the call ended after 45 seconds.
- **Calls:** a call no longer starts with the clock correction learned in the call before it. It could begin at a slightly wrong speed for about 4 seconds after a call to a system with an inaccurate clock.
- **Dialling:** our audio leaves on time while the two modems agree on a standard. About half of the test calls sent 10 to 30 packets 20 to 70 ms late at that point, more on a slower computer.
- **V.34:** working out the far end's clock is spread over the last part of training. It stopped the receiver for 0.05 to 0.1 seconds just before data.
- **Hanging up:** the line closes sooner when the far end does not answer the end of error correction: after about 3 seconds once enough data has crossed without loss, later after a short exchange. It stayed up for 17, and still can when the line loses data or carried none.
- **Phone providers:** the modem answers what a provider asks during a call. A provider that checks whether the call still stands got no answer on a call we dialled and a refusal on one we answered, and can end the call for that.
- **Commands:** what the terminal was sending in the instant a call ends is not read as commands. A line of a file could be.
- **Commands:** `ATI6` during a call shows that call. It said there had been none.
- **Commands:** `ATH` gets one answer, `OK`. When the far end hung up at the same moment, `NO CARRIER` came after it.
- **Commands:** several extended commands can share a line, such as `AT+IFC=2,2;+ICF=3,3`.
- **Commands:** `AT+GCAP` no longer lists `+FCLASS`. The modem has no fax, so a program could take it for a fax modem and then get ERROR.
- **Call report:** lost audio is counted from the length of each packet. After one short packet the report could count half of all audio as lost when none was.
- **Linux and macOS:** stopping El-Modem with Ctrl+C in `--headless` mode ends without an error message.

## [1.1.0](https://github.com/donfanning/el-modem/releases/tag/v1.1.0) (2026-12-27)

- **56k:** the highest rate set with `AT+MS` or in setup now limits V.90 and V.92 calls in both directions, and a call that falls back to V.34. It used to be accepted and ignored. With `V92` and a highest rate below 48000, the call uses V.90.
- **56k:** if your saved settings pair `V90` or `V92` with 33600, calls now stay at or below 33600. Set the highest rate to 56000 to get 56k back.
- **Setup:** the wizard saves 33600 when you pick it for V.90 or V.92. It used to save 56000.
- **Settings:** changing only the standard also moves the highest rate to the new standard's top, unless you had set a lower limit.
- **56k:** the lowest rate set with `AT+MS` now holds for V.90 and V.92 too: a call that trains below it ends in `NO CARRIER`. A lowest rate above 33600 used to end every call before dialling.
- **56k:** `AT+MS` answers `ERROR` for a V.90 or V.92 range that holds no rate the modem can use. It used to say `OK`, and the calls failed. A connection never reports a rate above the highest one set.
- **56k:** the V.92 caller offers every upstream rate from 24000 to 40000. It listed only 28000, 32000 and 36000.
- **V.34:** one slow moment while preparing INFO1c no longer holds up the rest, so fewer calls fail on a slow or busy computer.
- **V.34:** when the network's delay jumps during a call, the modem finds its place again at every symbol rate, usually within a second. Below 3429 baud that often took a full retrain, and three jumps could end the call.
- **V.34:** when only our own echo moves, the modem finds it in a fraction of a second. It could take 4 seconds and a retrain.
- **V.34:** an echo that moves while the two modems agree on the rates no longer makes the start of data fail.
- **V.34:** the modem tries a higher speed only when all its recent measurements allow it and a failed try cannot end the call. It could retry a speed that had just failed, and lose a call that was working.
- **V.34:** the final receiver adjustment before data no longer makes a well-tuned receiver worse. It could fail that check at a speed the line carries, which cost a retrain of about 10 seconds, or settle for a lower speed.
- **V.34:** the modem starts data from settings worked out over the whole training signal when they are the better ones. When dialling, a start at 31200 could fail on a good line and cost a retrain.
- **V.34:** on a noisy line the modem goes down to the speed that delivers more. It could stay at a speed where repeating damaged data cost more than the speed gained.
- **V.34:** a drop of one or two speeds no longer takes a full retrain on a call that started slowly and was raised later.
- **V.34:** one click or burst of noise during a speed change no longer costs a full retrain, which took about 10 seconds of the call.
- **V.34:** our audio leaves on time during a speed change. It could stall for up to 40 ms, and the far end could lose our signal and ask for a full retrain.
- **V.34:** when answering, normal data is no longer taken for lost audio. The receiver paused several times a minute on a good line, which cost quality and delayed a higher speed.
- **V.34:** answering works over connections with a long delay and an echo. From about half a second there and back, the modem took its own echo for the caller and never connected.
- **V.34:** calls go through to modems that send the start of their first data wrongly. The modem used to retrain at every speed until the call was lost; several bulletin boards do this.
- **V.34:** when dialling, the modem keeps up with a far end or gateway that sends more than 20 ms of audio per packet. It fell further behind for as long as the call lasted.
- **V.34:** when the far end misses the message that sets up training, the modem sends it once more. It used to start that part over, which took 5 to 8 seconds and often lost the call.
- **V.34:** the modem recognises another way of ending a call, a rate message that allows no speed. It took that for a fault and retrained, so `NO CARRIER` came up to 15 seconds late.
- **V.32:** calls connect when our own echo comes back almost as loud as the far end. Such a call never got past the opening tones, or ended in a timeout.
- **V.32:** when the network's delay jumps during a call, the modem finds its moved echo and goes on. Such a jump usually took a full retrain.
- **V.32:** audio lost while the modems connect no longer leaves both ends waiting for each other until the call times out. The part that was lost is done again.
- **V.32:** audio lost during training no longer spoils it. The modem learned from the silence, and could connect too slowly or not at all.
- **V.32:** a loud echo of our own signal, or a far end whose carrier is a few hertz off, no longer hides the signals that lead to a connection.
- **V.22bis:** calls connect to modems that only do 1200 bit/s. At the default setting they never reached `CONNECT`.
- **V.22bis:** the modem hears a far end's request for 2400 bit/s at once. It could miss it, and the call then never connected.
- **V.22bis:** a retrain waits as long for the far end's answer as the connection needs, also with a delay of about 0.75 seconds or more each way.
- **Error correction:** if the far end shows while connecting that it cannot read us, the modem changes speed or retrains at once. It used to wait about half a minute, and by then some systems had given up on error correction.
- **Dialling:** a call that rang and was not answered reports `NO ANSWER`. It was reported as `BUSY` when a PBX or provider in between ended it. Where the network gives the reason, the result follows it.
- **Hanging up:** when the far end says goodbye, `NO CARRIER` comes at once. It took 10 seconds.
- **Hanging up:** data, a break and results that the terminal has not taken yet still reach it, in the right order, when the call ends. A full serial port at that moment could stop the program.
- **Hanging up:** a terminal that was paused with XOFF is released at the end of the call.
- **Error correction:** over connections with a long delay, the modem offers to send more before it waits for an answer. Two El-Modems 0.4 seconds apart, there and back, delivered 24 kbit/s at 33600 and now deliver 31. The far end can still choose the usual limit.
- **File transfers:** XMODEM and YMODEM work at 2400 bit/s with error correction. Data reached the terminal in bursts with pauses between them, and some programs gave up during a pause.
- **Linux:** a new modem starts without the optional serial driver: it uses a TCP port unless the driver is there. The first start used to end in an error.
- **Answering:** the modem takes commands while it waits for the caller's side to confirm the answer. It used to stop until the confirmation arrived.
- **Answering:** while a call answered with `ATA` is still training, any key gives it up, as for a call you dial. Only keys in the first eighth of a second are ignored. Before, all keys were ignored, `ATH` too.
- **Answering:** while a call answered automatically (`S0`) is still training, `ATH` hangs up and simple questions are answered. `ATA` waits for the call's result. Other commands get `ERROR` until the call is up.
- **SIP:** hanging up an answered call names the caller's own address and the proxies on the way, so it also works when the call came through a proxy that stays in the path.
- **SIP:** a hang-up or cancel counts only if it matches the call in full. The call's ID alone used to be enough, so an outdated or wrong one could end a call.
- **SIP:** on an answered call, a request to change it, such as hold, is declined and the call goes on. The far end could not match the old reply to its request.
- **SIP:** a call answered at once is no longer reported as ringing after the answer.
- **SIP:** a malformed packet no longer stops the modem from taking calls.
- **Hanging up:** after `ATH`, questions such as `AT` and `ATI3` are answered while the link closes. They could wait up to 17 seconds.
- **Commands:** several command lines sent in one go run one after the other, each seeing what the one before it did.
- **Hanging up:** an answered call reports its end once. `NO CARRIER` came twice when the link was lost, and once after your own `ATH`.
- **Call report:** no longer lost when the disk is full, or when El-Modem is stopped with Ctrl+Break or Ctrl+C during a hang-up.
- **Dashboard:** retrain messages in the handshake pane fit the pane.
- **Settings:** a saved `runtime.blas_threads` other than 1 takes effect. Setup no longer says S7 is unused.
- **Windows:** uninstalling also removes the program folder when it existed before El-Modem was installed, unless you put something in it.
- **ATI4:** names the kind of port the terminal is on: `PTY`, `TCP` or `COM`.

## [1.0.1](https://github.com/donfanning/el-modem/releases/tag/v1.0.1) (2026-12-22)

- **Windows:** fixed calls that always ended in `NO CARRIER` on some PCs. The maths library ran one thread per processor despite El-Modem's limit of one, so V.34 training missed its deadline. The limit now works on every system.
- **Windows:** El-Modem asks for full speed and a 1 ms timer while a call is up, and gives both back afterwards, even when a call cannot be started or ended cleanly.

## [1.0.0](https://github.com/donfanning/el-modem/releases/tag/v1.0.0) (2026-12-21)

The first stable release.

- **Licence:** AGPL-3.0-or-later from this version. Earlier versions stay GPL-3.0-or-later.
- **Windows virtual COM driver:** released with its own installer. Each modem gets a real COM port.
- **VoIP trouble:** V.34 recovers from lost audio, network delay changes and a moving far echo without a retrain. V.90 and V.92 follow delay changes. V.42 recovers an established link.
- **V.34:** more far ends connect, because INFO1c goes out sooner. The modem also answers the far end's cleardown instead of retraining.
- **V.90:** a call whose V.90 training fails at startup continues as V.34.
- **Older standards:**
  - Automode answers Bell 103 callers, and a Bell 212A call can step down to Bell 103.
  - V.22bis answers a far end's retrain and can step down to 1200 bit/s.
  - The V.32 and V.32bis echo canceller holds up under real echoes.
- **SIP:** an unanswered 200 OK is resent, BYE is its own transaction, and a call that is given up is cancelled.
- **Setup and dashboard:** the wizard defaults to V.34 automode, and the handshake pane describes each step in words. An outgoing call answered by a person reports `VOICE`.
- **Linux:** one build for x86-64 systems with glibc 2.28 or later. 0.6.0-rc1 needed glibc 2.38.

## [0.6.0-rc1](https://github.com/donfanning/el-modem/releases/tag/v0.6.0-rc1) (2026-12-06)

- **Windows virtual COM driver:** preview, with full RS-232 signals. It replaces com0com and a TCP redirector.
- **Configuration:** one file, made and edited by `el-modem setup`, with a first-run wizard. Passwords go to the system's secret store.
- **Dashboard:** live call data, caller ID, busy-out, dial and flash.
- **V.32 and V.32bis on real lines:** the rate follows what training measured, and the far echo is cancelled out to the measured round trip.
- **Adaptive behaviour:** timers, windows and thresholds follow what each call measures, and one recovery ladder decides when to retransmit, renegotiate, retrain or hang up.
- **Call recording:** off by default.
- **Reliability:** fixed a crash on every call started through the supervisor, and a Windows crash when the far end closed its UDP port.

## [0.5.0-rc1](https://github.com/donfanning/el-modem/releases/tag/v0.5.0-rc1) (2026-11-22)

- **V.92:** experimental caller with PCM upstream. Off by default.
- **V.90:** experimental caller and digital answerer. Off by default.
- **Telephony provisioning:** a setup flow for each modem, with a first adapter for Asterisk PJSIP.
- **Older standards:** V.8 and automode follow what the far end sends, and V.32 trains over long round trips.

## [0.4.0-rc1](https://github.com/donfanning/el-modem/releases/tag/v0.4.0-rc1) (2026-10-26)

- **`ATI` pages:** measured call diagnostics.
- **Dashboard lamps:** `HS`, `SYN`, `ARQ`, `TR` and `MR` show the modem's real state.
- **V.34:** recovers after lost network audio, trains with better settings, and uses less processor time.

## [0.3.0-rc1](https://github.com/donfanning/el-modem/releases/tag/v0.3.0-rc1) (2026-10-24)

- **V.34:** loss recovery tested under packet loss, and fixes to the timing of tone reversals for both caller and answerer.
- **V.42:** BREAK handling and release retries corrected.
- **Dashboard:** steadier startup.

## [0.2.0-rc1](https://github.com/donfanning/el-modem/releases/tag/v0.2.0-rc1) (2026-10-18)

- **IAX2** calls, next to SIP.
- **Serial ports:** POSIX serial devices on Linux and macOS, and COM ports and named pipes on Windows.
- **V.21:** international answer tone treatment, and an optional calling tone.
- **Dialling:** any key pressed before the connection drops the call. Received data is held during online command mode.
- **SIP media:** audio goes back to the address it really comes from, which fixes one-way audio behind some routers.
- **Dashboard:** refreshed, with settings for each modem.

## 0.1.0-rc1 (2026-10-13)

The first public builds, for [Linux, Windows and macOS](https://github.com/donfanning/el-modem/releases/tag/v0.1.0-rc1). The [Windows installer](https://github.com/donfanning/el-modem/releases/tag/v0.1.0-rc1-windows) was withdrawn on 2026-10-17; the ZIP was not affected.

## About the commit history

Development happens in a private repository, and each public update is one combined commit. 22 of those commits, up to 1.0.1, are titled only "Publish reviewed source export from …". They belong to 0.2.0-rc1 (11), 0.3.0-rc1 (4), 0.4.0-rc1 (2), 1.0.0 (2) and 1.0.1 (3), and the sections above say what those versions changed. Later commits describe their own changes.
