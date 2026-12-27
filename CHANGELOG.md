# Changelog

What changed in each El-Modem version, newest first. Each version links to its release, which has the downloads, the full notes and what was tested.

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
