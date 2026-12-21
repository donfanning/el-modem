<div align="center">

# El-Modem

**Remember the future? We're still working on it.**

A software modem that dials real modems and BBSes.<br>
Hayes AT commands, SIP/RTP transport and your favorite terminal program. No modem hardware required.

[![Release](https://img.shields.io/github/v/release/donfanning/el-modem?include_prereleases&label=release)](https://github.com/donfanning/el-modem/releases)
[![License: AGPL-3.0-or-later](https://img.shields.io/badge/license-AGPL--3.0--or--later-blue)](LICENSE)
![Platforms](https://img.shields.io/badge/platforms-Linux%20%7C%20Windows%20%7C%20macOS-lightgrey)
[![CI](https://github.com/donfanning/el-modem/actions/workflows/build.yml/badge.svg)](https://github.com/donfanning/el-modem/actions/workflows/build.yml)

[Download](https://github.com/donfanning/el-modem/releases) · [Quick start](#quick-start) · [See it work](#see-it-work) · [Be the sysop](#this-time-be-the-sysop) · [What's next](#who-says-the-evolution-of-the-modem-had-to-stop-in-1998)

![El-Modem dials the NIST telephone time service and receives the time](docs/demo/05-nist-acts-time.gif)

*NIST's telephone time service. Yes, you could just look at your clock. Where's the fun in that?*

</div>

Remember when getting online meant a phone call?

A modem turns data into sound a phone line can carry. Long before the web, people dialed bulletin board systems (BBSes) to read messages, play games and download files. Some are still answering.

El-Modem is a modem made entirely of software, for Linux, Windows and macOS. It places calls over SIP and G.711 to the public telephone network, or directly over SIP or IAX2, and your terminal program uses it like the real thing.

## Why you might want it

- **If you had a modem in 1988:** dial a BBS, watch the handshake and admire the ANSI art. Try downloading a file with ZMODEM, a file transfer protocol built for dial-up.
- **If you were born after the web:** this is a hands-on tour of how computers first got online. Type AT commands, watch two machines negotiate a speed and call a real system. You can try the modem offline for free. Calls to phone numbers may incur provider charges.
- **If you like to tinker:** a working modem you can read and change, with the signal processing in software, protocol tests and published qualification notes. For a few experiments I'd like to try, see [what's next](#who-says-the-evolution-of-the-modem-had-to-stop-in-1998).

## What you'll need

- A Linux, Windows or macOS computer.
- To place real calls: a SIP provider or PBX that supports G.711 audio and can reach the number you want, or a SIP or IAX2 endpoint you can call directly. See [telephony provisioning](docs/TELEPHONY_PROVISIONING.md).
- For BBSes: a terminal program such as [SyncTERM](https://syncterm.bbsdev.net/), which is built for them.

## Quick start

### 1. Say hello, no phone required

[Download and unpack the build for your OS](https://github.com/donfanning/el-modem/releases), then run the offline check from the folder you unpacked. It sends test data through the modem locally, with no network, serial port or phone account.

```sh
./el-modem --self-test-payload
```

Look for `"status": "PASS"` near the top of the report. That means the local checks passed. A live call is a separate test.

Every command in this Quick start is written for Linux and macOS as `./el-modem`. In Windows PowerShell, run `.\el-modem.exe` instead, for example `.\el-modem.exe --self-test-payload`.

### 2. Get an OK

**Windows users** can use TCP without a driver. If you want a COM port, install the optional El-Modem Virtual COM Driver from the same release before setup. The installer signs the driver locally. Read [how driver signing works](docs/WINDOWS_DRIVER.md#how-the-driver-is-signed-and-what-that-means-for-this-computer) before installing.

Run the setup wizard. It walks you through telephony, the serial port and a test call, and your SIP password goes into your platform's secret store.

```sh
./el-modem setup
```

At the **Port type** step, choose the port that suits your system:

- **Linux:** `tcp`. The default, `driver`, requires the separately installed [serialsim driver](packaging/serial/README.md).
- **macOS:** `pty` (the default) or `tcp`.
- **Windows:** `pipe` if you installed the driver, otherwise `tcp` (the default).

The wizard saves the port type. To change it, run `./el-modem setup` again. The `--serial-backend` flag only applies when creating a modem.

After setup, start the modem.

```sh
./el-modem
```

Press **F5** in the dashboard, type `AT` and press Enter.

```text
AT
OK
```

Congratulations. You have a modem. Try `ATI3` for the version or `ATI4` for the current settings. The built-in terminal shows plain ASCII, so for ANSI art, CP437 characters and file transfers use a terminal program such as SyncTERM.

### 3. Call a BBS

Connect your terminal program to El-Modem's serial port, then dial.

<details>
<summary>SyncTERM over TCP (tested on Linux)</summary>

Set the modem's port type to `tcp` (see step 2). In SyncTERM, create a **Raw** connection to `127.0.0.1`, port `9100` for the first modem. Leave flow control at **RTS/CTS**.

</details>

<details>
<summary>SyncTERM with a Windows COM port</summary>

With the driver installed, choose `pipe` as the port type in `./el-modem setup`, or create modems with `./el-modem --serial-backend pipe`. In SyncTERM, choose **Modem** and select the assigned port, such as `COM3`. Leave flow control at **RTS/CTS**.

</details>

For minicom, Tera Term and other setups, see [Serial ports](docs/SERIAL.md).

At the modem prompt, `ATZ` reloads the saved profile. Then dial, replacing `<number>` with the number, including any prefix your provider requires.

```text
ATZ
ATDT<number>
```

Watch the handshake in the dashboard. When you see `CONNECT`, the other end has the floor.

## See it work

These dashboard recordings span several builds. The startup clip shows an earlier version. Speeds are the initial connection rates. Some calls retrain as line conditions change.

<details open>
<summary><b>Inside the modem</b></summary>

|                                                                                                                                                                                      |                                                                                                                   |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------- |
| ![El-Modem starting up and answering its first AT commands](docs/demo/01-startup.gif)                                                                                                | ![Call history and event log](docs/demo/07-call-history.gif)                                                      |
| **First light.** The dashboard starts, a terminal attaches and the modem answers `AT` with `OK`.                                                                                     | **The call log.** Every call, with its link type, result and duration. Handy when things go sideways.             |
| ![ZMODEM transfer between two modems](docs/demo/02-modem-to-modem-zmodem.gif)                                                                                                        | ![Three modems in the rack](docs/demo/08-rack-three-modems.gif)                                                   |
| **Moving 128 KB the scenic route.** One El-Modem dials another through Asterisk and the other answers. They connect with V.34 and LAPM, and the caller downloads a file with ZMODEM. | **Your very own modem bank.** Three modems, one dashboard. One dials a lab host over V.34 and logs in to a shell. |

</details>

<details>
<summary><b>Who's still answering?</b></summary>

|                                                                                                                                                                                            |                                                                                                                                                                  |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| ![2600.network dial-in connecting at 31,200 bit/s](docs/demo/03-telehack-2600network.gif)                                                                                                  | ![BLADEKEEP](docs/demo/04-bbs-bladekeep.gif)                                                                                                                     |
| **2600.network's dial-in service.** Connects at 31,200 bit/s over V.34 with error control and reaches the service's login prompt.                                                          | **BLADEKEEP** (Neverwinter Nights) connects at 9,600 bit/s over V.32 with error control.                                                                         |
| ![An ISP over V.92](docs/demo/06-isp-v92-56k.gif)                                                                                                                                          | ![Empire of the Dragon](docs/demo/09-bbs-empire-of-the-dragon.gif)                                                                                               |
| **The elusive 56k connection (experimental, opt-in).** `AT+MS=V92` enables V.92. The call connects at 56,000 bit/s downstream and 40,000 bit/s upstream and reaches an ISP's login prompt. | **Empire of the Dragon** connects at 19,200 bit/s over V.34, then retrains during the call. The dashboard shows the rate change, and the BBS draws its ANSI art. |
| ![TuxedoCat](docs/demo/10-bbs-tuxedocat.gif)                                                                                                                                               | ![Wizard's Rainbow](docs/demo/11-bbs-wizards-rainbow.gif)                                                                                                        |
| **TuxedoCat Lounge**, a Wildcat! BBS, connects at 26,400 bit/s downstream and 33,600 bit/s upstream over V.34.                                                                                                                  | **ANSI art in its natural habitat.** Wizard's Rainbow connects at 14,400 bit/s over V.34, then retrains down to 9,600 bit/s receive. Real lines do that.         |

</details>

## This time, be the sysop

Modems can answer as well as dial. In the demos above, one El-Modem answers another through Asterisk, and the caller downloads a file or logs in to a shell. What you put behind the answering modem is up to you.

Run `./el-modem --modems 3` to manage three independent modems from one dashboard. On Linux without serialsim, add `--serial-backend tcp` when creating them. How many simultaneous calls your computer can sustain depends on its real-time performance.

Want to put a BBS behind one? That's still an experiment. If you try it, [tell me how it went](#did-it-connect).

## What to expect

Dial-up has always had a personality. VoIP adds a few more variables.

The same number can connect at different speeds on successive calls. Jitter and packet loss can interrupt training before you get a connection at all. New modems request LAPM error control, and whether you get it depends on the far end. If you get `NO CARRIER`, check the call log and try your terminal's redial function. El-Modem won't retry automatically.

**What about 56k?** V.90 and V.92 are experimental and off by default. The V.92 recording shows one successful login prompt at 56,000 bit/s downstream. It doesn't establish sustained transfer speed. The V.90 digital answerer has been tested with El-Modem callers and with SmartLink on a simulated line. Live calls from hardware 56k modems remain unverified. If 56k negotiation fails, El-Modem can fall back to V.34.

See [Known limitations](docs/KNOWN_LIMITATIONS.md) and the test results for [V.34](docs/V34_QUALIFICATION.md), [V.90](docs/V90_QUALIFICATION.md) and [V.92](docs/V92_QUALIFICATION.md).

## Under the hood

Your terminal sends Hayes AT commands to a virtual serial port. El-Modem generates and decodes the modem tones in software. SIP sets up the call and RTP carries the G.711 audio. IAX2 is also available.

- **Modulation** includes V.21, Bell 103, Bell 212A, V.22/V.22bis, V.23, V.32/V.32bis and V.34 up to 33,600 bit/s. New dashboard modems use V.34 automode with LAPM requested.
- **Negotiation and data handling** include V.8, V.42 LAPM, V.42bis and MNP 2-4.
- **Live tests** have reached a PPP gateway over the public telephone network with V.34 and LAPM.
- **One executable per OS.** On Windows, an optional virtual COM port driver gives each modem a real port with the RS-232 lines.

## Documentation

| Guide                                                                                                    | What it covers                             |
| -------------------------------------------------------------------------------------------------------- | ------------------------------------------ |
| [AT commands](docs/AT_COMMANDS.md)                                                                       | The Hayes command set El-Modem implements  |
| [Desktop setup](docs/DESKTOP.md)                                                                         | Dashboard, configuration, `AT&W`           |
| [Serial ports](docs/SERIAL.md), [Windows driver](docs/WINDOWS_DRIVER.md)                                 | Virtual serial prerequisites per OS        |
| [Telephony provisioning](docs/TELEPHONY_PROVISIONING.md), [Asterisk NAT](docs/ASTERISK_NAT.md)           | Connecting to a PBX or SIP trunk           |
| [Runtime requirements](docs/RUNTIME_REQUIREMENTS.md), [Linux qualification](docs/LINUX_QUALIFICATION.md) | What the builds need and what was measured |

<details>
<summary><b>Build and test from source</b></summary>

The application sources live in `lab/asterisk`. Use Docker to build the Linux executable and run the offline checks.

```sh
packaging/build.sh docker-bookworm-lto
packaging/dist/el-modem --self-test
packaging/dist/el-modem --self-test-payload
```

For source development, use Python 3.11 and install `numpy==1.26.4`, `numba==0.61.2`, `textual==0.89.1`, `tomlkit==0.13.2`, Rust/Cargo and
Maturin. Build and install the IAX2 extension into the active Python environment
with `maturin develop --release --locked --manifest-path native/iax/Cargo.toml`,
then use:

```sh
PYTHONPATH=lab/asterisk:lab/asterisk/audio-peer:packaging python lab/asterisk/el_modem.py --serial-backend pty
PYTHONPATH=lab/asterisk:lab/asterisk/audio-peer:packaging python -m unittest test_modem_desktop test_serial_port test_iax_transport test_sip_auth test_sip_uac test_sip_uas
```

Those tests do not require private recordings or dial an external number.
Other included development tests may require excluded recordings or independent
lab peers.

See the [redistribution notes](docs/REDISTRIBUTION.md) for dependencies and notices.

</details>

## Who says the evolution of the modem had to stop in 1998?

Half the fun is getting an old BBS back on the line. The other half is having a modem I can change without picking up a soldering iron.

**What's next.** Two things are on the roadmap after 1.0: a Linux driver package (a DKMS package, `.deb` first) so the serial driver installs in one step, and an RFC 2217 backend for serial over TCP.

**What I'm curious about.** These are questions, not commitments. What else could fit through a digital voice circuit? What would a conversation between three modems sound like? How would a modem link behave over Bluetooth or a cellular connection? El-Modem gives me a place to find out.

## Did it connect?

I'd love to hear what answered, what speed you got and what happened next. If you can reproduce a failure, include your OS, El-Modem version and the steps you took. Successful calls are welcome, too. [Watch the releases](https://github.com/donfanning/el-modem/releases) to follow along.

[Share a call report](https://github.com/donfanning/el-modem/issues). Please remove phone numbers, credentials and personal information from logs and screenshots first.

<!-- SEASONAL: START. Remove this whole section after Christmas. -->
## From the El-Modem advertising department

*These are fictional, period-style ads from a campaign that never ran. They are for fun, not specifications. For what El-Modem actually does, see [What to expect](#what-to-expect) and the [documentation](#documentation).*

[![Remember the Christmas you got your first modem? A boy unwraps an El-Modem box while his parents watch over coffee.](docs/ads/christmas-first-modem.png)](docs/ads/christmas-first-modem.png)

<details>
<summary>Two more from the magazine that never was</summary>

[![He got a modem for Christmas. The wrapping paper cost more.](docs/ads/christmas-wrapping-paper.png)](docs/ads/christmas-wrapping-paper.png)

[![He got her a modem for Christmas. She knows it was free.](docs/ads/christmas-she-knows.png)](docs/ads/christmas-she-knows.png)

</details>
<!-- SEASONAL: END -->

## About

I'm **Don Fanning** ([donfanning](https://github.com/donfanning)). I built El-Modem from years of telephony and VoIP experience. See [Credits](CREDITS.md) for the people and projects behind it.

The Community Edition uses [AGPL-3.0-or-later](LICENSE). [NOTICE](NOTICE) covers commercial licensing. Outside code contributions are on hold pending a contributor agreement. [Bug reports](CONTRIBUTING.md) are welcome.
