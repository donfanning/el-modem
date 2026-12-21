# Connecting a terminal program to el-modem

`el-modem` presents a Hayes-style AT modem. The Linux desktop defaults to native
virtual serial with the separately installed [driver prerequisite](../packaging/serial/README.md).
See [desktop configuration](DESKTOP.md). PTY and TCP are explicit alternatives;
their signal behavior differs from native virtual serial.

## Linux and macOS: explicit legacy pseudo-terminal interface
    el-modem --link ~/.el-modem0 --line-mode ms ...
    minicom -D ~/.el-modem0
The program prints the PTY name and, with `--link`, creates the symlink. Closing the terminal drops DTR; the modem hangs
up according to `AT&D` (default: hang up). Run minicom with a hang-up string of `~~+++~~ATH`.

The exact published macOS rc1 passed real minicom command sessions, close/reopen
on the same PTY and clean teardown on both Intel and ARM macOS15.7.9. See
[macOS qualification and usage](MACOS_PTY_QUALIFICATION.md). Disable minicom's
hardware/software flow control for this PTY. This does not qualify physical
modem-control signals or connected-call hangup behavior.

## Linux and macOS: real serial device

Choose the `device` backend for a physical or USB serial adapter. The modem
process opens and exclusively owns the tty while it runs; the dashboard
terminal is multiplexed through the worker, so it does not compete for the
device. Set the backend, absolute device path, and DTE baud in the per-modem
instance dialog, or at launch:

```sh
el-modem --modems 1 --serial-backend device \
  --serial-device /dev/ttyUSB0 --serial-baud 115200
```

Typical paths are `/dev/ttyUSB0` or `/dev/ttyACM0` on Linux and
`/dev/cu.usbserial-*` or `/dev/cu.usbmodem*` on macOS. Select `pty` instead for
the built-in virtual port. The backend is switchable per modem; stop the modem
before changing the selection or device path. Device paths must be absolute,
baud rates must be supported by the host OS, and one physical port can belong
to only one modem instance. The backend configures raw 8-bit serial and
supports DTR/DCD/RTS/CTS signals when the adapter and driver expose them. Some
USB adapters omit modem-control lines; those signals then remain unknown.

The native implementation is POSIX-based and has unit coverage using a PTY.
That verifies its byte path and ownership behavior; it is not a qualification
of every physical adapter or platform-specific control-line behavior. Ensure
the user running El-Modem has permission to open the selected device.

## Windows: El-Modem Virtual COM Driver and the pipe backend

`--serial-backend pipe` works with the El-Modem Virtual COM Driver, a separate installer
(`el-modem-driver-<version>-windows-x86_64-setup.exe`). It presents real COM ports; the program that wants
a modem opens the COM port and El-Modem never does. The driver connects each port to El-Modem through a
named pipe, which El-Modem creates:

```text
el-modem --serial-backend pipe --modems 1
```

Terminals then open the port the driver presents (`COM3`, say). No `--serial-device` is needed: the first
port's pipe is `\\.\pipe\ElModemSerial`, further ports use `ElModemSerial2`, `ElModemSerial3`, ..., and
`--modems N` gives modem *n* the *n*-th pipe. `--serial-device ElModemSerial2` names one explicitly. The modem runs unprivileged and never installs
or configures the driver.

The pipe carries the full RS-232 interface, not just bytes: DTR, RTS, BREAK and the line settings reach
El-Modem, and DCD, DSR, CTS, RI and BREAK reach the terminal. `&D`, `&C`, `&S` and `&K3` therefore behave as
on a hardware external modem, and `RING` also pulses RI. With no El-Modem running, the port reads DCD, DSR,
CTS and RI low and nothing answers. The dashboard ASCII terminal cannot attach to a pipe; open a terminal
program on the COM port instead.

Each modem needs an exclusive pipe endpoint. The supervisor rejects duplicate names after normalization
(Windows pipe names are case insensitive). Installing, several ports, uninstalling, how the driver is
signed and what that means for the computer: [WINDOWS_DRIVER.md](WINDOWS_DRIVER.md).

## Windows: native COM backend

`--serial-backend com` owns one end of an already-installed virtual COM
pair and drives real modem-control lines (CTS/RTS hardware flow
control, DTR presence/drop, DCD carrier). It is the Windows counterpart
to the Linux driver backend. The modem runs unprivileged and never
installs or configures the driver.

This backend needs a virtual COM pair supplied by something else: a
physical modem, or a third-party pair such as com0com. It is the legacy
route for real RTS/CTS gating between two COM ports. See the
[com0com prerequisite](../packaging/com0com/README.md) for the pairing
tool.

With a virtual pair, create it once as administrator, wiring the terminal
side so DSR is independent of carrier. Using COM3 ↔ COM4 as the example:

```powershell
setupc.exe install PortName=COM3,dsr=on PortName=COM4
```

Then point the instance at the modem side and pick a baud:

```text
AT+CFG="serial.device","COM4"
AT+CFG="serial.baud","115200"
```

or `el-modem --serial-backend com --serial-device COM4 --serial-baud 115200`.
Each modem needs its own pair; the supervisor rejects duplicate devices.
`&K1`/`&K3` enforce real RTS/CTS on this backend.

RI has no independent pin in a statically wired virtual pair: two DCE
outputs (DTR, RTS) cannot drive three independent peer inputs (DCD, CTS,
RI). Incoming-ring detection still reaches terminals as the Hayes `RING`
result code. The dashboard ASCII terminal cannot take over a COM port
whose peer is unknown; attach a terminal program to the paired port.

## Every OS: TCP serial
    el-modem --serial-tcp 127.0.0.1:9100 ...
The modem listens on that port; one client at a time is the terminal. Disconnecting is a DTR drop. On Windows this is the
legacy single-DCE default (127.0.0.1:9100). Use a raw TCP client (PuTTY "Raw", `ncat 127.0.0.1 9100`);
this is a byte stream, not a Telnet protocol endpoint.

### Windows programs that insist on a COM port
Windows COM applications can use an external virtual COM pair and raw TCP
redirector. The published rc1 passed identity, S-register readback and reset
through **com0com 3.0.0.0 → com2tcp 1.3.0.0 → Tera Term 5.7.1**, with kernel
test-signing disabled on the documented Server 2022 VM. See the
[tested installation procedure and limits](WINDOWS_COM_QUALIFICATION.md).
That record is historical and the COM41/COM42 port numbers in it refer to
that run, not to a current arrangement.

1. Install the official signed com0com package and create a pair, such as COM3 ↔ COM4.
2. Start the modem's TCP DTE listener, for example `127.0.0.1:9100`.
3. Run `com2tcp.exe \\.\COM4 127.0.0.1 9100` and open COM3 in the terminal.

Use raw TCP, not Telnet. These tools are third-party dependencies and are not
bundled. The bridge qualifies byte/AT communication; full RS232 modem-control
signals and Windows 10/11 Secure Boot/HVCI deployment are not established by this
result.

## Using SyncTERM

<!-- DRAFT, uncommitted. Tested 2026-12-21. Re-run the Windows route on the 1.0 exe once public CI builds it. -->

SyncTERM draws ANSI colour and CP437 characters and does ZMODEM, so it suits BBSes. The dashboard's
F5 terminal does not: it shows plain ASCII, and every other byte appears as hex. Two routes work.

### Any OS: Raw over TCP (tested on Linux)

Put the modem's serial port on TCP: start `el-modem --serial-backend tcp` when the modems are created
(first run, or `--modems N`), or set `serial.backend = "tcp"` in that modem's `[[modem]]` table in
`el-modem.toml`. Modem 1 listens on `127.0.0.1:9100`, modem 2 on `9101`, and so on; the dashboard
shows the port in the rack, for example `:9100`.

In SyncTERM, add an entry with connection type **Raw**, address `127.0.0.1` and the modem's port, then
dial with `ATDT`. Tested on Linux: AT commands, a call to `CONNECT 33600/ARQ/V34/LAPM`, a 128 KB ZMODEM
download (byte-exact), ANSI colours, cursor positioning and CP437 box-drawing, `+++` / `ATH0` to hang up,
and `NO CARRIER` when the far end logs out. Raw over TCP does not depend on the operating system, but
macOS was not tested.

### Windows: Modem connection on the virtual COM port

Installing the El-Modem Virtual COM Driver is not enough on its own: on Windows the modem's serial
backend defaults to TCP, so the modem must be set to use the driver's port. `el-modem setup` creates
one per modem once the driver is installed (for example `COM4 (pipe ElModemSerial2)`), or start with
`--serial-backend pipe` when creating modems. Then add a SyncTERM entry with connection type **Modem**
and the modem device set to that port (`COM3`, say). Tested: the port opens without a DTR
error, SyncTERM's init and dial strings work and result codes come back, a call reached
`CONNECT 2400/ARQ/LAPM`, ANSI and CP437 displayed correctly, and a 16 KB ZMODEM download was
byte-exact. SyncTERM's **Serial** connection type was not tested separately.

Without the driver, El-Modem on Windows already listens on TCP, so modem 1 is on `127.0.0.1:9100` and
the Raw route above applies. That was not tested on Windows.

### Flow control

Leave SyncTERM's flow control at **RTS/CTS**, its default. With **None**, SyncTERM drops RTS, El-Modem
holds its replies (the default `&K3` honours RTS), and SyncTERM reports "Modem Not Responding".

### What does not work

SyncTERM's **Serial** and **Modem** connection types on a Linux or macOS pseudo-terminal fail, because a
PTY has no DTR line and SyncTERM reports "Cannot Raise DTR". Use Raw over TCP there.
