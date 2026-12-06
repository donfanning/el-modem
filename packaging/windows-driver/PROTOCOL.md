# Virtual COM pipe protocol, version 2

This is the link between the El-Modem virtual COM driver (`WUDFHost.exe`, the
pipe **client**) and El-Modem's `pipe` serial backend (the pipe **server**,
`\\.\pipe\ElModemSerial` by default, or the port's `ElModemPipeName`).

Version 1 carried bytes only. Version 2 carries the full RS-232 interface of
an external modem: every line works in both directions, so the port behaves
like a COM port with a real modem on the end of its cable.

| Direction | Signals |
|---|---|
| DTE → modem (the terminal program drives them) | DTR, RTS, BREAK, line settings (baud, data bits, parity, stop bits), port open/closed |
| Modem → DTE (El-Modem drives them) | DCD, DSR, CTS, RI, BREAK |

## Framing

- The pipe is created with `PIPE_TYPE_MESSAGE | PIPE_READMODE_MESSAGE`, and
  the client sets `PIPE_READMODE_MESSAGE` on its handle.
- One pipe message is one protocol message. No message spans two pipe messages
  and no pipe message holds two protocol messages, so binary data (PPP, ZMODEM)
  can never be mistaken for control.
- Every message is a 1-byte type followed by a payload. Integers are
  little-endian.
- The largest message is 1 + 4096 bytes. A larger message, or a message that
  is too short for its type, is a protocol error.
- A protocol error closes the connection: the driver closes its handle and the
  server re-arms a fresh instance.
- An **unknown type is ignored**, so a peer can add optional messages without
  a version bump.

## Messages

| Type | Name | Direction | Payload |
|---|---|---|---|
| `0x01` | HELLO | both | `magic[4] = "ELVC"`, `version u16 = 2`, `flags u16 = 0` |
| `0x02` | DATA | both | 1..4096 bytes |
| `0x10` | CONTROL | driver → modem | `u8`: `0x01` DTR, `0x02` RTS, `0x04` OPEN (an application has the COM port open) |
| `0x11` | LINE | driver → modem | `baud u32`, `data_bits u8` (5..8), `parity u8` (0 none, 1 odd, 2 even, 3 mark, 4 space), `stop_bits u8` (0 one, 1 one-and-a-half, 2 two) |
| `0x12` | BREAK | driver → modem | `u8`: 1 BREAK asserted, 0 released |
| `0x20` | STATUS | modem → driver | `u8`: `0x10` CTS, `0x20` DSR, `0x40` RI, `0x80` DCD (the Win32 `MS_*_ON` bits) |
| `0x21` | BREAK | modem → driver | `u16`: duration in ms of a BREAK sent to the DTE |

## Session

1. **Driver:** connects to the pipe and sends HELLO.
2. **Server:** replies HELLO, then STATUS.
3. **Driver:** sends CONTROL and LINE, with the current state. The server then
   knows every line without waiting for a change.
4. **Either side:** after that, sends a control message whenever its state
   changes, and DATA at any time.

**Before HELLO completes**, the driver treats the modem as absent. Its rules
for that state, the same as when no El-Modem is running:
- DCD, DSR, CTS and RI read low.
- Bytes the application writes go nowhere, as on a cable with nothing attached.
- Writes held by CTS flow control wait until their write timeout.

A **version mismatch** closes the connection, and the driver logs it. There is
no fallback to version 1, and the driver no longer answers AT commands itself.

## Flow control

- **Hardware flow control is done by the lines, as on a real cable.**
  - The driver honours the application's `SERIAL_HANDFLOW`. CTS (or DSR)
    output flow control holds the driver's transmit buffer while the modem
    holds the line low.
  - RTS (or DTR) handshake mode drops the line when the driver's receive
    buffer fills, and raises it when it drains.
  - El-Modem applies `&K3` exactly as with a physical modem: it holds output
    while RTS is low, and drops CTS when its own transmit backlog is too high.
- **The pipe also exerts backpressure.** When the driver's receive buffer is
  full it stops reading the pipe, so El-Modem's writes stall instead of being
  dropped. Data is never discarded for want of space.
- **XON/XOFF is in-band data**, handled by whichever end the application
  configured. The protocol does nothing special for it.

## Mapping to El-Modem

| Line | El-Modem behaviour |
|---|---|
| DTR | Off → on: terminal present. On → off: a DTR drop, acted on per `&D0..&D3`. |
| RTS | `&K3`: El-Modem output is held while RTS is low. |
| OPEN | Whether a terminal program has the port open (`terminal_present`). |
| BREAK (from DTE) | Handed to the V.42 / `\K` break handling. |
| LINE | Recorded and shown. Speed is nominal on a virtual port. |
| DCD | `&C1`: follows carrier. `&C0`: always on. |
| DSR | `&S0`: always on while El-Modem is running. `&S1`: on from the start of a call handshake until the call ends. |
| CTS | On while El-Modem can accept data. Under `&K3`, dropped while the transmit backlog is over the threshold. |
| RI | Follows the ringing cadence of an incoming call. |
| BREAK (to DTE) | `send_break(ms)` (V.42 / `\K` break). |
