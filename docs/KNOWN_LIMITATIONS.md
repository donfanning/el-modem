# Known limitations

## Some calls fail during V.34 training

Most dial-up systems we tested over VoIP phone lines connect. A few do not: V.34
training stops or restarts, and the call normally ends with `NO CARRIER`. We have not
established whether the cause is in El-Modem, the far end or the phone route.

## Some systems answer differently from call to call

A few systems we call do not answer the same way each time. The same number may
offer V.34 on one call and V.22bis on the next, or connect on one call and fail
training on the next. If a call fails, a redial often succeeds.

## No second try at a lower standard

If the far end agrees to V.34 and training then fails, El-Modem ends the call. It
cannot switch to an older standard such as V.32bis within the same call, and it does
not redial by itself. Each new call starts again from everything you have enabled.
Use your terminal program's redial feature to try again.

The one exception is 56k: when V.90 or V.92 cannot start, El-Modem continues the same
call as V.34.

## 56k is off by default

The factory setting is V.34 automode, up to 33600 bit/s. 56k downstream (V.90 and
V.92) needs `AT+MS=V92` (or `AT+MS=V90`). El-Modem can also act as the digital (server) side of a 56k
call. That side has been tested against El-Modem and against the SmartLink software modem in a simulated
line, but not against a hardware 56k modem on a live phone line.

## Bell 212A and V.23: partly tested on live phone lines

Bell 212A connects at 1200 bit/s with error correction against the SmartLink software
modem in both directions on a simulated line. We have not reached a Bell 212A answerer on
a live line: the US systems we can call answer 1200 bit/s with V.22. Automode connects to
them, but a call forced to Bell 212A (`AT+MS=B212`) does not. Forced to Bell 212A and
answered by a Bell 103 system, El-Modem steps down to 300 bit/s (tested live).

V.23 (`AT+MS=V23,0`) has been tested live when dialling out: El-Modem picks the channel
the far end leaves free and exchanged text both ways with a videotex-style host. Answering
V.23 calls has been tested only in simulation. V.23 has no error correction.

## Answering 300 bit/s callers

When answering in automode, El-Modem answers a Bell 103 caller at 300 bit/s (tested
against SmartLink on a simulated line). A V.21 caller that waits to hear the answering
modem's tone before it sends anything is not answered in automode, because the automode
answer never sends that tone; set `AT+MS=V21,0` to answer such callers.
