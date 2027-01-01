# Redistribution review

The community license is AGPL-3.0-or-later from 1.0 (earlier
releases stay GPL-3.0-or-later), with a separate commercial licensing
route I selected. Commercial terms and the contributor agreement
remain to be finalized. Attribution is not a license grant.
The credits and [source provenance record](SOURCE_PROVENANCE.md) preserve the
reference history, including Fisher's attribution request and the subsequent
spec-derived V.32 re-expression. I do not assert that Rossi's MIT notice licenses
the cached original Fisher files or that the re-expression was clean-room.

| Component | Role | Publication handling |
| --- | --- | --- |
| Original modem/TUI/SIP code | Application | AGPL-3.0-or-later; owner provenance review completed 2026-12-15 |
| CPython | Bundled interpreter | PSF license and included notices; inspect actual build |
| NumPy | DSP dependency | BSD notices and licenses of included numerical libraries |
| Numba / llvmlite / LLVM | Optional compiled DSP, in the downloads through 1.1.0; later builds leave it out and use it for development and tests only | Review pinned package license files and bundled LLVM notices for every release that contains it |
| Textual / Rich and dependencies | TUI | MIT and each actual transitive dependency's notices |
| tomlkit | Configuration file (`el-modem.toml`) reading and comment-preserving writing | MIT; retain the license file |
| PyInstaller | Executable builder/bootloader | GPL exception permits applications under other licenses; retain required notices |
| Windows UMDF2 source overlay and reconstruction helper | Separate virtual COM driver | MS-PL; pinned Microsoft baseline and original notices retained; no binary, certificate or private key included |
| serialsim (Corey Minyard) and our patches | Separate Linux driver package, `el-modem-serial-dkms` | GPL-2.0-or-later; the package is the complete patched source with licence, revision and patches |
| SpanDSP / minimodem | Optional independent lab references | Excluded from this preview; separate upstream repositories |
| Smart Link modem blob | Independent lab peer | Excluded; do not redistribute |
| Third-party audio and derived fixtures | Private regression corpus | Excluded pending explicit redistribution rights |
| ITU standards PDFs | Specifications | Excluded; reference standards rather than redistributing PDFs |

Primary references:

- [PyInstaller license and application exception](https://pyinstaller.org/en/stable/license.html)
- [Numba license](https://github.com/numba/numba/blob/main/LICENSE)
- [llvmlite licenses](https://github.com/numba/llvmlite)
- [Textual license](https://github.com/Textualize/textual/blob/main/LICENSE)
- [tomlkit license](https://github.com/python-poetry/tomlkit/blob/master/LICENSE)
- [Python license](https://docs.python.org/3/license.html)
- [NumPy license](https://github.com/numpy/numpy/blob/main/LICENSE.txt)

## Release 1.1.0

The [1.1.0 release](https://github.com/donfanning/el-modem/releases/tag/v1.1.0) supplies a
[notice supplement](https://github.com/donfanning/el-modem/releases/download/v1.1.0/el-modem-1.1.0-notice-supplement.zip)
and a [source supplement](https://github.com/donfanning/el-modem/releases/download/v1.1.0/el-modem-1.1.0-source-supplement.tar.gz)
alongside the binaries. The application source and build scripts for those binaries are at
[the release source revision](https://github.com/donfanning/el-modem/tree/41ee0be80f9e2f6b7b89ebd1d2deae96a1514c5a)
(tag `v1.1.0`). Corrections on the main branch do not change the source embedded in those bytes.
The 1.1.0 executables embed CPython 3.11.13 on Linux (built on AlmaLinux 8) and 3.11.9 on Windows and macOS.
The virtual COM driver installer attached to 1.1.0 is the 1.0.0 one, unchanged.

## Release 1.0.1

The [1.0.1 release](https://github.com/donfanning/el-modem/releases/tag/v1.0.1) supplies a
[notice supplement](https://github.com/donfanning/el-modem/releases/download/v1.0.1/el-modem-1.0.1-notice-supplement.zip)
and a [source supplement](https://github.com/donfanning/el-modem/releases/download/v1.0.1/el-modem-1.0.1-source-supplement.tar.gz)
alongside the binaries. The application source and build scripts for those binaries are at
[the release source revision](https://github.com/donfanning/el-modem/tree/ca623b0612d5dcc672799a28688850d9469eb820)
(tag `v1.0.1`). Corrections on the main branch do not change the source embedded in those bytes.
The 1.0.1 executables embed CPython 3.11.13 on Linux (built on AlmaLinux 8) and 3.11.9 on Windows and macOS.
The virtual COM driver installer attached to 1.0.1 is the 1.0.0 one, unchanged.

## Release 1.0.0

The [1.0.0 release](https://github.com/donfanning/el-modem/releases/tag/v1.0.0) supplies a
[notice supplement](https://github.com/donfanning/el-modem/releases/download/v1.0.0/el-modem-1.0.0-notice-supplement.zip)
and a [source supplement](https://github.com/donfanning/el-modem/releases/download/v1.0.0/el-modem-1.0.0-source-supplement.tar.gz)
alongside the binaries. The application source and build scripts for those binaries are at
[the release source revision](https://github.com/donfanning/el-modem/tree/0f1b8dab85586ff3aff4e13ee21f57e46abf94df)
(tag `v1.0.0`). Corrections on the main branch do not change the source embedded in those bytes.
The 1.0.0 executables embed CPython 3.11.13 on Linux (built on AlmaLinux 8) and 3.11.9 on Windows and macOS.

## Historical: the experimental `v0.1.0-rc1` release

The rest of this section describes the first experimental release as it stood then.

Experimental `v0.1.0-rc1` binaries are already published. Each archive includes
the actual executable's package/native-library inventory, collected notices,
qualification reports and member hashes. This collection identifies build
providers; it does not by itself close static/transitive-code or corresponding
source review. Each archive currently records `REVIEW_REQUIRED`.

The release now also supplies a [notice supplement](https://github.com/donfanning/el-modem/releases/download/v0.1.0-rc1/el-modem-0.1.0-rc1-notice-supplement.zip)
and [source supplement](https://github.com/donfanning/el-modem/releases/download/v0.1.0-rc1/el-modem-0.1.0-rc1-source-supplement.tar.gz).
They correct the omitted CPython SHA3 and Numba vendored-code notices and provide
61 upstream/application source archives plus build recipes. All 78 embedded
application modules and the specification match the release source; Windows'
exact CRLF builder form accompanies the normal Git/LF form. The supplement's
README and source index state the GNU runtime mappings and review limits.
Existing executables and their initial manifest statuses are unchanged.

I retain these documented provenance limits for the experimental GPL RC.
I review provenance before a stable release, and commercial terms get legal
review before any commercial license is granted. This
policy does not grant rights over somebody else's work or override dependency
licenses; contributor/commercial terms remain to be finalized.

The CI artifacts of that time used CPython 3.11.17 on Linux and 3.11.9 on Windows/macOS.
The older qualified Linux LTO executable and its Debian source bundle are
different builds. Do not substitute their dependency versions or qualification
results for the released executables. Windows deliberately excludes Microsoft
runtime DLLs; the x64 Visual C++ Redistributable is a prerequisite downloaded
from Microsoft by the optional installer.

The application source and build scripts for that release are at
[its immutable release source revision](https://github.com/donfanning/el-modem/tree/9fd8af82f497b472869007c5623bb24063846ce9).

## Delivering source with binaries

Supply exact required dependency sources and retained notices alongside the
binary downloads; local-only source archives are not public source delivery.
The [AGPLv3 network-distribution conditions](https://www.gnu.org/licenses/agpl-3.0.html#section6)
(section 6, the same terms as GPLv3) are the primary reference for that delivery review.

Private historical notes, credentials, service configuration and call and audio
recordings remain excluded. The demonstration clips in `docs/demo` are screen
recordings of the El-Modem dashboard, published from an explicit filename list. Public updates come from reviewed explicit source paths;
private Git branches/tags and sibling reference projects are not published.
