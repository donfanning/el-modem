#!/bin/sh
# Build el-modem-serial-dkms_<version>_all.deb: the patched driver source for DKMS. Needs git and dpkg-deb;
# compiles nothing and installs nothing. The same inputs give the same file.
set -eu
if [ "$#" -ne 1 ]; then echo "Usage: $0 /absolute/output-directory" >&2; exit 2; fi
case "$1" in /*) ;; *) echo 'Use an absolute output directory' >&2; exit 2;; esac
here=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
work=$(mktemp -d); trap 'rm -rf "$work"' EXIT
. "$here/stage.sh"
mkdir -p "$root/DEBIAN"
fill deb/copyright > "$doc/copyright"
size=$(du -sk "$root/usr" | cut -f1)
for file in control postinst prerm postrm; do fill "deb/$file" > "$root/DEBIAN/$file"; done
(cd "$root" && find usr -type f | LC_ALL=C sort | xargs md5sum) > "$root/DEBIAN/md5sums"
clean_root
mkdir -p "$1"
dpkg-deb --root-owner-group -Zxz --build "$root" "$1/el-modem-serial-dkms_${version}_all.deb"
