#!/bin/sh
# Build el-modem-serial-dkms-<version>-1.noarch.rpm: the patched driver source for DKMS. Needs git and rpmbuild;
# compiles nothing and installs nothing. The same inputs and the same rpmbuild give the same file.
set -eu
if [ "$#" -ne 1 ]; then echo "Usage: $0 /absolute/output-directory" >&2; exit 2; fi
case "$1" in /*) ;; *) echo 'Use an absolute output directory' >&2; exit 2;; esac
here=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
work=$(mktemp -d); trap 'rm -rf "$work"' EXIT
. "$here/stage.sh"
clean_root
fill rpm/el-modem-serial-dkms.spec > "$work/driver.spec"
mkdir -p "$1"
rpmbuild -bb --quiet --define "_topdir $work/rpm" --define "_rpmdir $work/out" --define "staged $root" \
    --define '_buildhost el-modem' --define 'use_source_date_epoch_as_buildtime 1' \
    --define 'clamp_mtime_to_source_date_epoch 1' "$work/driver.spec"
cp "$work/out/noarch/el-modem-serial-dkms-$version-1.noarch.rpm" "$1/"
