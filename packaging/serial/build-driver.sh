#!/bin/sh
# Build the driver by hand, for systems without the .deb or .rpm package. Does not load or install it.
set -eu
if [ "$#" -ne 1 ]; then echo "Usage: $0 /absolute/new-build-directory" >&2; exit 2; fi
case "$1" in /*) ;; *) echo 'Use an absolute build directory' >&2; exit 2;; esac
sh "$(dirname "$0")/fetch-source.sh" "$1"
(cd "$1" && make)
echo "Built $1/serialsim.ko; module installation/signing is a separate administrator step."
