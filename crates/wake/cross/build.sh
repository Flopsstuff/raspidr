#!/usr/bin/env bash
# Cross-build raspidr-wake for the Pi from the Mac:   crates/wake/cross/build.sh [more cargo arguments]
#
# The knob builds with rustup alone.  tract does not: tract-linalg compiles its ARM kernels (assembly, and C for the
# SVE ones the Pi's Cortex-A53 never runs) with a C compiler.  Apple's clang can do that for aarch64 Linux, but there
# is no sysroot, so the three libc headers those C files include come from cross/include — declarations only, the
# functions themselves are in the musl libc that rustup ships and links.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
cd "$here/../../.."
export CC_aarch64_unknown_linux_musl="${CC_aarch64_unknown_linux_musl:-/usr/bin/clang}"
export AR_aarch64_unknown_linux_musl="${AR_aarch64_unknown_linux_musl:-/usr/bin/ar}"
export CFLAGS_aarch64_unknown_linux_musl="-ffreestanding -isystem $here/include"
unset CPPFLAGS  # a Homebrew include path here ends up on the command line of the cross compiler
# The workspace profile (size, fat LTO, one codegen unit) takes 13 minutes over tract and buys nothing: the time goes
# into its assembly kernels.
export CARGO_PROFILE_RELEASE_OPT_LEVEL=3 CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
exec cargo build -p raspidr-wake --release --target aarch64-unknown-linux-musl "$@"
