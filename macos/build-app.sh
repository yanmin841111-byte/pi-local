#!/bin/bash
set -euo pipefail

if [[ $(uname -s) != Darwin || $(uname -m) != arm64 ]]; then
    echo 'Pi Local.app requires macOS on Apple Silicon.' >&2
    exit 1
fi

root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
mkdir -p "$root/dist"
staging=$(mktemp -d "$root/dist/.app-build.XXXXXX")
trap 'rm -rf "$staging"' EXIT
app="$staging/Pi Local.app"
contents="$app/Contents"
mkdir -p "$contents/MacOS"

export MACOSX_DEPLOYMENT_TARGET=13.0
build_dir="$root/target/macos"
cargo build --locked --release --target aarch64-apple-darwin --target-dir "$build_dir"
install -m 755 "$build_dir/aarch64-apple-darwin/release/pi-local" "$contents/MacOS/pi-local"
install -m 644 macos/Info.plist "$contents/Info.plist"
xcrun swiftc -O -parse-as-library -swift-version 6 -target arm64-apple-macosx13.0 \
    macos/PiLocalApp.swift macos/PiLocalMain.swift -o "$contents/MacOS/PiLocal"

# Ad-hoc signing is for local use. Distribution requires Developer ID signing and notarization.
codesign --force --sign - "$contents/MacOS/pi-local"
codesign --force --sign - "$app"
codesign --verify --deep --strict "$app"

output="$root/dist/Pi Local.app"
rm -rf "$output"
mv "$app" "$output"
printf 'App ready: %s\n' "$output"
