#!/bin/bash
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
build=$(mktemp -d)
trap 'rm -rf "$build"' EXIT

xcrun swiftc -parse-as-library -swift-version 6 -target arm64-apple-macosx13.0 \
    "$root/macos/PiLocalApp.swift" "$root/macos/tests/SmokeTests.swift" -o "$build/smoke-tests"
"$build/smoke-tests"
