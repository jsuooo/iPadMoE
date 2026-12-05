#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
./scripts/bootstrap.sh
if [[ ! -d vendor/llama.cpp/build-apple/llama.xcframework ]]; then
  (cd vendor/llama.cpp && ./build-xcframework.sh ios-device ios-sim)
fi
xcodegen generate
mkdir -p build
xcodebuild -project iPadMoE.xcodeproj -scheme iPadMoE -configuration Release \
  -destination 'generic/platform=iOS' -derivedDataPath build/DerivedData \
  CODE_SIGNING_ALLOWED=NO build
mkdir -p build/unsigned/Payload
cp -R build/DerivedData/Build/Products/Release-iphoneos/iPadMoE.app build/unsigned/Payload/
(cd build/unsigned && zip -qry ../iPadMoE-unsigned.ipa Payload)
