#!/usr/bin/env bash
# SPDX-License-Identifier: MPL-2.0
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# Empaqueta el binario compilado en dist/<paquete>.<ext> (tar.gz o zip) con
# LICENSE, NOTICE y THIRD-PARTY-LICENSES.md dentro de la carpeta del paquete.
# Uso: ci-empaquetar.sh <triple> <binario> <suelto:si|no>
# El tercer argumento guarda además el binario suelto en dist/bin-<triple>/
# para la comprobación en sala limpia (solo Linux).
set -euo pipefail
source scripts/ci-common.sh
triple="$1"
binario="$2"
suelto="${3:-no}"
ext=tar.gz
[ "$triple" = "x86_64-pc-windows-gnu" ] && ext=zip
name="qwen-tts-engine-$(release_version)-$triple"
rm -rf staging
mkdir -p "staging/$name" dist
cp "$binario" LICENSE NOTICE THIRD-PARTY-LICENSES.md "staging/$name/"
if [ "$ext" = zip ]; then
  /c/Windows/System32/tar.exe -a -c -f "dist/$name.zip" -C staging "$name"
else
  tar -czf "dist/$name.tar.gz" -C staging "$name"
fi
if [ "$suelto" = si ]; then
  mkdir -p "dist/bin-$triple"
  cp "$binario" "dist/bin-$triple/qwen_tts"
fi
ls -l dist
