#!/usr/bin/env bash
# SPDX-License-Identifier: MPL-2.0
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# Instala PowerShell 7.4.6 para la carga sintética (scripts/SyntheticLoad.ps1)
# en Linux y macOS, y lo deja en el PATH vía $BASH_ENV.
set -euo pipefail
case "$(uname -s)-$(uname -m)" in
  Linux-x86_64) arch=linux-x64 ;;
  Linux-aarch64) arch=linux-arm64 ;;
  Darwin-arm64) arch=osx-arm64 ;;
  *) echo "Plataforma sin PowerShell previsto: $(uname -sm)"; exit 1 ;;
esac
mkdir -p "$HOME/pwsh"
curl -fsSL --retry 3 "https://github.com/PowerShell/PowerShell/releases/download/v7.4.6/powershell-7.4.6-$arch.tar.gz" | tar -xz -C "$HOME/pwsh"
chmod +x "$HOME/pwsh/pwsh"
echo 'export PATH="$HOME/pwsh:$PATH"' >> "$BASH_ENV"
echo 'export DOTNET_SYSTEM_GLOBALIZATION_INVARIANT=1' >> "$BASH_ENV"
DOTNET_SYSTEM_GLOBALIZATION_INVARIANT=1 "$HOME/pwsh/pwsh" -NoProfile -Command '$PSVersionTable.PSVersion.ToString()'
