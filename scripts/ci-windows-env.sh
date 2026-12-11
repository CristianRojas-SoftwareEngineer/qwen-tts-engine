#!/usr/bin/env bash
# SPDX-License-Identifier: MPL-2.0
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# Prólogo de entorno MSYS2/OpenBLAS para los pasos bash.exe de Windows.
# En unix ese entorno persiste entre pasos vía $BASH_ENV; en Windows cada paso
# arranca un proceso nuevo, así que este script se carga (`source`) al frente
# de cada comando. El contenido es siempre el mismo: toolchain UCRT64 y el
# OpenBLAS propio de C:/openblas.
export PATH="/c/msys64/ucrt64/bin:$HOME/.cargo/bin:$PATH"
export OPENBLAS_LIB_DIR=C:/openblas/lib
