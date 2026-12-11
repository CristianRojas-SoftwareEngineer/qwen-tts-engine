// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// Las pruebas con el modelo comparten el número de hilos de BLAS, que es global al proceso:
/// si dos síntesis corren a la vez, el orden de las sumas cambia y los bits dejan de coincidir.
/// Se ejecutan una a una (también dentro de un mismo binario de pruebas).
pub static MODEL_LOCK: Mutex<()> = Mutex::new(());

/// Carpeta temporal de una prueba. Se borra al soltar la guarda, también si la prueba falla,
/// porque `Drop` corre al desenrollar el pánico.
#[allow(dead_code)] // no todos los binarios de prueba que comparten este módulo lo usan
pub struct TestDir(PathBuf);

#[allow(dead_code)] // no todos los binarios de prueba que comparten este módulo lo usan
impl TestDir {
    /// Crea la carpeta `name` en el temporal del proceso (`std::env::temp_dir`, que Cargo apunta a
    /// `target`), descartando un resto previo.
    pub fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(name);
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
