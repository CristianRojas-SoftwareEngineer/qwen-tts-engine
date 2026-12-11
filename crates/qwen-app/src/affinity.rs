// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Afinidad de hilos SMT en Win32: restringe el proceso a un hilo lógico por
//! núcleo físico en sistemas con un solo grupo de procesadores para evitar
//! contención SMT del planificador de Windows.

#[cfg(target_os = "windows")]
mod win32 {
    const RELATION_PROCESSOR_CORE: u32 = 0;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct GroupAffinity {
        mask: usize,
        group: u16,
        reserved: [u16; 3],
    }

    #[repr(C)]
    struct ProcessorRelationship {
        flags: u8,
        efficiency_class: u8,
        reserved: [u8; 20],
        group_count: u16,
        group_mask: [GroupAffinity; 1],
    }

    #[repr(C)]
    struct SystemLogicalProcessorInformationEx {
        relationship: u32,
        size: u32,
        processor: ProcessorRelationship,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetActiveProcessorGroupCount() -> u16;
        fn GetLogicalProcessorInformationEx(
            relationship_type: u32,
            buffer: *mut u8,
            returned_length: *mut u32,
        ) -> i32;
        fn GetCurrentProcess() -> isize;
        fn GetProcessAffinityMask(
            h_process: isize,
            lp_process_affinity_mask: *mut usize,
            lp_system_affinity_mask: *mut usize,
        ) -> i32;
        fn SetProcessAffinityMask(h_process: isize, dw_process_affinity_mask: usize) -> i32;
    }

    pub fn pin_one_thread_per_core(silent: bool) -> usize {
        unsafe {
            if GetActiveProcessorGroupCount() > 1 {
                if !silent {
                    eprintln!(
                        "Afinidad: varios grupos de procesadores; no se restringe a un hilo por núcleo"
                    );
                }
                return std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(1);
            }
            let mut len: u32 = 0;
            GetLogicalProcessorInformationEx(
                RELATION_PROCESSOR_CORE,
                std::ptr::null_mut(),
                &mut len,
            );
            if len == 0 {
                return std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(1);
            }
            let mut buf = vec![0u8; len as usize];
            if GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, buf.as_mut_ptr(), &mut len)
                == 0
            {
                return std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(1);
            }

            let mut core_masks: Vec<usize> = Vec::new();
            let mut off: usize = 0;
            while off + std::mem::size_of::<SystemLogicalProcessorInformationEx>() <= len as usize {
                let info = std::ptr::read_unaligned(
                    buf.as_ptr().add(off) as *const SystemLogicalProcessorInformationEx
                );
                if (info.size as usize) < std::mem::size_of::<SystemLogicalProcessorInformationEx>()
                    || off + (info.size as usize) > len as usize
                {
                    break;
                }
                if info.relationship == RELATION_PROCESSOR_CORE && info.processor.group_count > 0 {
                    let ga = info.processor.group_mask[0];
                    if ga.group == 0 && ga.mask != 0 {
                        core_masks.push(ga.mask);
                    }
                }
                off += info.size as usize;
            }

            let proc_handle = GetCurrentProcess();
            let mut proc_mask: usize = 0;
            let mut sys_mask: usize = 0;
            if GetProcessAffinityMask(proc_handle, &mut proc_mask, &mut sys_mask) == 0 {
                return core_masks.len().max(1);
            }
            let (mask, cores) = super::one_thread_per_core(&core_masks, proc_mask);
            // La afinidad se fija siempre; `silent` solo calla el mensaje.
            let pinned =
                mask != 0 && mask != proc_mask && SetProcessAffinityMask(proc_handle, mask) != 0;
            if pinned && !silent {
                eprintln!(
                    "Afinidad: un hilo lógico por núcleo físico ({cores} núcleos, máscara 0x{mask:x})"
                );
            }
            cores.max(1)
        }
    }
}

/// Elige un hilo lógico por núcleo físico dentro de la afinidad del proceso. `core_masks` son
/// las máscaras de hilos lógicos de cada núcleo y `proc_mask` la afinidad heredada. Devuelve la
/// máscara con el hilo más bajo permitido de cada núcleo y cuántos núcleos tienen alguno: un
/// núcleo cuenta aunque solo su segundo hilo esté permitido, y uno sin hilos permitidos no
/// cuenta, porque el proceso no puede usarlo.
#[cfg(any(target_os = "windows", test))]
fn one_thread_per_core(core_masks: &[usize], proc_mask: usize) -> (usize, usize) {
    let mut mask = 0usize;
    let mut cores = 0usize;
    for &core in core_masks {
        let allowed = core & proc_mask;
        if allowed != 0 {
            mask |= allowed & allowed.wrapping_neg();
            cores += 1;
        }
    }
    (mask, cores)
}

/// Fija la afinidad (solo en Windows) y devuelve los núcleos físicos que la afinidad del
/// proceso permite usar. Con `silent` no imprime el mensaje de afinidad.
#[cfg(target_os = "windows")]
pub fn pin_one_thread_per_core(silent: bool) -> usize {
    win32::pin_one_thread_per_core(silent)
}

/// Fuera de Windows no se fija afinidad. Devuelve los hilos lógicos, que coinciden con los núcleos físicos en ARM64 (sin SMT); en x86_64 con SMT son el doble.
#[cfg(not(target_os = "windows"))]
pub fn pin_one_thread_per_core(_silent: bool) -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

#[cfg(test)]
mod tests {
    use super::one_thread_per_core;

    /// Ocho núcleos con SMT: el núcleo `i` tiene los hilos lógicos `2i` y `2i + 1`.
    fn smt8() -> Vec<usize> {
        (0..8).map(|i| 0b11usize << (2 * i)).collect()
    }

    #[test]
    fn one_thread_per_core_counts_only_cores_inside_the_affinity() {
        // Sin restricción: los ocho núcleos, con su primer hilo.
        assert_eq!(one_thread_per_core(&smt8(), 0xFFFF), (0x5555, 8));
        // Afinidad de 6 núcleos (hilos 0–11) y de 4 núcleos (hilos 0–7).
        assert_eq!(one_thread_per_core(&smt8(), 0x0FFF), (0x0555, 6));
        assert_eq!(one_thread_per_core(&smt8(), 0x00FF), (0x0055, 4));
        // Solo los segundos hilos permitidos: cada núcleo cuenta con el hilo que puede usar.
        assert_eq!(one_thread_per_core(&smt8(), 0xAAAA), (0xAAAA, 8));
        // Un núcleo sin hilos permitidos no cuenta.
        assert_eq!(one_thread_per_core(&smt8(), 0x0003), (0x0001, 1));
        // Sin SMT, cada núcleo tiene un único hilo.
        let plain: Vec<usize> = (0..4).map(|i| 1usize << i).collect();
        assert_eq!(one_thread_per_core(&plain, 0b0110), (0b0110, 2));
    }
}
