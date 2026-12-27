//! Contract tests for `aero-guest-phys` (previously zero tests in this crate;
//! a randomized cross-check lives in `aero-gpu-wasm`).
//!
//! These pin the PC/Q35 layout boundaries DMA paths depend on: low RAM ends
//! at the ECAM base, the hole runs to 4 GiB, and RAM above the ECAM base is
//! remapped above 4 GiB.

use aero_guest_phys::{
    guest_ram_phys_end_exclusive, translate_guest_paddr_chunk, translate_guest_paddr_range,
    translate_guest_paddr_range_to_offset, GuestRamChunk, GuestRamRange, HIGH_RAM_START,
    LOW_RAM_END, PCIE_ECAM_BASE,
};

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * MIB;

#[test]
fn layout_constants() {
    assert_eq!(PCIE_ECAM_BASE, 0xB000_0000);
    assert_eq!(LOW_RAM_END, PCIE_ECAM_BASE);
    assert_eq!(HIGH_RAM_START, 0x1_0000_0000);
    assert!(LOW_RAM_END < HIGH_RAM_START);
}

#[test]
fn phys_end_exclusive_with_and_without_remapping() {
    assert_eq!(guest_ram_phys_end_exclusive(0), 0);
    assert_eq!(guest_ram_phys_end_exclusive(512 * MIB), 512 * MIB);
    assert_eq!(guest_ram_phys_end_exclusive(LOW_RAM_END), LOW_RAM_END);
    assert_eq!(
        guest_ram_phys_end_exclusive(LOW_RAM_END + 1),
        HIGH_RAM_START + 1
    );
    assert_eq!(
        guest_ram_phys_end_exclusive(LOW_RAM_END + GIB),
        HIGH_RAM_START + GIB
    );
    // Saturates instead of wrapping for pathological sizes.
    assert_eq!(guest_ram_phys_end_exclusive(u64::MAX), u64::MAX);
}

#[test]
fn small_ram_low_range_and_past_the_end() {
    let ram = 512 * MIB;
    assert_eq!(
        translate_guest_paddr_range(ram, 0, 4096),
        GuestRamRange::Ram { ram_offset: 0 }
    );
    assert_eq!(
        translate_guest_paddr_range(ram, ram - 1, 1),
        GuestRamRange::Ram {
            ram_offset: ram - 1
        }
    );
    assert_eq!(
        translate_guest_paddr_range(ram, ram - 1, 2),
        GuestRamRange::OutOfBounds
    );
    // Past RAM but below ECAM is neither RAM nor hole.
    assert_eq!(
        translate_guest_paddr_range(ram, ram, 1),
        GuestRamRange::OutOfBounds
    );
    assert_eq!(
        translate_guest_paddr_range(ram, LOW_RAM_END - 1, 1),
        GuestRamRange::OutOfBounds
    );
}

#[test]
fn hole_is_hole_regardless_of_ram_size() {
    for ram in [0, 512 * MIB, LOW_RAM_END, LOW_RAM_END + GIB] {
        assert_eq!(
            translate_guest_paddr_range(ram, LOW_RAM_END, 4096),
            GuestRamRange::Hole,
            "ram={ram:#x}"
        );
        assert_eq!(
            translate_guest_paddr_range(ram, HIGH_RAM_START - 1, 1),
            GuestRamRange::Hole,
            "ram={ram:#x}"
        );
        assert_eq!(
            translate_guest_paddr_range(ram, HIGH_RAM_START - 1, 2),
            GuestRamRange::OutOfBounds,
            "ram={ram:#x}"
        );
    }
}

#[test]
fn high_ram_maps_back_to_contiguous_offsets() {
    let ram = LOW_RAM_END + GIB;
    assert_eq!(
        translate_guest_paddr_range(ram, HIGH_RAM_START, 4096),
        GuestRamRange::Ram {
            ram_offset: LOW_RAM_END
        }
    );
    assert_eq!(
        translate_guest_paddr_range(ram, HIGH_RAM_START + GIB - 1, 1),
        GuestRamRange::Ram {
            ram_offset: ram - 1
        }
    );
    assert_eq!(
        translate_guest_paddr_range(ram, HIGH_RAM_START + GIB - 1, 2),
        GuestRamRange::OutOfBounds
    );
    assert_eq!(
        translate_guest_paddr_range(ram, HIGH_RAM_START + GIB, 1),
        GuestRamRange::OutOfBounds
    );
    assert_eq!(
        translate_guest_paddr_range(LOW_RAM_END, HIGH_RAM_START, 1),
        GuestRamRange::OutOfBounds
    );
}

#[test]
fn ranges_spanning_regions_are_out_of_bounds_as_a_whole() {
    let ram = LOW_RAM_END + GIB;
    assert_eq!(
        translate_guest_paddr_range(ram, LOW_RAM_END - 2, 4),
        GuestRamRange::OutOfBounds
    );
    assert_eq!(
        translate_guest_paddr_range_to_offset(ram, LOW_RAM_END - 2, 4),
        None
    );
    assert_eq!(
        translate_guest_paddr_range_to_offset(ram, LOW_RAM_END, 4),
        None
    );
    assert_eq!(
        translate_guest_paddr_range_to_offset(ram, HIGH_RAM_START, 4),
        Some(LOW_RAM_END)
    );
}

#[test]
fn empty_ranges_are_valid_at_ram_boundaries_and_in_the_hole() {
    let ram = LOW_RAM_END + GIB;
    assert_eq!(
        translate_guest_paddr_range(ram, 0, 0),
        GuestRamRange::Ram { ram_offset: 0 }
    );
    // End of low RAM / start of the hole: empty slice counts as RAM end.
    assert_eq!(
        translate_guest_paddr_range(ram, LOW_RAM_END, 0),
        GuestRamRange::Ram {
            ram_offset: LOW_RAM_END
        }
    );
    assert_eq!(
        translate_guest_paddr_range(ram, LOW_RAM_END + 1, 0),
        GuestRamRange::Hole
    );
    assert_eq!(
        translate_guest_paddr_range(ram, HIGH_RAM_START + GIB, 0),
        GuestRamRange::Ram { ram_offset: ram }
    );
    assert_eq!(
        translate_guest_paddr_range(ram, HIGH_RAM_START + GIB + 1, 0),
        GuestRamRange::OutOfBounds
    );
    let small = 512 * MIB;
    assert_eq!(
        translate_guest_paddr_range(small, small, 0),
        GuestRamRange::Ram { ram_offset: small }
    );
    assert_eq!(
        translate_guest_paddr_range(small, small + 1, 0),
        GuestRamRange::OutOfBounds
    );
    assert_eq!(
        translate_guest_paddr_range(small, LOW_RAM_END, 0),
        GuestRamRange::Hole
    );
    assert_eq!(
        translate_guest_paddr_range(small, HIGH_RAM_START, 0),
        GuestRamRange::OutOfBounds
    );
    assert_eq!(
        translate_guest_paddr_range(0, 0, 0),
        GuestRamRange::Ram { ram_offset: 0 }
    );
    assert_eq!(
        translate_guest_paddr_range(0, 1, 0),
        GuestRamRange::OutOfBounds
    );
    assert_eq!(
        translate_guest_paddr_range(0, LOW_RAM_END, 0),
        GuestRamRange::Hole
    );
}

#[test]
fn chunk_is_capped_at_each_region_boundary() {
    let ram = LOW_RAM_END + GIB;
    assert_eq!(
        translate_guest_paddr_chunk(ram, LOW_RAM_END - 2, 16),
        GuestRamChunk::Ram {
            ram_offset: LOW_RAM_END - 2,
            len: 2
        }
    );
    assert_eq!(
        translate_guest_paddr_chunk(ram, HIGH_RAM_START - 2, 16),
        GuestRamChunk::Hole { len: 2 }
    );
    assert_eq!(
        translate_guest_paddr_chunk(ram, HIGH_RAM_START + GIB - 2, 16),
        GuestRamChunk::Ram {
            ram_offset: ram - 2,
            len: 2
        }
    );
    let small = 512 * MIB;
    assert_eq!(
        translate_guest_paddr_chunk(small, small, 16),
        GuestRamChunk::OutOfBounds { len: 16 }
    );
    assert_eq!(
        translate_guest_paddr_chunk(small, LOW_RAM_END - 2, 16),
        GuestRamChunk::OutOfBounds { len: 2 }
    );
    assert_eq!(
        translate_guest_paddr_chunk(ram, HIGH_RAM_START + GIB, 16),
        GuestRamChunk::OutOfBounds { len: 16 }
    );
    assert_eq!(
        translate_guest_paddr_chunk(ram, LOW_RAM_END, 0),
        GuestRamChunk::Ram {
            ram_offset: LOW_RAM_END,
            len: 0
        }
    );
    assert_eq!(
        translate_guest_paddr_chunk(ram, LOW_RAM_END + 1, 0),
        GuestRamChunk::Hole { len: 0 }
    );
}

/// Walk a range the way a DMA copy loop would, collecting each chunk.
fn walk(ram: u64, start: u64, total: usize) -> Vec<GuestRamChunk> {
    let mut chunks = Vec::new();
    let mut paddr = start;
    let mut remaining = total;
    while remaining > 0 {
        let chunk = translate_guest_paddr_chunk(ram, paddr, remaining);
        let len = match chunk {
            GuestRamChunk::Ram { len, .. }
            | GuestRamChunk::Hole { len }
            | GuestRamChunk::OutOfBounds { len } => len,
        };
        assert!(len > 0, "chunk walk must always make progress");
        assert!(len <= remaining);
        chunks.push(chunk);
        paddr += len as u64;
        remaining -= len;
    }
    chunks
}

#[test]
fn chunk_walk_crosses_the_hole_into_high_ram() {
    let ram = LOW_RAM_END + GIB;
    let hole_len = (HIGH_RAM_START - LOW_RAM_END) as usize;
    let chunks = walk(ram, LOW_RAM_END - 4, 4 + hole_len + 4);
    assert_eq!(
        chunks,
        vec![
            GuestRamChunk::Ram {
                ram_offset: LOW_RAM_END - 4,
                len: 4
            },
            GuestRamChunk::Hole { len: hole_len },
            GuestRamChunk::Ram {
                ram_offset: LOW_RAM_END,
                len: 4
            },
        ]
    );
}

#[test]
fn chunk_walk_crosses_small_ram_end_into_the_hole() {
    let ram = 512 * MIB;
    let gap = (LOW_RAM_END - ram) as usize;
    let chunks = walk(ram, ram - 2, 2 + gap + 2);
    assert_eq!(
        chunks,
        vec![
            GuestRamChunk::Ram {
                ram_offset: ram - 2,
                len: 2
            },
            GuestRamChunk::OutOfBounds { len: gap },
            GuestRamChunk::Hole { len: 2 },
        ]
    );
}

#[test]
fn pathological_ram_sizes_do_not_panic_or_wrap() {
    assert_eq!(
        translate_guest_paddr_range(u64::MAX, HIGH_RAM_START, 16),
        GuestRamRange::Ram {
            ram_offset: LOW_RAM_END
        }
    );
    assert_eq!(
        translate_guest_paddr_chunk(u64::MAX, u64::MAX - 3, 16),
        GuestRamChunk::Ram {
            ram_offset: LOW_RAM_END + (u64::MAX - 3 - HIGH_RAM_START),
            len: 3
        }
    );
    assert_eq!(
        translate_guest_paddr_range(512 * MIB, u64::MAX, 1),
        GuestRamRange::OutOfBounds
    );
    assert_eq!(
        translate_guest_paddr_range_to_offset(512 * MIB, u64::MAX, 1),
        None
    );
}
