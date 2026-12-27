//! Regression tests for the wave-3 medium CPU findings:
//! - `MOV CRn, reg` performed no architectural validation.
//! - `WRMSR` to FS/GS base MSRs accepted non-canonical values.

use aero_cpu_core::assist::{handle_assist, AssistContext};
use aero_cpu_core::mem::FlatTestBus;
use aero_cpu_core::state::{CpuMode, CpuState, CR0_PE, SEG_ACCESS_L, SEG_ACCESS_PRESENT};
use aero_cpu_core::time::TimeSource;
use aero_cpu_core::{AssistReason, Exception};

const CODE: u64 = 0x1000;

fn long_cpl0_state() -> CpuState {
    let mut state = CpuState::new(CpuMode::Bit64);
    state.control.cr0 |= CR0_PE;
    state.segments.cs.selector = 0x08; // CPL0
    state.segments.cs.access = 0xA | 0x10 | SEG_ACCESS_PRESENT | SEG_ACCESS_L;
    state.set_rip(CODE);
    state
}

fn run_assist(state: &mut CpuState, bytes: &[u8]) -> Result<(), Exception> {
    let mut ctx = AssistContext::default();
    let mut bus = FlatTestBus::new(0x2000);
    bus.load(CODE, bytes);
    let mut time = TimeSource::default();
    handle_assist(
        &mut ctx,
        &mut time,
        state,
        &mut bus,
        AssistReason::Privileged,
    )
}

#[test]
fn mov_cr0_pg_without_pe_raises_gp_and_preserves_cr0() {
    let mut state = long_cpl0_state();
    let before = state.control.cr0;
    state.gpr[0] = 1 << 31; // CR0.PG=1, PE=0
    let err = run_assist(&mut state, &[0x0F, 0x22, 0xC0]); // mov cr0, rax
    assert_eq!(err, Err(Exception::gp0()));
    assert_eq!(state.control.cr0, before);
}

#[test]
fn mov_cr0_reserved_bit_raises_gp() {
    let mut state = long_cpl0_state();
    state.gpr[0] = CR0_PE | (1 << 6); // reserved CR0 bit
    let err = run_assist(&mut state, &[0x0F, 0x22, 0xC0]); // mov cr0, rax
    assert_eq!(err, Err(Exception::gp0()));
}

#[test]
fn mov_cr4_reserved_bit_raises_gp_and_preserves_cr4() {
    let mut state = long_cpl0_state();
    let before = state.control.cr4;
    state.gpr[0] = 1 << 15; // reserved CR4 bit
    let err = run_assist(&mut state, &[0x0F, 0x22, 0xE0]); // mov cr4, rax
    assert_eq!(err, Err(Exception::gp0()));
    assert_eq!(state.control.cr4, before);
}

#[test]
fn mov_cr8_above_15_raises_gp() {
    let mut state = long_cpl0_state();
    state.gpr[0] = 0x10;
    // mov cr8, rax (REX.R extends the ModRM reg field to CR8)
    let err = run_assist(&mut state, &[0x44, 0x0F, 0x22, 0xC0]);
    assert_eq!(err, Err(Exception::gp0()));
    assert_eq!(state.control.cr8, 0);
}

#[test]
fn mov_cr_valid_writes_still_succeed() {
    let mut state = long_cpl0_state();
    state.gpr[0] = CR0_PE | (1 << 16); // PE + WP
    run_assist(&mut state, &[0x0F, 0x22, 0xC0]).expect("valid CR0 write");
    assert_eq!(state.control.cr0, CR0_PE | (1 << 16));

    state.set_rip(CODE);
    state.gpr[0] = 0x2; // CR8 TPR
    run_assist(&mut state, &[0x44, 0x0F, 0x22, 0xC0]).expect("valid CR8 write");
    assert_eq!(state.control.cr8, 0x2);
}

#[test]
fn wrmsr_fs_base_non_canonical_raises_gp_and_preserves_base() {
    let mut state = long_cpl0_state();
    state.msr.fs_base = 0x0000_7FFF_FFFF_F000;
    state.gpr[1] = 0xC000_0100; // ECX = IA32_FS_BASE
    // EDX:EAX = 0x0001_0000_0000_0000 (non-canonical 48-bit)
    state.gpr[0] = 0;
    state.gpr[2] = 0x0001_0000;
    let err = run_assist(&mut state, &[0x0F, 0x30]); // wrmsr
    assert_eq!(err, Err(Exception::gp0()));
    assert_eq!(state.msr.fs_base, 0x0000_7FFF_FFFF_F000);
}

#[test]
fn wrmsr_gs_base_canonical_succeeds_and_syncs_cache() {
    let mut state = long_cpl0_state();
    state.gpr[1] = 0xC000_0101; // ECX = IA32_GS_BASE
    // EDX:EAX = 0xFFFF_8000_0000_1000 (canonical high)
    state.gpr[0] = 0x0000_1000;
    state.gpr[2] = 0xFFFF_8000;
    run_assist(&mut state, &[0x0F, 0x30]).expect("canonical GS base write");
    assert_eq!(state.msr.gs_base, 0xFFFF_8000_0000_1000);
    assert_eq!(state.segments.gs.base, 0xFFFF_8000_0000_1000);
}
