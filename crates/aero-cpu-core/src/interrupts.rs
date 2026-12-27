//! Interrupt/exception delivery (IVT/IDT), privilege transitions, and IRET for
//! the Tier-0 CPU model (`state::CpuState` + `mem::CpuBus`).
//!
//! The `state::CpuState` structure is part of the JIT ABI and intentionally
//! contains only architecturally visible state. Any additional bookkeeping
//! needed by the interpreter (pending events, interrupt shadows, exception
//! nesting, external interrupt FIFO, etc) lives in [`PendingEventState`].

use std::collections::VecDeque;

use aero_x86::{DecodedInst, Mnemonic, Register};

use crate::descriptors::{Descriptor, SegmentDescriptor};
use crate::exception::Exception as CpuException;
use crate::exceptions::{Exception, InterruptSource, PendingEvent};
use crate::linear_mem::{
    read_u16_wrapped, read_u32_wrapped, read_u64_wrapped, write_u16_wrapped, write_u32_wrapped,
    write_u64_wrapped,
};
use crate::mem::CpuBus;
use crate::state::{
    self, gpr, CpuMode, CR0_PE, CR0_PG, CR4_PAE, EFER_LMA, EFER_LME, RFLAGS_IF, RFLAGS_IOPL_MASK,
    RFLAGS_OF, RFLAGS_RESERVED1, RFLAGS_TF, RFLAGS_VIF, RFLAGS_VIP, RFLAGS_VM,
};
use crate::time::TimeSource;

/// Maximum number of queued externally injected interrupt vectors.
///
/// External interrupts may be injected by higher layers (PIC/APIC models, host integrations, etc).
/// A misbehaving integration could otherwise enqueue an unbounded number of vectors and cause the
/// CPU core to grow memory without limit.
///
/// The value is intentionally generous: typical guests will never accumulate anywhere near this
/// many pending vectors, but it is small enough to be safe in constrained CI environments.
pub const MAX_EXTERNAL_INTERRUPTS: usize = 1024;

/// Maximum depth of the internal interrupt/exception frame bookkeeping stack.
///
/// Tier-0 tracks the kind of stack frame that was pushed for each delivered interrupt/exception so
/// that `IRET*` can pop the correct amount of state. Guests that continually nest interrupts
/// without returning could otherwise cause this vector to grow without bound.
///
/// This is a hard cap; exceeding it causes vector delivery to fail deterministically with
/// [`CpuExit::TripleFault`].
pub const MAX_INTERRUPT_FRAMES: usize = 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpuExit {
    /// Failure to deliver an exception (including #DF) that results in a reset.
    ///
    /// This is also used as a hard stop for non-architectural interpreter bookkeeping
    /// overflows (e.g. pathological interrupt nesting that would otherwise grow an
    /// internal stack without bound). Such scenarios imply we can no longer model
    /// architectural behavior reliably, so we "reset" the vCPU rather than
    /// continuing with corrupted state.
    TripleFault,
    /// Non-architectural memory/bus fault (e.g. unmapped physical memory / MMIO failure).
    MemoryFault,
    /// The interpreter decoded an instruction but has no implementation for it.
    UnimplementedInstruction(&'static str),
}

/// External interrupt controller interface.
pub trait InterruptController {
    /// Returns the next pending external interrupt vector, if any.
    fn poll_interrupt(&mut self) -> Option<u8>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GateType {
    Interrupt,
    Trap,
    Task,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExceptionClass {
    Benign,
    Contributory,
    PageFault,
    DoubleFault,
}

impl ExceptionClass {
    fn of(exception: Exception) -> Self {
        match exception {
            Exception::PageFault => Self::PageFault,
            Exception::DoubleFault => Self::DoubleFault,
            Exception::InvalidTss
            | Exception::SegmentNotPresent
            | Exception::StackFault
            | Exception::GeneralProtection => Self::Contributory,
            _ => Self::Benign,
        }
    }
}

fn should_double_fault(first: Exception, second: Exception) -> bool {
    use ExceptionClass as C;
    matches!(
        (C::of(first), C::of(second)),
        (C::Contributory, C::Contributory | C::PageFault)
            | (C::PageFault, C::Contributory | C::PageFault)
    )
}

#[derive(Debug, Clone, Copy)]
struct VectorDelivery {
    vector: u8,
    saved_rip: u64,
    error_code: Option<u32>,
    is_interrupt: bool,
    source: InterruptSource,
}

fn deliver_cpu_exception<B: CpuBus>(
    bus: &mut B,
    state: &mut state::CpuState,
    pending: &mut PendingEventState,
    exception: CpuException,
    saved_rip: u64,
) -> Result<(), CpuExit> {
    // Keep architecturally visible side effects (CR2) in sync with the actual fault.
    state.apply_exception_side_effects(&exception);

    match exception {
        CpuException::PageFault { error_code, .. } => deliver_exception(
            bus,
            state,
            pending,
            Exception::PageFault,
            saved_rip,
            Some(error_code),
        ),
        CpuException::GeneralProtection(code) => deliver_exception(
            bus,
            state,
            pending,
            Exception::GeneralProtection,
            saved_rip,
            Some(code as u32),
        ),
        CpuException::SegmentNotPresent(code) => deliver_exception(
            bus,
            state,
            pending,
            Exception::SegmentNotPresent,
            saved_rip,
            Some(code as u32),
        ),
        CpuException::StackSegment(code) => deliver_exception(
            bus,
            state,
            pending,
            Exception::StackFault,
            saved_rip,
            Some(code as u32),
        ),
        CpuException::InvalidTss(code) => deliver_exception(
            bus,
            state,
            pending,
            Exception::InvalidTss,
            saved_rip,
            Some(code as u32),
        ),
        CpuException::DivideError => {
            deliver_exception(bus, state, pending, Exception::DivideError, saved_rip, None)
        }
        CpuException::InvalidOpcode | CpuException::Unimplemented(_) => deliver_exception(
            bus,
            state,
            pending,
            Exception::InvalidOpcode,
            saved_rip,
            None,
        ),
        CpuException::DeviceNotAvailable => deliver_exception(
            bus,
            state,
            pending,
            Exception::DeviceNotAvailable,
            saved_rip,
            None,
        ),
        CpuException::X87Fpu => {
            deliver_exception(bus, state, pending, Exception::X87Fpu, saved_rip, None)
        }
        CpuException::SimdFloatingPointException => deliver_exception(
            bus,
            state,
            pending,
            Exception::SimdFloatingPoint,
            saved_rip,
            None,
        ),
        CpuException::MemoryFault => Err(CpuExit::MemoryFault),
    }
}

/// Execute a paging-protected memory access that should be treated as a
/// supervisor ("system") access regardless of the current CPL.
///
/// On real hardware, reads of system structures like the IDT and TSS are not
/// subject to user/supervisor page restrictions even when the interrupted code
/// was running at CPL3. Our paging bus caches CPL, so emulate this by
/// temporarily forcing CS.RPL=0 for the duration of the access.
fn with_supervisor_access<B: CpuBus, R>(
    bus: &mut B,
    state: &mut state::CpuState,
    f: impl FnOnce(&mut B, &state::CpuState) -> R,
) -> R {
    if state.cpl() != 3 {
        return f(bus, state);
    }

    let old_cs = state.segments.cs.selector;
    state.segments.cs.selector &= !0b11;
    bus.sync(state);
    let res = f(bus, state);
    state.segments.cs.selector = old_cs;
    bus.sync(state);
    res
}

/// Whether IA-32e mode is active, regardless of the current CS.L bit.
///
/// [`CpuMode`] only distinguishes 64-bit code (`Long`, CS.L=1) from legacy
/// protected code (`Protected`); compatibility mode (IA-32e active, CS.L=0)
/// is classified as `Protected`. Interrupt/exception delivery must not use
/// that coarse classification: in compatibility mode the processor still
/// reads 16-byte IDT gates and pushes the 64-bit SS:RSP/RFLAGS/CS/RIP frame
/// (Intel SDM Vol. 3, "Interrupt and Exception Handling in 64-Bit Mode").
fn ia32e_active(state: &state::CpuState) -> bool {
    (state.control.cr0 & CR0_PE) != 0
        && ((state.msr.efer & EFER_LMA) != 0
            || ((state.msr.efer & EFER_LME) != 0
                && (state.control.cr0 & CR0_PG) != 0
                && (state.control.cr4 & CR4_PAE) != 0))
}

/// Read the code-segment descriptor for `selector` from the GDT/LDT.
///
/// Returns `None` when the selector does not reference a present code
/// segment (null/system/data/not-present descriptor, selector beyond the
/// table limit, or an unreadable table). Callers fall back to the historic
/// selector-only load in that case: synthetic test setups that never
/// installed a GDT keep working, while a real guest (which always has one)
/// gets the architectural descriptor-cache load. Turning the fallback into
/// #GP/#NP is a separate, wider change.
fn read_cs_descriptor<B: CpuBus>(
    bus: &mut B,
    state: &mut state::CpuState,
    selector: u16,
) -> Option<SegmentDescriptor> {
    if selector >> 3 == 0 {
        return None;
    }
    match state.read_descriptor_8(bus, selector) {
        Ok(Descriptor::Segment(desc)) if desc.attrs.is_code() && desc.attrs.present => Some(desc),
        _ => None,
    }
}

/// Read the data-segment descriptor for `selector` (for SS on return to
/// compatibility mode, where the SS base/limit become effective again).
/// Same best-effort contract as [`read_cs_descriptor`].
fn read_ss_descriptor<B: CpuBus>(
    bus: &mut B,
    state: &mut state::CpuState,
    selector: u16,
) -> Option<SegmentDescriptor> {
    if selector >> 3 == 0 {
        return None;
    }
    match state.read_descriptor_8(bus, selector) {
        Ok(Descriptor::Segment(desc))
            if desc.attrs.is_data() && desc.attrs.data_writable() && desc.attrs.present =>
        {
            Some(desc)
        }
        _ => None,
    }
}

/// Load CS with `selector`, including the hidden descriptor cache
/// (base/limit/access rights) when `desc` was resolved by
/// [`read_cs_descriptor`], and recompute the coarse CPU mode from the new
/// CS.L/CS.D bits. Without this, delivery into a 64-bit handler from
/// compatibility mode (or an IRET back to a 32-bit segment) left the stale
/// cache in place, so the CPU kept executing with the previous segment's
/// bitness, base and limit.
fn load_cs(state: &mut state::CpuState, selector: u16, desc: Option<SegmentDescriptor>) {
    state.segments.cs.selector = selector;
    if let Some(desc) = desc {
        state.segments.cs.base = desc.base;
        state.segments.cs.limit = desc.limit;
        state.segments.cs.access = desc.attrs.encode_access_rights();
        // Recompute the coarse mode from the new CS.L bit. Deliberately not
        // `update_mode()`: that derives the mode from CR0/CR4/EFER and would
        // clobber synthetic states that set `mode` directly without
        // programming the control registers. When IA-32e is architecturally
        // active, CS.L alone selects 64-bit vs compatibility mode; in legacy
        // protected mode the mode stays `Protected`.
        if ia32e_active(state) {
            state.msr.efer |= EFER_LMA;
            state.mode = if desc.attrs.long {
                CpuMode::Long
            } else {
                CpuMode::Protected
            };
        } else if state.mode == CpuMode::Long && !desc.attrs.long {
            state.mode = CpuMode::Protected;
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct IdtGate32 {
    offset: u32,
    selector: u16,
    gate_type: GateType,
    dpl: u8,
    present: bool,
}

#[derive(Debug, Clone, Copy)]
struct IdtGate64 {
    offset: u64,
    selector: u16,
    gate_type: GateType,
    dpl: u8,
    present: bool,
    ist: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InterruptFrame {
    Real16,
    Protected32 { stack_switched: bool },
    Long64 { stack_switched: bool },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PushOutcome {
    Pushed,
    NestedExceptionDelivered,
}

/// Extra CPU-core state that is intentionally *not* part of the JIT ABI.
#[derive(Debug, Default)]
pub struct PendingEventState {
    pending_event: Option<PendingEvent>,
    /// FIFO of externally injected interrupts (PIC/APIC).
    external_interrupts: VecDeque<u8>,
    /// Number of externally injected vectors dropped due to queue overflow.
    dropped_external_interrupts: u64,

    /// Interrupt shadow counter (STI / MOV SS / POP SS).
    interrupt_inhibit: u8,

    // --- Exception nesting / double fault escalation ---
    delivering_exception: Option<Exception>,
    exception_depth: u32,

    // --- IRET bookkeeping ---
    interrupt_frames: Vec<InterruptFrame>,
    /// Number of attempted interrupt frame pushes dropped due to [`MAX_INTERRUPT_FRAMES`].
    ///
    /// When this counter is incremented the CPU exits with [`CpuExit::TripleFault`].
    dropped_interrupt_frames: u64,
}

impl PendingEventState {
    /// Hard cap on queued externally injected interrupt vectors.
    ///
    /// This is a non-architectural safety bound: if a host/device model (or a
    /// malicious guest indirectly influencing it) injects interrupts faster than
    /// the guest can consume them, we must not allow unbounded growth of
    /// interpreter bookkeeping structures.
    pub const MAX_EXTERNAL_INTERRUPTS: usize = crate::interrupts::MAX_EXTERNAL_INTERRUPTS;
    /// Hard cap on the internal interrupt/IRET bookkeeping stack.
    ///
    /// Every delivered interrupt/exception pushes one frame to this stack; the
    /// corresponding `IRET*` pops it. If the guest keeps taking interrupts (or
    /// faults while delivering interrupts) but never completes the return path,
    /// this can grow without bound unless we enforce a limit.
    pub const MAX_INTERRUPT_FRAMES: usize = crate::interrupts::MAX_INTERRUPT_FRAMES;

    /// Queue a faulting exception for delivery at the next instruction boundary.
    ///
    /// For page faults this will also update CR2 in [`state::CpuState`].
    pub fn raise_exception_fault(
        &mut self,
        state: &mut state::CpuState,
        exception: Exception,
        faulting_rip: u64,
        error_code: Option<u32>,
        cr2: Option<u64>,
    ) {
        if exception == Exception::PageFault {
            if let Some(addr) = cr2 {
                state.control.cr2 = addr;
            }
        }
        self.pending_event = Some(PendingEvent::Fault {
            exception,
            saved_rip: faulting_rip,
            error_code,
        });
    }

    /// Queue a software interrupt (e.g. `INT n`) for delivery at the next
    /// instruction boundary.
    pub fn raise_software_interrupt(&mut self, vector: u8, return_rip: u64) {
        self.pending_event = Some(PendingEvent::Interrupt {
            vector,
            saved_rip: return_rip,
            source: InterruptSource::Software,
        });
    }

    /// Inject an external interrupt vector (e.g. from PIC/APIC).
    pub fn inject_external_interrupt(&mut self, vector: u8) {
        if self.external_interrupts.len() >= Self::MAX_EXTERNAL_INTERRUPTS {
            // We intentionally drop the *new* vector to preserve FIFO order for
            // already-queued interrupts. Either policy is lossy, but dropping
            // newest avoids starvation of earlier queued interrupts.
            self.dropped_external_interrupts = self.dropped_external_interrupts.saturating_add(1);
            return;
        }
        self.external_interrupts.push_back(vector);
    }

    /// Immutable access to the externally injected interrupt FIFO.
    ///
    /// This is intentionally read-only so callers cannot bypass the bounded
    /// [`Self::inject_external_interrupt`] API and cause unbounded growth.
    pub fn external_interrupts(&self) -> &VecDeque<u8> {
        &self.external_interrupts
    }

    pub fn clear_external_interrupts(&mut self) {
        self.external_interrupts.clear();
    }

    /// Number of externally injected interrupts dropped due to queue overflow.
    pub fn dropped_external_interrupts(&self) -> u64 {
        self.dropped_external_interrupts
    }

    /// Number of interrupt deliveries that failed due to the interrupt frame stack being full.
    pub fn dropped_interrupt_frames(&self) -> u64 {
        self.dropped_interrupt_frames
    }

    /// Inhibit maskable interrupts for exactly one instruction.
    ///
    /// This models the interrupt shadow after `STI` as well as `MOV SS`/`POP SS`
    /// semantics. The execution engine should call [`Self::retire_instruction`]
    /// after each successfully executed instruction to age this counter.
    pub fn inhibit_interrupts_for_one_instruction(&mut self) {
        self.interrupt_inhibit = 1;
    }

    /// Return the current interrupt-inhibit ("interrupt shadow") counter.
    ///
    /// The Tier-0 model currently only uses values `0` and `1`:
    /// - `0`: interrupts are not inhibited by STI/MOV SS/POP SS shadowing.
    /// - `1`: inhibit maskable interrupts for the next instruction.
    pub fn interrupt_inhibit(&self) -> u8 {
        self.interrupt_inhibit
    }

    /// Restore the interrupt-inhibit ("interrupt shadow") counter.
    ///
    /// The Tier-0 model currently only uses values `0` and `1`, but we preserve the raw counter
    /// value to keep snapshot/restore forward-compatible if we ever extend the interrupt-shadow
    /// semantics.
    pub fn set_interrupt_inhibit(&mut self, v: u8) {
        self.interrupt_inhibit = v;
    }

    /// Restore the interrupt-inhibit ("interrupt shadow") counter from snapshot/restore.
    ///
    /// This is an explicit alias for [`Self::set_interrupt_inhibit`] to make snapshot/restore
    /// callsites self-documenting.
    pub fn set_interrupt_inhibit_for_restore(&mut self, v: u8) {
        self.set_interrupt_inhibit(v);
    }

    /// Call after each successfully executed instruction to update the interrupt
    /// shadow state.
    pub fn retire_instruction(&mut self) {
        if self.interrupt_inhibit > 0 {
            self.interrupt_inhibit -= 1;
        }
    }

    /// Bulk version of [`Self::retire_instruction`].
    ///
    /// This must match the semantics of calling [`Self::retire_instruction`] `instructions` times.
    pub fn retire_instructions(&mut self, instructions: u64) {
        if self.interrupt_inhibit == 0 || instructions == 0 {
            return;
        }
        let dec = instructions.min(self.interrupt_inhibit as u64) as u8;
        self.interrupt_inhibit -= dec;
    }

    /// Whether there is a pending exception/interrupt waiting to be delivered.
    ///
    /// This is primarily used by execution glue (`exec::Vcpu`) to decide whether
    /// calling [`deliver_pending_event`] will actually deliver anything.
    pub fn has_pending_event(&self) -> bool {
        self.pending_event.is_some()
    }

    fn push_interrupt_frame(&mut self, frame: InterruptFrame) -> Result<(), CpuExit> {
        if self.interrupt_frames.len() >= Self::MAX_INTERRUPT_FRAMES {
            // `interrupt_frames` is purely interpreter bookkeeping used to pick
            // the correct `IRET*` semantics. If it overflows we can no longer
            // correctly model architectural state transitions, so fail closed.
            //
            // We treat this as a triple fault (reset) rather than trying to
            // limp forward with incorrect state.
            self.dropped_interrupt_frames = self.dropped_interrupt_frames.saturating_add(1);
            return Err(CpuExit::TripleFault);
        }
        self.interrupt_frames.push(frame);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{exec_interrupt_assist_decoded, CpuCore, CpuMode, PendingEventState};
    use crate::mem::FlatTestBus;
    use crate::test_util::capture_panic_location;

    #[test]
    fn interrupt_inhibit_defaults_to_zero() {
        let pending = PendingEventState::default();
        assert_eq!(pending.interrupt_inhibit(), 0);
    }

    #[test]
    fn inhibit_interrupts_for_one_instruction_sets_shadow_to_one() {
        let mut pending = PendingEventState::default();
        pending.inhibit_interrupts_for_one_instruction();
        assert_eq!(pending.interrupt_inhibit(), 1);
    }

    #[test]
    fn retire_instruction_decrements_interrupt_shadow_to_zero() {
        let mut pending = PendingEventState::default();
        pending.inhibit_interrupts_for_one_instruction();
        pending.retire_instruction();
        assert_eq!(pending.interrupt_inhibit(), 0);
    }

    #[test]
    fn set_interrupt_inhibit_restores_exact_value() {
        let mut pending = PendingEventState::default();

        pending.set_interrupt_inhibit(1);
        assert_eq!(pending.interrupt_inhibit(), 1);

        pending.set_interrupt_inhibit(0);
        assert_eq!(pending.interrupt_inhibit(), 0);

        pending.set_interrupt_inhibit(2);
        assert_eq!(pending.interrupt_inhibit(), 2);
        pending.set_interrupt_inhibit(u8::MAX);
        assert_eq!(pending.interrupt_inhibit(), u8::MAX);
    }

    #[test]
    fn exec_interrupt_assist_decoded_panics_at_call_site_on_unsupported_mnemonic() {
        let mut cpu = CpuCore::new(CpuMode::Real);
        let mut bus = FlatTestBus::new(0);
        let decoded = aero_x86::decode(&[0x90], 0, 16).expect("decode NOP");

        let expected_file = file!();
        let expected_line = line!() + 2;
        let (file, line) = capture_panic_location(|| {
            let _ = exec_interrupt_assist_decoded(&mut cpu, &mut bus, &decoded, false);
        });
        assert_eq!(file, expected_file);
        assert_eq!(line, expected_line);
    }

    /// RC#26 residual: mismatched (non-Long64) bookkeeping while in long mode
    /// must still perform architectural IRETQ (pop SS:RSP), not #GP(0).
    /// Win7 KiExceptionExit hits this after soft-fault #PF bookkeeping is consumed.
    #[test]
    fn iretq_long_mode_mismatched_bookkeeping_still_pops_ss_rsp() {
        use super::InterruptFrame;
        use crate::mem::CpuBus;
        use crate::state::{gpr, RFLAGS_IF, SEG_ACCESS_PRESENT};

        let mut mem = FlatTestBus::new(0x40000);
        let mut cpu = CpuCore::new(CpuMode::Long);
        cpu.state.segments.cs.selector = 0x08;
        cpu.state.segments.ss.selector = 0x10;
        cpu.state.segments.ss.access = SEG_ACCESS_PRESENT | 0x2;
        cpu.state.set_rip(0x5000);
        cpu.state.set_rflags(0x2);

        // Stale protected-mode bookkeeping left after soft-fault path.
        cpu.pending
            .push_interrupt_frame(InterruptFrame::Protected32 {
                stack_switched: false,
            })
            .expect("bookkeeping push");

        let rsp = 0x8000u64;
        mem.write_u64(rsp, 0x4000_00BB).unwrap();
        mem.write_u64(rsp + 8, 0x08).unwrap();
        mem.write_u64(rsp + 16, 0x202).unwrap();
        mem.write_u64(rsp + 24, 0x9100).unwrap();
        mem.write_u64(rsp + 32, 0x10).unwrap();
        cpu.state.write_gpr64(gpr::RSP, rsp);

        cpu.iret(&mut mem)
            .expect("IRETQ with mismatched bookkeeping");

        assert_eq!(cpu.state.rip(), 0x4000_00BB);
        assert_eq!(cpu.state.segments.cs.selector, 0x08);
        assert_eq!(cpu.state.segments.ss.selector, 0x10);
        assert_eq!(cpu.state.read_gpr64(gpr::RSP), 0x9100);
        assert_ne!(cpu.state.rflags() & RFLAGS_IF, 0);
    }
}

/// Convenience wrapper that owns both the JIT ABI state and the non-ABI
/// interrupt bookkeeping.
#[derive(Debug, Default)]
pub struct CpuCore {
    pub state: state::CpuState,
    pub pending: PendingEventState,
    pub time: TimeSource,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InterruptAssistOutcome {
    /// The instruction retired successfully.
    ///
    /// `block_boundary` is a conservative hint for Tier-0 batch execution: the
    /// instruction either transferred control (`INT*`, `IRET*`, taken `INTO`) or
    /// otherwise should terminate the current basic block.
    Retired {
        block_boundary: bool,
        /// Whether maskable interrupts should be inhibited for exactly one
        /// subsequent instruction (STI interrupt shadow).
        inhibit_interrupts: bool,
    },
    /// The instruction faulted and an exception was delivered; the instruction
    /// did not retire.
    FaultDelivered,
}

impl CpuCore {
    pub fn new(mode: CpuMode) -> Self {
        let state = state::CpuState::new(mode);
        let mut time = TimeSource::default();
        time.set_tsc(state.msr.tsc);
        Self {
            state,
            pending: PendingEventState::default(),
            time,
        }
    }

    pub fn deliver_pending_event<B: CpuBus>(&mut self, bus: &mut B) -> Result<(), CpuExit> {
        deliver_pending_event(&mut self.state, bus, &mut self.pending)
    }

    pub fn deliver_external_interrupt<B: CpuBus>(&mut self, bus: &mut B) -> Result<(), CpuExit> {
        deliver_external_interrupt(&mut self.state, bus, &mut self.pending)
    }

    pub fn poll_and_deliver_external_interrupt<B: CpuBus, C: InterruptController>(
        &mut self,
        bus: &mut B,
        ctrl: &mut C,
    ) -> Result<(), CpuExit> {
        poll_and_deliver_external_interrupt(&mut self.state, bus, &mut self.pending, ctrl)
    }

    pub fn iret<B: CpuBus>(&mut self, bus: &mut B) -> Result<(), CpuExit> {
        iret(&mut self.state, bus, &mut self.pending)
    }
}

impl core::ops::Deref for CpuCore {
    type Target = state::CpuState;

    fn deref(&self) -> &Self::Target {
        &self.state
    }
}

impl core::ops::DerefMut for CpuCore {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.state
    }
}

/// Execute an interrupt-related instruction that Tier-0 treats as an "assist".
///
/// This helper is the canonical implementation of the architectural semantics
/// for `CLI`/`STI`/`INT*`/`INTO`/`IRET*` because it has access to
/// [`PendingEventState`] (interrupt shadow + IRET frame bookkeeping).
#[track_caller]
pub fn exec_interrupt_assist_decoded<B: CpuBus>(
    cpu: &mut CpuCore,
    bus: &mut B,
    decoded: &DecodedInst,
    _addr_size_override: bool,
) -> Result<InterruptAssistOutcome, CpuExit> {
    let ip = cpu.state.rip();
    let next_ip = ip.wrapping_add(decoded.len as u64) & state::mask_bits(cpu.state.bitness());

    match decoded.instr.mnemonic() {
        Mnemonic::Cli => {
            let cpl = cpu.state.cpl();
            let iopl = ((cpu.state.rflags() & RFLAGS_IOPL_MASK) >> 12) as u8;
            if !matches!(cpu.state.mode, CpuMode::Real | CpuMode::Vm86) && cpl > iopl {
                cpu.pending.raise_exception_fault(
                    &mut cpu.state,
                    Exception::GeneralProtection,
                    ip,
                    Some(0),
                    None,
                );
                cpu.deliver_pending_event(bus)?;
                return Ok(InterruptAssistOutcome::FaultDelivered);
            }
            // Bring-up: AERO_FORCE_IF keeps IF sticky so HAL clock-sync waits can
            // still take RTC/PIC IRQs after a guest CLI (otherwise 0x5C/0x10B).
            let force_if = std::env::var_os("AERO_FORCE_IF").is_some_and(|v| {
                matches!(
                    v.to_str().unwrap_or(""),
                    "1" | "true" | "on" | "yes" | "TRUE" | "ON" | "YES"
                )
            });
            if !force_if {
                cpu.state.set_flag(RFLAGS_IF, false);
            }
            cpu.state.set_rip(next_ip);
            Ok(InterruptAssistOutcome::Retired {
                block_boundary: false,
                inhibit_interrupts: false,
            })
        }
        Mnemonic::Sti => {
            let cpl = cpu.state.cpl();
            let iopl = ((cpu.state.rflags() & RFLAGS_IOPL_MASK) >> 12) as u8;
            if !matches!(cpu.state.mode, CpuMode::Real | CpuMode::Vm86) && cpl > iopl {
                cpu.pending.raise_exception_fault(
                    &mut cpu.state,
                    Exception::GeneralProtection,
                    ip,
                    Some(0),
                    None,
                );
                cpu.deliver_pending_event(bus)?;
                return Ok(InterruptAssistOutcome::FaultDelivered);
            }
            cpu.state.set_flag(RFLAGS_IF, true);
            cpu.state.set_rip(next_ip);
            Ok(InterruptAssistOutcome::Retired {
                block_boundary: false,
                inhibit_interrupts: true,
            })
        }
        Mnemonic::Int | Mnemonic::Int1 | Mnemonic::Int3 | Mnemonic::Into => {
            let vector = match decoded.instr.mnemonic() {
                Mnemonic::Int => decoded.instr.immediate8(),
                Mnemonic::Int1 => 1,
                Mnemonic::Int3 => 3,
                Mnemonic::Into => {
                    if !cpu.state.get_flag(RFLAGS_OF) {
                        cpu.state.set_rip(next_ip);
                        return Ok(InterruptAssistOutcome::Retired {
                            block_boundary: false,
                            inhibit_interrupts: false,
                        });
                    }
                    4
                }
                _ => unreachable!(),
            };

            cpu.pending.raise_software_interrupt(vector, next_ip);
            cpu.deliver_pending_event(bus)?;
            Ok(InterruptAssistOutcome::Retired {
                block_boundary: true,
                inhibit_interrupts: false,
            })
        }
        Mnemonic::Iret | Mnemonic::Iretd | Mnemonic::Iretq => {
            cpu.iret(bus)?;
            if matches!(cpu.state.mode, CpuMode::Real | CpuMode::Vm86) {
                cpu.state.clear_pending_bios_int();
            }
            Ok(InterruptAssistOutcome::Retired {
                block_boundary: true,
                inhibit_interrupts: false,
            })
        }
        other => panic!("unsupported interrupt assist mnemonic: {other:?}"),
    }
}

/// Deliver any pending event (exception, software interrupt, etc).
pub fn deliver_pending_event<B: CpuBus>(
    state: &mut state::CpuState,
    bus: &mut B,
    pending: &mut PendingEventState,
) -> Result<(), CpuExit> {
    let Some(event) = pending.pending_event.take() else {
        return Ok(());
    };
    bus.sync(state);
    deliver_event(state, bus, pending, event)
}

/// Poll an interrupt controller and deliver an interrupt if permitted.
pub fn poll_and_deliver_external_interrupt<B: CpuBus, C: InterruptController>(
    state: &mut state::CpuState,
    bus: &mut B,
    pending: &mut PendingEventState,
    ctrl: &mut C,
) -> Result<(), CpuExit> {
    // Do not poll the controller (which commonly *acknowledges* the interrupt) unless the CPU is
    // architecturally ready to accept a maskable interrupt *and* there is no already-queued vector.
    //
    // Tier-0 calls this helper at instruction boundaries; in particular, `STI`/`MOV SS`/`POP SS`
    // set an interrupt shadow that must delay maskable interrupt recognition for one instruction.
    //
    // If we were to poll/ack while `IF=0` or the shadow is active, we could consume a PIC/APIC
    // vector without ever delivering it to the guest, leaving the interrupt stuck "in service"
    // (and potentially hanging the VM).
    if pending.pending_event.is_none()
        && pending.external_interrupts.is_empty()
        && (state.rflags() & RFLAGS_IF) != 0
        && pending.interrupt_inhibit == 0
    {
        if let Some(vector) = ctrl.poll_interrupt() {
            pending.inject_external_interrupt(vector);
        }
    }
    deliver_external_interrupt(state, bus, pending)
}

/// Attempt to deliver the next queued external interrupt.
pub fn deliver_external_interrupt<B: CpuBus>(
    state: &mut state::CpuState,
    bus: &mut B,
    pending: &mut PendingEventState,
) -> Result<(), CpuExit> {
    bus.sync(state);
    if pending.pending_event.is_some() {
        // Exceptions/traps/INTn take priority.
        return Ok(());
    }

    if (state.rflags() & RFLAGS_IF) == 0 {
        return Ok(());
    }

    if pending.interrupt_inhibit > 0 {
        return Ok(());
    }

    let Some(vector) = pending.external_interrupts.pop_front() else {
        return Ok(());
    };

    // Maskable interrupts wake the CPU from `HLT` when they are actually delivered.
    state.halted = false;

    let saved_rip = state.rip();
    deliver_event(
        state,
        bus,
        pending,
        PendingEvent::Interrupt {
            vector,
            saved_rip,
            source: InterruptSource::External,
        },
    )
}

/// Execute an IRET/IRETD/IRETQ depending on the current mode.
pub fn iret<B: CpuBus>(
    state: &mut state::CpuState,
    bus: &mut B,
    pending: &mut PendingEventState,
) -> Result<(), CpuExit> {
    bus.sync(state);
    let saved_rip = state.rip();
    let frame = pending.interrupt_frames.last().copied();

    // Real hardware does not track "interrupt frames" — IRET always pops from the
    // stack according to the current mode. Our `interrupt_frames` bookkeeping is only
    // a hint for 32-bit protected-mode stack layout (whether SS:ESP was pushed).
    //
    // Win7 `KiExceptionExit` builds a full IA-32e return frame in software and
    // executes `IRETQ` with *no* matching hardware delivery in this model (e.g. after
    // a soft-fault path that already consumed the #PF bookkeeping frame, or a pure
    // software context restore). Requiring a bookkeeping entry there #GP(0)'d and
    // became KeBugCheckEx(0x1E) with Arg2 = the IRETQ itself and Arg4 = -1.
    let (outcome, pop_bookkeeping) = match (state.mode, frame) {
        (state::CpuMode::Long, Some(InterruptFrame::Long64 { stack_switched })) => (
            iret_long(state, bus, pending, saved_rip, stack_switched)?,
            true,
        ),
        (state::CpuMode::Long, _) => {
            // IA-32e IRET always pops SS:RSP (SDM §6.14.2); ignore mismatched/empty bookkeeping.
            (
                iret_long(state, bus, pending, saved_rip, true)?,
                frame.is_some(),
            )
        }
        (_, Some(InterruptFrame::Real16)) => (iret_real(state, bus, pending, saved_rip)?, true),
        (_, Some(InterruptFrame::Protected32 { stack_switched })) => (
            iret_protected(state, bus, pending, saved_rip, stack_switched)?,
            true,
        ),
        (_, Some(InterruptFrame::Long64 { stack_switched })) if ia32e_active(state) => {
            // Compatibility mode: the interrupted code was 32-bit, but the
            // frame on the stack is the 64-bit IA-32e frame, so the return
            // must pop it with IRETQ semantics.
            (iret_long(state, bus, pending, saved_rip, stack_switched)?, true)
        }
        (_, Some(InterruptFrame::Long64 { .. })) => {
            // Bookkeeping says long frame but CPU is not in long mode — treat as empty.
            return deliver_exception(
                bus,
                state,
                pending,
                Exception::GeneralProtection,
                saved_rip,
                Some(0),
            );
        }
        (_, None) => {
            // Legacy modes still need the layout hint; without it we cannot know
            // whether SS:ESP is on the stack.
            return deliver_exception(
                bus,
                state,
                pending,
                Exception::GeneralProtection,
                saved_rip,
                Some(0),
            );
        }
    };

    if outcome == IretOutcome::Completed {
        if pop_bookkeeping {
            pending.interrupt_frames.pop();
        }
        bus.sync(state);
    }

    Ok(())
}

fn deliver_event<B: CpuBus>(
    state: &mut state::CpuState,
    bus: &mut B,
    pending: &mut PendingEventState,
    event: PendingEvent,
) -> Result<(), CpuExit> {
    match event {
        PendingEvent::Fault {
            exception,
            saved_rip,
            error_code,
        } => deliver_exception(bus, state, pending, exception, saved_rip, error_code),
        PendingEvent::Trap { vector, saved_rip } => deliver_vector(
            bus,
            state,
            pending,
            VectorDelivery {
                vector,
                saved_rip,
                error_code: None,
                is_interrupt: false,
                source: InterruptSource::External,
            },
        ),
        PendingEvent::Interrupt {
            vector,
            saved_rip,
            source,
        } => deliver_vector(
            bus,
            state,
            pending,
            VectorDelivery {
                vector,
                saved_rip,
                error_code: None,
                is_interrupt: true,
                source,
            },
        ),
    }
}

fn deliver_exception<B: CpuBus>(
    bus: &mut B,
    state: &mut state::CpuState,
    pending: &mut PendingEventState,
    exception: Exception,
    saved_rip: u64,
    error_code: Option<u32>,
) -> Result<(), CpuExit> {
    if let Some(first) = pending.delivering_exception {
        if first == Exception::DoubleFault {
            return Err(CpuExit::TripleFault);
        }
        if exception != Exception::DoubleFault && should_double_fault(first, exception) {
            return deliver_exception(
                bus,
                state,
                pending,
                Exception::DoubleFault,
                saved_rip,
                Some(0),
            );
        }
    }

    let prev_delivering = pending.delivering_exception;
    pending.delivering_exception = Some(exception);
    pending.exception_depth = pending.exception_depth.saturating_add(1);

    let code = if exception.pushes_error_code() {
        Some(error_code.unwrap_or(0))
    } else {
        None
    };

    let res = deliver_vector(
        bus,
        state,
        pending,
        VectorDelivery {
            vector: exception.vector(),
            saved_rip,
            error_code: code,
            is_interrupt: false,
            source: InterruptSource::External,
        },
    );

    pending.exception_depth = pending.exception_depth.saturating_sub(1);
    pending.delivering_exception = prev_delivering;
    res
}

fn deliver_vector<B: CpuBus>(
    bus: &mut B,
    state: &mut state::CpuState,
    pending: &mut PendingEventState,
    delivery: VectorDelivery,
) -> Result<(), CpuExit> {
    match state.mode {
        CpuMode::Real | CpuMode::Vm86 => {
            deliver_real_mode(bus, state, pending, delivery.vector, delivery.saved_rip)
        }
        // Compatibility mode (IA-32e active, CS.L=0) is classified as
        // `Protected`, but delivery still uses the 64-bit IDT and frame.
        CpuMode::Protected if ia32e_active(state) => {
            deliver_long_mode(bus, state, pending, delivery)
        }
        CpuMode::Protected => deliver_protected_mode(bus, state, pending, delivery),
        CpuMode::Long => deliver_long_mode(bus, state, pending, delivery),
    }
}

fn deliver_real_mode<B: CpuBus>(
    bus: &mut B,
    state: &mut state::CpuState,
    pending: &mut PendingEventState,
    vector: u8,
    saved_rip: u64,
) -> Result<(), CpuExit> {
    let ivt_addr = (vector as u64) * 4;
    let offset = match read_u16_wrapped(state, bus, ivt_addr) {
        Ok(v) => v as u64,
        Err(e) => return deliver_cpu_exception(bus, state, pending, e, saved_rip),
    };
    let segment = match read_u16_wrapped(state, bus, ivt_addr.wrapping_add(2)) {
        Ok(v) => v,
        Err(e) => return deliver_cpu_exception(bus, state, pending, e, saved_rip),
    };

    // Push FLAGS, CS, IP (in that order).
    let flags = state.rflags() as u16;
    let cs = state.segments.cs.selector;
    let ip = saved_rip as u16;

    if push16(bus, state, pending, flags, saved_rip)? == PushOutcome::NestedExceptionDelivered {
        return Ok(());
    }
    if push16(bus, state, pending, cs, saved_rip)? == PushOutcome::NestedExceptionDelivered {
        return Ok(());
    }
    if push16(bus, state, pending, ip, saved_rip)? == PushOutcome::NestedExceptionDelivered {
        return Ok(());
    }

    // Real-mode INT clears IF and TF.
    let new_flags = (state.rflags() & !(RFLAGS_IF | RFLAGS_TF)) | RFLAGS_RESERVED1;
    state.set_rflags(new_flags);

    // BIOS firmware installs IVT entries that point into ROM stubs containing a
    // host-HLE `HLT; IRET` hypercall boundary. Most begin directly with F4 CF.
    // INT 10h is hybrid: it first routes AH=4Fh to a self-contained VBE ROM
    // implementation and routes all other video services to `HLT; IRET` at +8:
    //
    //   cmp ah,4fh; jne +3; jmp rel16; hlt; iret
    //
    // Tier-0 surfaces the HLT as `BiosInterrupt(vector)` only when
    // `pending_bios_int_valid` is set. The marker is cleared by IRET if the
    // executable VBE branch returns without taking the HLE boundary.
    //
    // Real/v8086 vector delivery can enter these stubs from both software `INT n`
    // and externally injected interrupts/exceptions. Without priming the marker
    // here based on the actual handler bytes, the CPU would execute `HLT` with
    // IF=0 and enter a permanent halt (no wakeup), hanging the VM.
    //
    // Best-effort: if the handler bytes cannot be read, skip stub detection.
    let handler_linear = ((segment as u64) << 4).wrapping_add(offset);
    let mut read_handler_byte = |delta: u64| {
        bus.read_u8(state.apply_a20(handler_linear.wrapping_add(delta)))
            .ok()
    };
    let direct_hle = matches!(
        (read_handler_byte(0), read_handler_byte(1)),
        (Some(0xF4), Some(0xCF))
    );
    let hybrid_int10 = vector == 0x10
        && matches!(
            (
                read_handler_byte(0),
                read_handler_byte(1),
                read_handler_byte(2),
                read_handler_byte(3),
                read_handler_byte(4),
                read_handler_byte(5),
                read_handler_byte(8),
                read_handler_byte(9),
            ),
            (
                Some(0x80),
                Some(0xFC),
                Some(0x4F),
                Some(0x75),
                Some(0x03),
                Some(0xE9),
                Some(0xF4),
                Some(0xCF),
            )
        );
    if direct_hle || hybrid_int10 {
        state.set_pending_bios_int(vector);
    }

    // Load handler CS:IP.
    state.write_reg(Register::CS, segment as u64);
    state.set_ip(offset);

    pending.push_interrupt_frame(InterruptFrame::Real16)
}

fn deliver_protected_mode<B: CpuBus>(
    bus: &mut B,
    state: &mut state::CpuState,
    pending: &mut PendingEventState,
    delivery: VectorDelivery,
) -> Result<(), CpuExit> {
    let gate = match with_supervisor_access(bus, state, |bus, state| {
        read_idt_gate32(bus, state, delivery.vector)
    }) {
        Ok(gate) => gate,
        Err(e) => return deliver_cpu_exception(bus, state, pending, e, delivery.saved_rip),
    };
    if !gate.present {
        return deliver_exception(
            bus,
            state,
            pending,
            Exception::SegmentNotPresent,
            delivery.saved_rip,
            Some(0),
        );
    }

    if gate.gate_type == GateType::Task {
        return deliver_exception(
            bus,
            state,
            pending,
            Exception::GeneralProtection,
            delivery.saved_rip,
            Some(0),
        );
    }

    if delivery.is_interrupt
        && delivery.source == InterruptSource::Software
        && state.cpl() > gate.dpl
    {
        return deliver_exception(
            bus,
            state,
            pending,
            Exception::GeneralProtection,
            delivery.saved_rip,
            Some(0),
        );
    }

    let current_cpl = state.cpl();
    let new_cpl = (gate.selector & 0x3) as u8;
    let old_cs = state.segments.cs.selector;
    let mut stack_switched = false;

    let old_ss = state.segments.ss.selector;
    let old_esp = state.read_gpr32(gpr::RSP);

    // Resolve the handler CS descriptor before touching the stack so the
    // descriptor cache can be loaded together with the selector below.
    let cs_desc = read_cs_descriptor(bus, state, gate.selector);

    if new_cpl < current_cpl {
        let (new_ss_raw, new_esp) = match with_supervisor_access(bus, state, |bus, state| {
            tss32_stack_for_cpl(bus, state, new_cpl)
        }) {
            Ok(stack) => stack,
            Err(e) => return deliver_cpu_exception(bus, state, pending, e, delivery.saved_rip),
        };
        // Hardware forces SS.RPL == CPL for the new stack segment.
        let new_ss = (new_ss_raw & !0b11) | (new_cpl as u16);
        state.segments.ss.selector = new_ss;
        state.write_gpr32(gpr::RSP, new_esp);
        stack_switched = true;

        // Switch to the handler's privilege level before touching the new stack
        // so paging permission checks observe the updated CPL.
        load_cs(state, gate.selector, cs_desc);
        bus.sync(state);

        // Push old SS:ESP on the new stack.
        if push32(bus, state, pending, old_ss as u32, delivery.saved_rip)?
            == PushOutcome::NestedExceptionDelivered
        {
            return Ok(());
        }
        if push32(bus, state, pending, old_esp, delivery.saved_rip)?
            == PushOutcome::NestedExceptionDelivered
        {
            return Ok(());
        }
    }

    // Push return frame.
    let eflags = state.rflags() as u32;
    if push32(bus, state, pending, eflags, delivery.saved_rip)?
        == PushOutcome::NestedExceptionDelivered
    {
        return Ok(());
    }
    if push32(bus, state, pending, old_cs as u32, delivery.saved_rip)?
        == PushOutcome::NestedExceptionDelivered
    {
        return Ok(());
    }
    if push32(
        bus,
        state,
        pending,
        delivery.saved_rip as u32,
        delivery.saved_rip,
    )? == PushOutcome::NestedExceptionDelivered
    {
        return Ok(());
    }

    if let Some(code) = delivery.error_code {
        if push32(bus, state, pending, code, delivery.saved_rip)?
            == PushOutcome::NestedExceptionDelivered
        {
            return Ok(());
        }
    }

    // Clear IF for interrupt gates; trap gates keep IF.
    let mut new_flags = state.rflags();
    if gate.gate_type == GateType::Interrupt {
        new_flags &= !RFLAGS_IF;
    }
    // Always clear TF on entry (interrupt or trap gate).
    new_flags &= !RFLAGS_TF;
    new_flags |= RFLAGS_RESERVED1;
    state.set_rflags(new_flags);

    load_cs(state, gate.selector, cs_desc);
    state.set_ip(gate.offset as u64);

    pending.push_interrupt_frame(InterruptFrame::Protected32 { stack_switched })
}

fn deliver_long_mode<B: CpuBus>(
    bus: &mut B,
    state: &mut state::CpuState,
    pending: &mut PendingEventState,
    delivery: VectorDelivery,
) -> Result<(), CpuExit> {
    let gate = match with_supervisor_access(bus, state, |bus, state| {
        read_idt_gate64(bus, state, delivery.vector)
    }) {
        Ok(gate) => gate,
        Err(e) => return deliver_cpu_exception(bus, state, pending, e, delivery.saved_rip),
    };
    if !gate.present {
        return deliver_exception(
            bus,
            state,
            pending,
            Exception::SegmentNotPresent,
            delivery.saved_rip,
            Some(0),
        );
    }

    if gate.gate_type == GateType::Task {
        return deliver_exception(
            bus,
            state,
            pending,
            Exception::GeneralProtection,
            delivery.saved_rip,
            Some(0),
        );
    }

    if delivery.is_interrupt
        && delivery.source == InterruptSource::Software
        && state.cpl() > gate.dpl
    {
        return deliver_exception(
            bus,
            state,
            pending,
            Exception::GeneralProtection,
            delivery.saved_rip,
            Some(0),
        );
    }

    if !is_canonical(gate.offset) {
        return deliver_exception(
            bus,
            state,
            pending,
            Exception::GeneralProtection,
            delivery.saved_rip,
            Some(0),
        );
    }

    let current_cpl = state.cpl();
    let new_cpl = (gate.selector & 0x3) as u8;
    let old_cs = state.segments.cs.selector;

    let old_rsp = state.read_gpr64(gpr::RSP);
    let old_ss = state.segments.ss.selector;

    // Resolve the handler CS descriptor before touching the stack so the
    // descriptor cache can be loaded together with the selector below.
    // This is what transitions compatibility-mode code into the 64-bit
    // handler (CS.L=1) instead of leaving the stale 32-bit cache in place.
    let cs_desc = read_cs_descriptor(bus, state, gate.selector);

    let mut used_ist = false;
    if gate.ist != 0 {
        used_ist = true;
        let new_rsp = match with_supervisor_access(bus, state, |bus, state| {
            tss64_ist_stack(bus, state, gate.ist)
        }) {
            Ok(rsp) => {
                if rsp != 0 && is_canonical(rsp) {
                    rsp
                } else {
                    return deliver_exception(
                        bus,
                        state,
                        pending,
                        Exception::InvalidTss,
                        delivery.saved_rip,
                        Some(0),
                    );
                }
            }
            Err(e) => return deliver_cpu_exception(bus, state, pending, e, delivery.saved_rip),
        };
        state.write_gpr64(gpr::RSP, new_rsp);
    } else if new_cpl < current_cpl {
        let new_rsp = match with_supervisor_access(bus, state, |bus, state| {
            tss64_rsp_for_cpl(bus, state, new_cpl)
        }) {
            Ok(rsp) => {
                if rsp != 0 && is_canonical(rsp) {
                    rsp
                } else {
                    return deliver_exception(
                        bus,
                        state,
                        pending,
                        Exception::InvalidTss,
                        delivery.saved_rip,
                        Some(0),
                    );
                }
            }
            Err(e) => return deliver_cpu_exception(bus, state, pending, e, delivery.saved_rip),
        };
        state.write_gpr64(gpr::RSP, new_rsp);
    }

    // IA-32e: the processor forces 16-byte stack alignment *before* pushing the
    // interrupt/exception frame (Intel SDM Vol. 3, "Interrupt Stack Frame").
    // Without this, kernel trap handlers that `movaps` into the frame take #GP
    // (seen at Win7 `KiDebugTrapOrFault` after `DbgBreakPointWithStatus`).
    // IST and privilege-switched stacks are also aligned: firmware/OS stacks are
    // 16-byte based, but masking is still required for IST values that may not be.
    {
        let rsp = state.read_gpr64(gpr::RSP) & !0xFu64;
        state.write_gpr64(gpr::RSP, rsp);
    }

    // In 64-bit mode the interrupt stack frame *always* includes SS:RSP, even on
    // same-privilege delivery without IST (Intel SDM Vol. 3 §6.14.2). Previously
    // we only pushed SS:RSP on privilege/IST switches, so same-CPL #PF frames were
    // 32 bytes instead of 48 — Win7 KiPageFault then read garbage for "old RSP/SS"
    // and eventually KeBugCheckEx(0x50) with a corrupted address.
    let _stack_switched = used_ist || new_cpl < current_cpl;
    if new_cpl < current_cpl {
        // Switch to the handler's privilege level before touching the new stack
        // so paging permission checks observe the updated CPL.
        load_cs(state, gate.selector, cs_desc);
        bus.sync(state);
    }

    if push64(bus, state, pending, old_ss as u64, delivery.saved_rip)?
        == PushOutcome::NestedExceptionDelivered
    {
        return Ok(());
    }
    if push64(bus, state, pending, old_rsp, delivery.saved_rip)?
        == PushOutcome::NestedExceptionDelivered
    {
        return Ok(());
    }
    if new_cpl < current_cpl {
        // In IA-32e mode the CPU loads a NULL selector into SS on privilege transition.
        state.segments.ss.selector = 0;
        state.segments.ss.base = 0;
        state.segments.ss.limit = 0xFFFF_FFFF;
        state.segments.ss.access = 0;
    }

    // Push return frame (RFLAGS, CS, RIP, error code).
    // Layout at final RSP (low → high): error, RIP, CS, RFLAGS, old RSP, old SS.
    let rflags = state.rflags();
    if push64(bus, state, pending, rflags, delivery.saved_rip)?
        == PushOutcome::NestedExceptionDelivered
    {
        return Ok(());
    }
    if push64(bus, state, pending, old_cs as u64, delivery.saved_rip)?
        == PushOutcome::NestedExceptionDelivered
    {
        return Ok(());
    }
    if push64(bus, state, pending, delivery.saved_rip, delivery.saved_rip)?
        == PushOutcome::NestedExceptionDelivered
    {
        return Ok(());
    }

    if let Some(code) = delivery.error_code {
        if push64(bus, state, pending, code as u64, delivery.saved_rip)?
            == PushOutcome::NestedExceptionDelivered
        {
            return Ok(());
        }
    }

    // Clear IF for interrupt gates; trap gates keep IF.
    let mut new_flags = state.rflags();
    if gate.gate_type == GateType::Interrupt {
        new_flags &= !RFLAGS_IF;
    }
    new_flags &= !RFLAGS_TF;
    new_flags |= RFLAGS_RESERVED1;
    state.set_rflags(new_flags);

    load_cs(state, gate.selector, cs_desc);
    state.set_ip(gate.offset);

    // Always true for long-mode frames now (SS:RSP always present); keep the
    // flag for IRET so it always pops the full 5/6-qword frame.
    pending.push_interrupt_frame(InterruptFrame::Long64 {
        stack_switched: true,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum IretOutcome {
    Completed,
    ExceptionDelivered,
}

fn iret_real<B: CpuBus>(
    state: &mut state::CpuState,
    bus: &mut B,
    pending: &mut PendingEventState,
    saved_rip: u64,
) -> Result<IretOutcome, CpuExit> {
    let ip = match pop16(bus, state) {
        Ok(v) => v as u64,
        Err(e) => {
            deliver_cpu_exception(bus, state, pending, e, saved_rip)?;
            return Ok(IretOutcome::ExceptionDelivered);
        }
    };
    let cs = match pop16(bus, state) {
        Ok(v) => v,
        Err(e) => {
            deliver_cpu_exception(bus, state, pending, e, saved_rip)?;
            return Ok(IretOutcome::ExceptionDelivered);
        }
    };
    let flags = match pop16(bus, state) {
        Ok(v) => v as u64,
        Err(e) => {
            deliver_cpu_exception(bus, state, pending, e, saved_rip)?;
            return Ok(IretOutcome::ExceptionDelivered);
        }
    };

    state.write_reg(Register::CS, cs as u64);
    state.set_ip(ip);

    let new_flags = (state.rflags() & !0xFFFF) | (flags & 0xFFFF) | RFLAGS_RESERVED1;
    state.set_rflags(new_flags);
    Ok(IretOutcome::Completed)
}

fn iret_protected<B: CpuBus>(
    state: &mut state::CpuState,
    bus: &mut B,
    pending: &mut PendingEventState,
    saved_rip: u64,
    stack_switched: bool,
) -> Result<IretOutcome, CpuExit> {
    let new_eip = match pop32(bus, state) {
        Ok(v) => v as u64,
        Err(e) => {
            deliver_cpu_exception(bus, state, pending, e, saved_rip)?;
            return Ok(IretOutcome::ExceptionDelivered);
        }
    };
    let new_cs = match pop32(bus, state) {
        Ok(v) => v as u16,
        Err(e) => {
            deliver_cpu_exception(bus, state, pending, e, saved_rip)?;
            return Ok(IretOutcome::ExceptionDelivered);
        }
    };
    let new_eflags = match pop32(bus, state) {
        Ok(v) => v as u64,
        Err(e) => {
            deliver_cpu_exception(bus, state, pending, e, saved_rip)?;
            return Ok(IretOutcome::ExceptionDelivered);
        }
    };

    let current_cpl = state.cpl();
    let return_cpl = (new_cs & 0x3) as u8;

    if return_cpl < current_cpl {
        // IRET cannot transfer control to a more privileged CPL.
        deliver_exception(
            bus,
            state,
            pending,
            Exception::GeneralProtection,
            saved_rip,
            Some(0),
        )?;
        return Ok(IretOutcome::ExceptionDelivered);
    }

    let (new_esp, new_ss) = if stack_switched || return_cpl > current_cpl {
        let esp = match pop32(bus, state) {
            Ok(v) => v as u64,
            Err(e) => {
                deliver_cpu_exception(bus, state, pending, e, saved_rip)?;
                return Ok(IretOutcome::ExceptionDelivered);
            }
        };
        let ss = match pop32(bus, state) {
            Ok(v) => v as u16,
            Err(e) => {
                deliver_cpu_exception(bus, state, pending, e, saved_rip)?;
                return Ok(IretOutcome::ExceptionDelivered);
            }
        };
        (Some(esp), Some(ss))
    } else {
        (None, None)
    };

    // Load the return CS descriptor cache (base/limit/D-bit), not just the
    // selector, so execution resumes with the target segment's properties.
    let cs_desc = read_cs_descriptor(bus, state, new_cs);
    load_cs(state, new_cs, cs_desc);
    state.set_ip(new_eip);

    let cur = state.rflags();
    let mut write_mask = 0xFFFF_FFFFu64;
    // Protected-mode IRET applies the same privilege gating as POPF:
    // - IOPL can only change at CPL0.
    // - IF can only change when CPL <= IOPL.
    if current_cpl != 0 {
        write_mask &= !RFLAGS_IOPL_MASK;
    }
    let iopl = ((cur & RFLAGS_IOPL_MASK) >> 12) as u8;
    if current_cpl > iopl {
        write_mask &= !RFLAGS_IF;
    }
    write_mask &= !(RFLAGS_VM | RFLAGS_VIF | RFLAGS_VIP);

    let new_low = (cur & 0xFFFF_FFFF & !write_mask) | (new_eflags & 0xFFFF_FFFF & write_mask);
    let merged = (cur & !0xFFFF_FFFF) | new_low | RFLAGS_RESERVED1;
    state.set_rflags(merged);

    if let (Some(esp), Some(ss)) = (new_esp, new_ss) {
        state.write_gpr32(gpr::RSP, esp as u32);
        state.segments.ss.selector = ss;
    }

    Ok(IretOutcome::Completed)
}

fn iret_long<B: CpuBus>(
    state: &mut state::CpuState,
    bus: &mut B,
    pending: &mut PendingEventState,
    saved_rip: u64,
    stack_switched: bool,
) -> Result<IretOutcome, CpuExit> {
    let new_rip = match pop64(bus, state) {
        Ok(v) => v,
        Err(e) => {
            deliver_cpu_exception(bus, state, pending, e, saved_rip)?;
            return Ok(IretOutcome::ExceptionDelivered);
        }
    };
    let new_cs = match pop64(bus, state) {
        Ok(v) => v as u16,
        Err(e) => {
            deliver_cpu_exception(bus, state, pending, e, saved_rip)?;
            return Ok(IretOutcome::ExceptionDelivered);
        }
    };
    let new_rflags = match pop64(bus, state) {
        Ok(v) => v,
        Err(e) => {
            deliver_cpu_exception(bus, state, pending, e, saved_rip)?;
            return Ok(IretOutcome::ExceptionDelivered);
        }
    };

    if !is_canonical(new_rip) {
        // Non-canonical return RIP faults with #GP(0).
        deliver_exception(
            bus,
            state,
            pending,
            Exception::GeneralProtection,
            saved_rip,
            Some(0),
        )?;
        return Ok(IretOutcome::ExceptionDelivered);
    }

    let current_cpl = state.cpl();
    let return_cpl = (new_cs & 0x3) as u8;

    if return_cpl < current_cpl {
        // IRETQ cannot transfer control to a more privileged CPL.
        deliver_exception(
            bus,
            state,
            pending,
            Exception::GeneralProtection,
            saved_rip,
            Some(0),
        )?;
        return Ok(IretOutcome::ExceptionDelivered);
    }

    // 64-bit IRET always pops SS:RSP (matches always-pushed long-mode frame).
    // `stack_switched` is retained for older bookkeeping; treat as always on.
    let _ = stack_switched;
    let new_rsp = match pop64(bus, state) {
        Ok(v) => v,
        Err(e) => {
            deliver_cpu_exception(bus, state, pending, e, saved_rip)?;
            return Ok(IretOutcome::ExceptionDelivered);
        }
    };
    let new_ss = match pop64(bus, state) {
        Ok(v) => v as u16,
        Err(e) => {
            deliver_cpu_exception(bus, state, pending, e, saved_rip)?;
            return Ok(IretOutcome::ExceptionDelivered);
        }
    };

    if !is_canonical(new_rsp) {
        // Non-canonical return RSP faults with #GP(0).
        deliver_exception(
            bus,
            state,
            pending,
            Exception::GeneralProtection,
            saved_rip,
            Some(0),
        )?;
        return Ok(IretOutcome::ExceptionDelivered);
    }

    // Load the return CS descriptor cache (base/limit/L-bit), not just the
    // selector: returning to compatibility mode must restore the 32-bit
    // segment (and mode), and returning to 64-bit code must restore CS.L.
    let cs_desc = read_cs_descriptor(bus, state, new_cs);
    load_cs(state, new_cs, cs_desc);
    state.set_ip(new_rip);

    let cur = state.rflags();
    let mut write_mask = u64::MAX;
    // IRETQ applies the same privilege gating as POPF/IRET:
    // - IOPL can only change at CPL0.
    // - IF can only change when CPL <= IOPL.
    if current_cpl != 0 {
        write_mask &= !RFLAGS_IOPL_MASK;
    }
    let iopl = ((cur & RFLAGS_IOPL_MASK) >> 12) as u8;
    if current_cpl > iopl {
        write_mask &= !RFLAGS_IF;
    }
    write_mask &= !(RFLAGS_VM | RFLAGS_VIF | RFLAGS_VIP);
    // Hardware loads only the architecturally defined RFLAGS bits from the
    // stack frame. Guests often write CS/SS as 16-bit and RFLAGS as 32-bit into
    // an 8-byte slot, leaving stale high bytes; merging those into RFLAGS made
    // the register look like 0xfffff88000000202 after KiExceptionExit.
    write_mask &= 0xFFFF_FFFF;

    let merged = (cur & !write_mask) | (new_rflags & write_mask) | RFLAGS_RESERVED1;
    state.set_rflags(merged);

    state.write_gpr64(gpr::RSP, new_rsp);
    // Restore SS properly: null selector is valid in 64-bit mode and must be
    // marked unusable (same as `load_seg`). A bare selector write left base/limit
    // /access stale and could mis-handle the next stack op after IRETQ.
    if new_ss == 0 && matches!(state.mode, state::CpuMode::Long) {
        state.segments.ss.selector = 0;
        state.segments.ss.base = 0;
        state.segments.ss.limit = 0;
        state.segments.ss.access = state::SEG_ACCESS_UNUSABLE;
    } else if matches!(state.mode, state::CpuMode::Long) {
        // Long-mode SS base is always 0; clear UNUSABLE if we previously returned
        // with a null SS. Full GDT reload is not required for stack address formation.
        state.segments.ss.selector = new_ss;
        state.segments.ss.base = 0;
        state.segments.ss.access &= !state::SEG_ACCESS_UNUSABLE;
    } else if ia32e_active(state) {
        // Returning to compatibility mode: SS base/limit/B-bit are effective
        // again, so reload the descriptor cache when one is available.
        state.segments.ss.selector = new_ss;
        if let Some(desc) = read_ss_descriptor(bus, state, new_ss) {
            state.segments.ss.base = desc.base;
            state.segments.ss.limit = desc.limit;
            state.segments.ss.access = desc.attrs.encode_access_rights();
        } else {
            state.segments.ss.base = 0;
            state.segments.ss.access &= !state::SEG_ACCESS_UNUSABLE;
        }
    } else {
        state.segments.ss.selector = new_ss;
    }

    Ok(IretOutcome::Completed)
}

fn read_idt_gate32<B: CpuBus>(
    bus: &mut B,
    state: &state::CpuState,
    vector: u8,
) -> Result<IdtGate32, CpuException> {
    let entry_size = 8u64;
    let offset = (vector as u64) * entry_size;
    if offset + (entry_size - 1) > state.tables.idtr.limit as u64 {
        return Err(CpuException::gp0());
    }

    let addr = state.tables.idtr.base + offset;
    let offset_low = read_u16_wrapped(state, bus, addr)? as u32;
    let selector = read_u16_wrapped(state, bus, addr.wrapping_add(2))?;
    let type_attr = bus.read_u8(state.apply_a20(addr.wrapping_add(5)))?;
    let offset_high = read_u16_wrapped(state, bus, addr.wrapping_add(6))? as u32;
    let offset = offset_low | (offset_high << 16);

    let present = (type_attr & 0x80) != 0;
    let dpl = (type_attr >> 5) & 0x3;
    let gate_type = match type_attr & 0x0F {
        0xE => GateType::Interrupt,
        0xF => GateType::Trap,
        0x5 => GateType::Task,
        _ => return Err(CpuException::gp0()),
    };

    Ok(IdtGate32 {
        offset,
        selector,
        gate_type,
        dpl,
        present,
    })
}

fn read_idt_gate64<B: CpuBus>(
    bus: &mut B,
    state: &state::CpuState,
    vector: u8,
) -> Result<IdtGate64, CpuException> {
    let entry_size = 16u64;
    let offset = (vector as u64) * entry_size;
    if offset + (entry_size - 1) > state.tables.idtr.limit as u64 {
        return Err(CpuException::gp0());
    }

    let addr = state.tables.idtr.base + offset;
    let offset_low = read_u16_wrapped(state, bus, addr)? as u64;
    let selector = read_u16_wrapped(state, bus, addr.wrapping_add(2))?;
    let ist = bus.read_u8(state.apply_a20(addr.wrapping_add(4)))? & 0x7;
    let type_attr = bus.read_u8(state.apply_a20(addr.wrapping_add(5)))?;
    let offset_mid = read_u16_wrapped(state, bus, addr.wrapping_add(6))? as u64;
    let offset_high = read_u32_wrapped(state, bus, addr.wrapping_add(8))? as u64;
    let offset = offset_low | (offset_mid << 16) | (offset_high << 32);

    let present = (type_attr & 0x80) != 0;
    let dpl = (type_attr >> 5) & 0x3;
    let gate_type = match type_attr & 0x0F {
        0xE => GateType::Interrupt,
        0xF => GateType::Trap,
        0x5 => GateType::Task,
        _ => return Err(CpuException::gp0()),
    };

    Ok(IdtGate64 {
        offset,
        selector,
        gate_type,
        dpl,
        present,
        ist,
    })
}

fn push16<B: CpuBus>(
    bus: &mut B,
    state: &mut state::CpuState,
    pending: &mut PendingEventState,
    value: u16,
    saved_rip: u64,
) -> Result<PushOutcome, CpuExit> {
    // Commit SP only after the store succeeds so a stack #PF leaves the
    // instruction (or frame construction step) restartable.
    let sp = state.read_gpr16(gpr::RSP).wrapping_sub(2);
    let addr = state.apply_a20(stack_base(state).wrapping_add(sp as u64));
    match write_u16_wrapped(state, bus, addr, value) {
        Ok(()) => {
            state.write_gpr16(gpr::RSP, sp);
            Ok(PushOutcome::Pushed)
        }
        Err(e) => deliver_cpu_exception(bus, state, pending, e, saved_rip)
            .map(|()| PushOutcome::NestedExceptionDelivered),
    }
}

fn push32<B: CpuBus>(
    bus: &mut B,
    state: &mut state::CpuState,
    pending: &mut PendingEventState,
    value: u32,
    saved_rip: u64,
) -> Result<PushOutcome, CpuExit> {
    let esp = state.read_gpr32(gpr::RSP).wrapping_sub(4);
    let addr = state.apply_a20(stack_base(state).wrapping_add(esp as u64));
    match write_u32_wrapped(state, bus, addr, value) {
        Ok(()) => {
            state.write_gpr32(gpr::RSP, esp);
            Ok(PushOutcome::Pushed)
        }
        Err(e) => deliver_cpu_exception(bus, state, pending, e, saved_rip)
            .map(|()| PushOutcome::NestedExceptionDelivered),
    }
}

fn push64<B: CpuBus>(
    bus: &mut B,
    state: &mut state::CpuState,
    pending: &mut PendingEventState,
    value: u64,
    saved_rip: u64,
) -> Result<PushOutcome, CpuExit> {
    let rsp = state.read_gpr64(gpr::RSP).wrapping_sub(8);
    let addr = state.apply_a20(stack_base(state).wrapping_add(rsp));
    match write_u64_wrapped(state, bus, addr, value) {
        Ok(()) => {
            state.write_gpr64(gpr::RSP, rsp);
            Ok(PushOutcome::Pushed)
        }
        Err(e) => deliver_cpu_exception(bus, state, pending, e, saved_rip)
            .map(|()| PushOutcome::NestedExceptionDelivered),
    }
}

fn pop16<B: CpuBus>(bus: &mut B, state: &mut state::CpuState) -> Result<u16, CpuException> {
    let sp = state.read_gpr16(gpr::RSP);
    let addr = state.apply_a20(stack_base(state).wrapping_add(sp as u64));
    let value = read_u16_wrapped(state, bus, addr)?;
    state.write_gpr16(gpr::RSP, sp.wrapping_add(2));
    Ok(value)
}

fn pop32<B: CpuBus>(bus: &mut B, state: &mut state::CpuState) -> Result<u32, CpuException> {
    let esp = state.read_gpr32(gpr::RSP);
    let addr = state.apply_a20(stack_base(state).wrapping_add(esp as u64));
    let value = read_u32_wrapped(state, bus, addr)?;
    state.write_gpr32(gpr::RSP, esp.wrapping_add(4));
    Ok(value)
}

fn pop64<B: CpuBus>(bus: &mut B, state: &mut state::CpuState) -> Result<u64, CpuException> {
    let rsp = state.read_gpr64(gpr::RSP);
    let addr = state.apply_a20(stack_base(state).wrapping_add(rsp));
    let value = read_u64_wrapped(state, bus, addr)?;
    state.write_gpr64(gpr::RSP, rsp.wrapping_add(8));
    Ok(value)
}

fn stack_base(state: &state::CpuState) -> u64 {
    state.seg_base_reg(Register::SS)
}

fn is_canonical(addr: u64) -> bool {
    // Canonical if bits 63:48 are sign-extension of bit 47.
    let sign = (addr >> 47) & 1;
    let upper = addr >> 48;
    if sign == 0 {
        upper == 0
    } else {
        upper == 0xFFFF
    }
}

fn tss32_stack_for_cpl<B: CpuBus>(
    bus: &mut B,
    state: &state::CpuState,
    cpl: u8,
) -> Result<(u16, u32), CpuException> {
    if state.tables.tr.is_unusable()
        || !state.tables.tr.is_present()
        || (state.tables.tr.selector >> 3) == 0
        || state.tables.tr.s()
        || !matches!(state.tables.tr.typ(), 0x9 | 0xB)
    {
        return Err(CpuException::ts(0));
    }
    if cpl > 2 {
        return Err(CpuException::ts(0));
    }
    let base = state.tables.tr.base;
    let ring_off = (cpl as u64) * 8;
    let esp_off = 4u64 + ring_off;
    let ss_off = 8u64 + ring_off;
    let limit = state.tables.tr.limit as u64;
    if esp_off.checked_add(3).is_none_or(|end| end > limit)
        || ss_off.checked_add(1).is_none_or(|end| end > limit)
    {
        return Err(CpuException::ts(0));
    }
    let esp_addr = base.checked_add(esp_off).ok_or(CpuException::ts(0))?;
    let ss_addr = base.checked_add(ss_off).ok_or(CpuException::ts(0))?;
    let esp = read_u32_wrapped(state, bus, esp_addr)?;
    let ss = read_u16_wrapped(state, bus, ss_addr)?;
    if (ss >> 3) == 0 {
        return Err(CpuException::ts(0));
    }
    Ok((ss, esp))
}

fn tss64_rsp_for_cpl<B: CpuBus>(
    bus: &mut B,
    state: &state::CpuState,
    cpl: u8,
) -> Result<u64, CpuException> {
    if state.tables.tr.is_unusable()
        || !state.tables.tr.is_present()
        || (state.tables.tr.selector >> 3) == 0
        || state.tables.tr.s()
        || !matches!(state.tables.tr.typ(), 0x9 | 0xB)
    {
        return Err(CpuException::ts(0));
    }
    if cpl > 2 {
        return Err(CpuException::ts(0));
    }
    let base = state.tables.tr.base;
    let off = 4u64 + (cpl as u64) * 8;
    let limit = state.tables.tr.limit as u64;
    if off.checked_add(7).is_none_or(|end| end > limit) {
        return Err(CpuException::ts(0));
    }
    let addr = base.checked_add(off).ok_or(CpuException::ts(0))?;
    read_u64_wrapped(state, bus, addr)
}

fn tss64_ist_stack<B: CpuBus>(
    bus: &mut B,
    state: &state::CpuState,
    ist: u8,
) -> Result<u64, CpuException> {
    if state.tables.tr.is_unusable()
        || !state.tables.tr.is_present()
        || (state.tables.tr.selector >> 3) == 0
        || state.tables.tr.s()
        || !matches!(state.tables.tr.typ(), 0x9 | 0xB)
    {
        return Err(CpuException::ts(0));
    }
    if !(1..=7).contains(&ist) {
        return Err(CpuException::ts(0));
    }
    let base = state.tables.tr.base;
    let off = 0x24u64 + (ist as u64 - 1) * 8;
    let limit = state.tables.tr.limit as u64;
    if off.checked_add(7).is_none_or(|end| end > limit) {
        return Err(CpuException::ts(0));
    }
    let addr = base.checked_add(off).ok_or(CpuException::ts(0))?;
    read_u64_wrapped(state, bus, addr)
}
