use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;

use crate::device::{UsbInResult, UsbOutResult};
use crate::hub::RootHub;
use crate::memory::MemoryBus;
use crate::visited_set::VisitedSet;
use crate::SetupPacket;

use super::regs::{
    USBINT_CAUSE_IOC, USBINT_CAUSE_SHORT_PACKET, USBSTS_HSE, USBSTS_USBERRINT, USBSTS_USBINT,
};

/// Maximum number of schedule link pointers walked per frame.
///
/// UHCI schedule structures are guest-controlled and can contain cycles. Without bounding, an
/// adversarial schedule can hang `tick_1ms()` in an infinite loop.
const MAX_SCHEDULE_LINKS_PER_FRAME: usize = 4096;

/// Maximum number of consecutive TDs processed as part of a single TD chain walk.
///
/// `process_td_chain` previously used recursion to process a linked list of TDs; an adversarial
/// guest could construct a very deep chain and risk overflowing the Rust stack. Keep this bounded
/// and iterative.
const MAX_TD_CHAIN_STEPS: usize = 1024;

/// Maximum number of TDs processed via a QH element list per frame.
const MAX_QH_ELEMENT_STEPS: usize = 1024;

const PID_IN: u8 = 0x69;
const PID_OUT: u8 = 0xe1;
const PID_SETUP: u8 = 0x2d;

const LINK_PTR_TERMINATE: u32 = 1 << 0;
const LINK_PTR_QH: u32 = 1 << 1;

const TD_STATUS_ACTIVE: u32 = 1 << 23;
const TD_STATUS_STALLED: u32 = 1 << 22;
const TD_STATUS_DATA_BUFFER_ERROR: u32 = 1 << 21;
const TD_STATUS_NAK: u32 = 1 << 19;
const TD_STATUS_CRC_TIMEOUT: u32 = 1 << 18;

const TD_CTRL_IOC: u32 = 1 << 24;
const TD_CTRL_SPD: u32 = 1 << 29;

#[derive(Clone, Copy, Debug)]
struct LinkPointer(u32);

impl LinkPointer {
    fn terminated(self) -> bool {
        self.0 & LINK_PTR_TERMINATE != 0
    }

    fn is_qh(self) -> bool {
        self.0 & LINK_PTR_QH != 0
    }

    fn addr(self) -> u32 {
        self.0 & 0xffff_fff0
    }
}

/// USB data-toggle state for non-control endpoints, keyed by
/// `(device address, endpoint number, is_in)`.
///
/// The value is the toggle the device side expects/sends next (`false` =
/// DATA0, `true` = DATA1); endpoints start at DATA0 after reset,
/// `SET_CONFIGURATION`, `SET_INTERFACE` or `CLEAR_FEATURE(ENDPOINT_HALT)`.
/// The toggle flips only after a successfully ACKed data packet; NAK, STALL
/// and timeout leave it unchanged (USB 2.0 section 8.6).
///
/// Endpoint 0 is intentionally not tracked here: its toggle sequence is
/// driven by the control-transfer stage (SETUP is always DATA0, the data
/// stage starts at DATA1 and the status stage is always DATA1), which the
/// schedule walker cannot see. `AttachedUsbDevice` owns that stage machine.
#[derive(Clone, Debug, Default)]
pub(crate) struct DataToggles {
    expected: BTreeMap<(u8, u8, bool), bool>,
}

impl DataToggles {
    pub(crate) fn expected(&self, dev_addr: u8, endpoint: u8, is_in: bool) -> bool {
        self.expected
            .get(&(dev_addr, endpoint, is_in))
            .copied()
            .unwrap_or(false)
    }

    fn flip(&mut self, dev_addr: u8, endpoint: u8, is_in: bool) {
        let cur = self.expected(dev_addr, endpoint, is_in);
        self.expected.insert((dev_addr, endpoint, is_in), !cur);
    }

    fn set(&mut self, dev_addr: u8, endpoint: u8, is_in: bool, toggle: bool) {
        self.expected.insert((dev_addr, endpoint, is_in), toggle);
    }

    fn reset_device(&mut self, dev_addr: u8) {
        self.expected.retain(|&(addr, _, _), _| addr != dev_addr);
    }

    fn reset_endpoint(&mut self, dev_addr: u8, endpoint: u8, is_in: bool) {
        self.expected.remove(&(dev_addr, endpoint, is_in));
    }

    pub(crate) fn clear(&mut self) {
        self.expected.clear();
    }

    /// Snapshot encoding: one `[dev_addr, endpoint, is_in, toggle]` record
    /// per tracked endpoint.
    pub(crate) fn snapshot_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.expected.len() * 4);
        for (&(addr, ep, is_in), &toggle) in &self.expected {
            out.extend_from_slice(&[addr, ep, is_in as u8, toggle as u8]);
        }
        out
    }

    pub(crate) fn load_snapshot_bytes(&mut self, bytes: &[u8]) {
        self.expected.clear();
        for rec in bytes.chunks_exact(4) {
            let (addr, ep) = (rec[0], rec[1]);
            if addr > 127 || ep == 0 || ep > 15 {
                continue;
            }
            self.expected.insert((addr, ep, rec[2] != 0), rec[3] != 0);
        }
    }
}

pub(crate) struct ScheduleContext<'a, M: MemoryBus + ?Sized> {
    pub mem: &'a mut M,
    pub hub: &'a mut RootHub,
    pub usbsts: &'a mut u16,
    pub usbint_causes: &'a mut u16,
    pub toggles: &'a mut DataToggles,
}

pub(crate) fn process_frame<M: MemoryBus + ?Sized>(
    ctx: &mut ScheduleContext<'_, M>,
    flbaseadd: u32,
    frame_index: u16,
) {
    let entry_off = (frame_index as u32).saturating_mul(4);
    let Some(entry_addr) = flbaseadd.checked_add(entry_off) else {
        // Frame list indexing overflowed the 32-bit physical address space. Treat this as a host
        // system error rather than allowing wraparound to alias low memory.
        *ctx.usbsts |= USBSTS_USBERRINT | USBSTS_HSE;
        return;
    };
    let link = LinkPointer(ctx.mem.read_u32(u64::from(entry_addr)));
    walk_link(ctx, link);
}

fn walk_link<M: MemoryBus + ?Sized>(ctx: &mut ScheduleContext<'_, M>, mut link: LinkPointer) {
    let mut visited = VisitedSet::new(MAX_SCHEDULE_LINKS_PER_FRAME);
    for _ in 0..MAX_SCHEDULE_LINKS_PER_FRAME {
        if link.terminated() {
            return;
        }

        let addr = link.addr();
        if addr == 0 {
            // Treat null pointers as terminated. This prevents hangs when the guest programs an
            // uninitialized frame list (all zeros).
            return;
        }

        if visited.insert(addr) {
            // Cycle detected in guest schedule memory.
            *ctx.usbsts |= USBSTS_USBERRINT | USBSTS_HSE;
            return;
        }

        link = if link.is_qh() {
            process_qh(ctx, addr)
        } else {
            process_td_chain(ctx, addr)
        };
    }

    // Schedule traversal budget exceeded.
    // If the schedule naturally terminated exactly at the budget boundary, treat that as success;
    // otherwise surface a schedule fault so `tick_1ms()` stays bounded.
    //
    // Note that we treat `addr=0` as termination throughout schedule walking to avoid hangs when the
    // guest programs an uninitialized frame list (all zeros). Preserve that behavior here too.
    if !link.terminated() && link.addr() != 0 {
        *ctx.usbsts |= USBSTS_USBERRINT | USBSTS_HSE;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;

    struct TestMem {
        data: Vec<u8>,
    }

    impl TestMem {
        fn new(size: usize) -> Self {
            Self {
                data: vec![0; size],
            }
        }

        fn write_u32(&mut self, addr: u64, value: u32) {
            let addr = addr as usize;
            self.data[addr..addr + 4].copy_from_slice(&value.to_le_bytes());
        }
    }

    impl MemoryBus for TestMem {
        fn read_physical(&mut self, paddr: u64, buf: &mut [u8]) {
            let start = paddr as usize;
            let end = start.saturating_add(buf.len());
            if end > self.data.len() {
                buf.fill(0);
                return;
            }
            buf.copy_from_slice(&self.data[start..end]);
        }

        fn write_physical(&mut self, paddr: u64, buf: &[u8]) {
            let start = paddr as usize;
            let end = start.saturating_add(buf.len());
            if end > self.data.len() {
                return;
            }
            self.data[start..end].copy_from_slice(buf);
        }
    }

    struct PanicMem;

    impl MemoryBus for PanicMem {
        fn read_physical(&mut self, paddr: u64, _buf: &mut [u8]) {
            panic!("unexpected DMA read at {paddr:#x}");
        }

        fn write_physical(&mut self, paddr: u64, _buf: &[u8]) {
            panic!("unexpected DMA write at {paddr:#x}");
        }
    }

    #[test]
    fn uhci_schedule_walk_terminates_on_self_referential_qh() {
        // Frame list entry points at a QH that links to itself (horizontal), with no element chain.
        let mut mem = TestMem::new(0x2000);
        let mut hub = RootHub::new();
        let mut usbsts = 0u16;
        let mut usbint_causes = 0u16;
        let mut toggles = DataToggles::default();
        let mut ctx = ScheduleContext {
            mem: &mut mem,
            hub: &mut hub,
            usbsts: &mut usbsts,
            usbint_causes: &mut usbint_causes,
            toggles: &mut toggles,
        };

        let flbaseadd = 0u32;
        let qh_addr = 0x100u32;
        let qh_link = qh_addr | LINK_PTR_QH;

        // Frame list entry 0 -> QH.
        ctx.mem.write_u32(flbaseadd as u64, qh_link);
        // QH horizontal pointer -> itself.
        ctx.mem.write_u32(qh_addr as u64, qh_link);
        // QH element pointer -> terminate.
        ctx.mem.write_u32(qh_addr as u64 + 4, LINK_PTR_TERMINATE);

        // Should return (bounded traversal); without a cycle guard this would spin forever.
        process_frame(&mut ctx, flbaseadd, 0);

        // Cycle detection should flag a host system error / USB error interrupt.
        assert_ne!(usbsts & USBSTS_USBERRINT, 0);
        assert_ne!(usbsts & USBSTS_HSE, 0);
    }

    #[test]
    fn uhci_frame_list_pointer_add_overflow_sets_hse_without_dma() {
        // `process_frame` takes the (already-masked) FLBASEADD register value, but it is a
        // guest-controlled pointer. Ensure we never allow 32-bit arithmetic to wrap and alias low
        // memory.
        let mut mem = PanicMem;
        let mut hub = RootHub::new();
        let mut usbsts = 0u16;
        let mut usbint_causes = 0u16;
        let mut toggles = DataToggles::default();
        let mut ctx = ScheduleContext {
            mem: &mut mem,
            hub: &mut hub,
            usbsts: &mut usbsts,
            usbint_causes: &mut usbint_causes,
            toggles: &mut toggles,
        };

        // Force an overflow in `flbaseadd + frame_index*4`.
        process_frame(&mut ctx, 0xffff_fffc, 1);

        assert_ne!(usbsts & USBSTS_USBERRINT, 0);
        assert_ne!(usbsts & USBSTS_HSE, 0);
    }

    #[test]
    fn data_toggles_start_at_data0_and_flip_per_endpoint_direction() {
        let mut toggles = DataToggles::default();
        // Every endpoint/direction starts at DATA0.
        assert!(!toggles.expected(5, 1, true));
        assert!(!toggles.expected(5, 1, false));

        toggles.flip(5, 1, true);
        assert!(toggles.expected(5, 1, true));
        // The opposite direction and other devices are independent.
        assert!(!toggles.expected(5, 1, false));
        assert!(!toggles.expected(6, 1, true));

        toggles.flip(5, 1, true);
        assert!(!toggles.expected(5, 1, true));
    }

    #[test]
    fn data_toggles_resync_on_set_configuration_and_clear_halt() {
        let mut toggles = DataToggles::default();
        toggles.flip(5, 1, true);
        toggles.flip(5, 2, false);
        toggles.flip(6, 1, true);

        // CLEAR_FEATURE(ENDPOINT_HALT) for EP1 IN resets only that endpoint.
        let clear_halt = SetupPacket {
            bm_request_type: 0x02, // HostToDevice | Standard | Endpoint
            b_request: 1,
            w_value: 0,
            w_index: 0x81,
            w_length: 0,
        };
        apply_setup_toggle_resync(&mut toggles, 5, &clear_halt);
        assert!(!toggles.expected(5, 1, true));
        assert!(toggles.expected(5, 2, false));

        // SET_CONFIGURATION resets every endpoint of the device, not others.
        let set_config = SetupPacket {
            bm_request_type: 0x00, // HostToDevice | Standard | Device
            b_request: 9,
            w_value: 1,
            w_index: 0,
            w_length: 0,
        };
        apply_setup_toggle_resync(&mut toggles, 5, &set_config);
        assert!(!toggles.expected(5, 2, false));
        assert!(toggles.expected(6, 1, true));
    }

    #[test]
    fn data_toggles_snapshot_roundtrip_ignores_invalid_records() {
        let mut toggles = DataToggles::default();
        toggles.flip(5, 1, true);
        toggles.set(5, 2, false, true);

        let bytes = toggles.snapshot_bytes();
        let mut restored = DataToggles::default();
        restored.load_snapshot_bytes(&bytes);
        assert!(restored.expected(5, 1, true));
        assert!(restored.expected(5, 2, false));
        assert!(!restored.expected(5, 1, false));

        // Corrupted records (address > 127, endpoint 0) are dropped.
        restored.load_snapshot_bytes(&[200, 1, 1, 1, 5, 0, 1, 1]);
        assert!(!restored.expected(5, 1, true));
    }
}

fn process_qh<M: MemoryBus + ?Sized>(
    ctx: &mut ScheduleContext<'_, M>,
    qh_addr: u32,
) -> LinkPointer {
    let horiz = LinkPointer(ctx.mem.read_u32(qh_addr as u64));
    let mut elem = LinkPointer(ctx.mem.read_u32(u64::from(qh_addr) + 4));

    let mut visited = VisitedSet::new(MAX_QH_ELEMENT_STEPS);
    let mut budget_exhausted = true;
    for _ in 0..MAX_QH_ELEMENT_STEPS {
        if elem.terminated() || elem.is_qh() {
            budget_exhausted = false;
            break;
        }

        let td_addr = elem.addr();
        if td_addr == 0 {
            // Treat null element pointers as terminated to avoid walking uninitialized schedules.
            budget_exhausted = false;
            break;
        }
        if visited.insert(td_addr) {
            *ctx.usbsts |= USBSTS_USBERRINT | USBSTS_HSE;
            budget_exhausted = false;
            break;
        }

        match process_single_td(ctx, td_addr) {
            TdProgress::NoProgress => {
                budget_exhausted = false;
                break;
            }
            TdProgress::Advanced { next_link, stop } => {
                ctx.mem.write_u32(u64::from(qh_addr) + 4, next_link);
                elem = LinkPointer(next_link);
                if stop {
                    budget_exhausted = false;
                    break;
                }
            }
            TdProgress::Nak => {
                budget_exhausted = false;
                break;
            }
        }
    }
    if budget_exhausted && !elem.terminated() && !elem.is_qh() && elem.addr() != 0 {
        *ctx.usbsts |= USBSTS_USBERRINT | USBSTS_HSE;
    }

    horiz
}

fn process_td_chain<M: MemoryBus + ?Sized>(
    ctx: &mut ScheduleContext<'_, M>,
    mut td_addr: u32,
) -> LinkPointer {
    // The stop/skip path has its own loop bound, so this chain can touch up to
    // `2 * MAX_TD_CHAIN_STEPS` TDs in the worst case.
    let mut visited = VisitedSet::new(MAX_TD_CHAIN_STEPS.saturating_mul(2));
    let mut steps = 0usize;

    loop {
        if td_addr == 0 {
            // Treat null pointers as terminated.
            return LinkPointer(LINK_PTR_TERMINATE);
        }
        if steps >= MAX_TD_CHAIN_STEPS {
            *ctx.usbsts |= USBSTS_USBERRINT | USBSTS_HSE;
            return LinkPointer(LINK_PTR_TERMINATE);
        }
        steps += 1;
        if visited.insert(td_addr) {
            *ctx.usbsts |= USBSTS_USBERRINT | USBSTS_HSE;
            return LinkPointer(LINK_PTR_TERMINATE);
        }

        let link = LinkPointer(ctx.mem.read_u32(td_addr as u64));
        match process_single_td(ctx, td_addr) {
            TdProgress::NoProgress => return link,
            TdProgress::Nak => return link,
            TdProgress::Advanced { stop, .. } => {
                if stop {
                    // Stop further TD processing within this chain for the current frame, but still
                    // continue walking the schedule at the first non-TD link (QH/terminate).
                    let mut skip = link;
                    let mut skip_steps = 0usize;
                    while !skip.terminated() && !skip.is_qh() {
                        let addr = skip.addr();
                        if addr == 0 {
                            return LinkPointer(LINK_PTR_TERMINATE);
                        }
                        if skip_steps >= MAX_TD_CHAIN_STEPS {
                            *ctx.usbsts |= USBSTS_USBERRINT | USBSTS_HSE;
                            return LinkPointer(LINK_PTR_TERMINATE);
                        }
                        skip_steps += 1;
                        if visited.insert(addr) {
                            *ctx.usbsts |= USBSTS_USBERRINT | USBSTS_HSE;
                            return LinkPointer(LINK_PTR_TERMINATE);
                        }
                        skip = LinkPointer(ctx.mem.read_u32(addr as u64));
                    }
                    return skip;
                }

                if link.terminated() || link.is_qh() {
                    return link;
                }
                td_addr = link.addr();
            }
        }
    }
}

#[derive(Debug)]
enum TdProgress {
    NoProgress,
    Advanced { next_link: u32, stop: bool },
    Nak,
}

fn process_single_td<M: MemoryBus + ?Sized>(
    ctx: &mut ScheduleContext<'_, M>,
    td_addr: u32,
) -> TdProgress {
    let next_link = ctx.mem.read_u32(td_addr as u64);

    let mut status = ctx.mem.read_u32(u64::from(td_addr) + 4);
    let token = ctx.mem.read_u32(u64::from(td_addr) + 8);
    let buffer = ctx.mem.read_u32(u64::from(td_addr) + 12);

    if status & TD_STATUS_ACTIVE == 0 {
        return TdProgress::NoProgress;
    }

    status &=
        !(TD_STATUS_STALLED | TD_STATUS_DATA_BUFFER_ERROR | TD_STATUS_NAK | TD_STATUS_CRC_TIMEOUT);

    let pid = (token & 0xff) as u8;
    let dev_addr = ((token >> 8) & 0x7f) as u8;
    let endpoint = ((token >> 15) & 0x0f) as u8;
    // UHCI TD token bit 19: data toggle (0 = DATA0, 1 = DATA1). For OUT it is
    // the PID the host sends; for IN it is the PID the host expects.
    let data_toggle = (token >> 19) & 1 != 0;

    let max_len_field = ((token >> 21) & 0x7ff) as u16;
    let max_len = if max_len_field == 0x7ff {
        0usize
    } else {
        max_len_field as usize + 1
    };

    let Some(mut dev) = ctx.hub.device_mut_for_address(dev_addr) else {
        status |= TD_STATUS_CRC_TIMEOUT;
        complete_td(&mut *ctx.mem, &mut *ctx.usbsts, td_addr, status, 0, true);
        if status & TD_CTRL_IOC != 0 {
            *ctx.usbsts |= USBSTS_USBINT;
            *ctx.usbint_causes |= USBINT_CAUSE_IOC;
        }
        return TdProgress::Advanced {
            next_link,
            stop: true,
        };
    };

    match pid {
        PID_SETUP => {
            if max_len != 8 {
                status |= TD_STATUS_DATA_BUFFER_ERROR;
                complete_td(&mut *ctx.mem, &mut *ctx.usbsts, td_addr, status, 0, true);
                if status & TD_CTRL_IOC != 0 {
                    *ctx.usbsts |= USBSTS_USBINT;
                    *ctx.usbint_causes |= USBINT_CAUSE_IOC;
                }
                return TdProgress::Advanced {
                    next_link,
                    stop: true,
                };
            }
            let mut bytes = [0u8; 8];
            ctx.mem.read_physical(buffer as u64, &mut bytes);
            let setup = SetupPacket::from_bytes(bytes);
            match dev.handle_setup(setup) {
                UsbOutResult::Ack => {
                    apply_setup_toggle_resync(ctx.toggles, dev_addr, &setup);
                    complete_td(&mut *ctx.mem, &mut *ctx.usbsts, td_addr, status, 8, false);
                    if status & TD_CTRL_IOC != 0 {
                        *ctx.usbsts |= USBSTS_USBINT;
                        *ctx.usbint_causes |= USBINT_CAUSE_IOC;
                    }
                    TdProgress::Advanced {
                        next_link,
                        stop: false,
                    }
                }
                UsbOutResult::Nak => {
                    status |= TD_STATUS_NAK;
                    ctx.mem
                        .write_u32(u64::from(td_addr) + 4, status | TD_STATUS_ACTIVE);
                    TdProgress::Nak
                }
                UsbOutResult::Stall => {
                    status |= TD_STATUS_STALLED;
                    complete_td(&mut *ctx.mem, &mut *ctx.usbsts, td_addr, status, 0, true);
                    if status & TD_CTRL_IOC != 0 {
                        *ctx.usbsts |= USBSTS_USBINT;
                        *ctx.usbint_causes |= USBINT_CAUSE_IOC;
                    }
                    TdProgress::Advanced {
                        next_link,
                        stop: true,
                    }
                }
                UsbOutResult::Timeout => {
                    status |= TD_STATUS_CRC_TIMEOUT;
                    complete_td(&mut *ctx.mem, &mut *ctx.usbsts, td_addr, status, 0, true);
                    if status & TD_CTRL_IOC != 0 {
                        *ctx.usbsts |= USBSTS_USBINT;
                        *ctx.usbint_causes |= USBINT_CAUSE_IOC;
                    }
                    TdProgress::Advanced {
                        next_link,
                        stop: true,
                    }
                }
            }
        }
        PID_OUT => {
            // Duplicate suppression (USB 2.0 section 8.6): an OUT packet whose
            // toggle does not match the endpoint's expected toggle is a
            // retransmission of a packet the device already accepted (its ACK
            // was lost). ACK it again and complete the TD, but do not deliver
            // the payload a second time and do not flip the toggle.
            if endpoint != 0 && data_toggle != ctx.toggles.expected(dev_addr, endpoint, false) {
                complete_td(
                    &mut *ctx.mem,
                    &mut *ctx.usbsts,
                    td_addr,
                    status,
                    max_len,
                    false,
                );
                if status & TD_CTRL_IOC != 0 {
                    *ctx.usbsts |= USBSTS_USBINT;
                    *ctx.usbint_causes |= USBINT_CAUSE_IOC;
                }
                return TdProgress::Advanced {
                    next_link,
                    stop: false,
                };
            }
            let mut out_data = vec![0u8; max_len];
            if max_len != 0 {
                ctx.mem.read_physical(buffer as u64, &mut out_data);
            }
            match dev.handle_out(endpoint, &out_data) {
                UsbOutResult::Ack => {
                    if endpoint != 0 {
                        ctx.toggles.flip(dev_addr, endpoint, false);
                    }
                    complete_td(
                        &mut *ctx.mem,
                        &mut *ctx.usbsts,
                        td_addr,
                        status,
                        out_data.len(),
                        false,
                    );
                    if status & TD_CTRL_IOC != 0 {
                        *ctx.usbsts |= USBSTS_USBINT;
                        *ctx.usbint_causes |= USBINT_CAUSE_IOC;
                    }
                    TdProgress::Advanced {
                        next_link,
                        stop: false,
                    }
                }
                UsbOutResult::Nak => {
                    status |= TD_STATUS_NAK;
                    ctx.mem
                        .write_u32(u64::from(td_addr) + 4, status | TD_STATUS_ACTIVE);
                    TdProgress::Nak
                }
                UsbOutResult::Stall => {
                    status |= TD_STATUS_STALLED;
                    complete_td(&mut *ctx.mem, &mut *ctx.usbsts, td_addr, status, 0, true);
                    if status & TD_CTRL_IOC != 0 {
                        *ctx.usbsts |= USBSTS_USBINT;
                        *ctx.usbint_causes |= USBINT_CAUSE_IOC;
                    }
                    TdProgress::Advanced {
                        next_link,
                        stop: true,
                    }
                }
                UsbOutResult::Timeout => {
                    status |= TD_STATUS_CRC_TIMEOUT;
                    complete_td(&mut *ctx.mem, &mut *ctx.usbsts, td_addr, status, 0, true);
                    if status & TD_CTRL_IOC != 0 {
                        *ctx.usbsts |= USBSTS_USBINT;
                        *ctx.usbint_causes |= USBINT_CAUSE_IOC;
                    }
                    TdProgress::Advanced {
                        next_link,
                        stop: true,
                    }
                }
            }
        }
        PID_IN => match dev.handle_in(endpoint, max_len) {
            UsbInResult::Data(mut data) => {
                // Toggle mismatch on IN: the device sent the toggle it had
                // pending, but the host expected the other one, i.e. this is
                // the retransmission of a packet the host already received
                // (its ACK was lost). The host ACKs and discards it; ACKing
                // flips the device toggle back into sync with the host's
                // expectation, so the next packet uses the TD's toggle value.
                // Complete the TD as a zero-length (short) packet without
                // writing the duplicate payload to guest memory. NAK/STALL
                // below are unaffected: no data packet was exchanged, so the
                // toggle must not move.
                if endpoint != 0
                    && data_toggle != ctx.toggles.expected(dev_addr, endpoint, true)
                {
                    ctx.toggles.set(dev_addr, endpoint, true, data_toggle);
                    complete_td(&mut *ctx.mem, &mut *ctx.usbsts, td_addr, status, 0, false);
                    if status & TD_CTRL_IOC != 0 {
                        *ctx.usbsts |= USBSTS_USBINT;
                        *ctx.usbint_causes |= USBINT_CAUSE_IOC;
                    }
                    let stop = status & TD_CTRL_SPD != 0;
                    if stop {
                        *ctx.usbsts |= USBSTS_USBINT;
                        *ctx.usbint_causes |= USBINT_CAUSE_SHORT_PACKET;
                    }
                    return TdProgress::Advanced { next_link, stop };
                }
                if endpoint != 0 {
                    ctx.toggles.flip(dev_addr, endpoint, true);
                }
                if data.len() > max_len {
                    data.truncate(max_len);
                }
                if !data.is_empty() {
                    ctx.mem.write_physical(buffer as u64, &data);
                }
                let short = data.len() < max_len;
                complete_td(
                    &mut *ctx.mem,
                    &mut *ctx.usbsts,
                    td_addr,
                    status,
                    data.len(),
                    false,
                );
                if status & TD_CTRL_IOC != 0 {
                    *ctx.usbsts |= USBSTS_USBINT;
                    *ctx.usbint_causes |= USBINT_CAUSE_IOC;
                }
                let stop = short && status & TD_CTRL_SPD != 0;
                if stop {
                    *ctx.usbsts |= USBSTS_USBINT;
                    *ctx.usbint_causes |= USBINT_CAUSE_SHORT_PACKET;
                }
                TdProgress::Advanced { next_link, stop }
            }
            UsbInResult::Nak => {
                status |= TD_STATUS_NAK;
                ctx.mem
                    .write_u32(u64::from(td_addr) + 4, status | TD_STATUS_ACTIVE);
                TdProgress::Nak
            }
            UsbInResult::Stall => {
                status |= TD_STATUS_STALLED;
                complete_td(&mut *ctx.mem, &mut *ctx.usbsts, td_addr, status, 0, true);
                if status & TD_CTRL_IOC != 0 {
                    *ctx.usbsts |= USBSTS_USBINT;
                    *ctx.usbint_causes |= USBINT_CAUSE_IOC;
                }
                TdProgress::Advanced {
                    next_link,
                    stop: true,
                }
            }
            UsbInResult::Timeout => {
                status |= TD_STATUS_CRC_TIMEOUT;
                complete_td(&mut *ctx.mem, &mut *ctx.usbsts, td_addr, status, 0, true);
                if status & TD_CTRL_IOC != 0 {
                    *ctx.usbsts |= USBSTS_USBINT;
                    *ctx.usbint_causes |= USBINT_CAUSE_IOC;
                }
                TdProgress::Advanced {
                    next_link,
                    stop: true,
                }
            }
        },
        _ => {
            status |= TD_STATUS_STALLED;
            complete_td(&mut *ctx.mem, &mut *ctx.usbsts, td_addr, status, 0, true);
            if status & TD_CTRL_IOC != 0 {
                *ctx.usbsts |= USBSTS_USBINT;
                *ctx.usbint_causes |= USBINT_CAUSE_IOC;
            }
            TdProgress::Advanced {
                next_link,
                stop: true,
            }
        }
    }
}

/// Reset data toggles at the USB resynchronisation points that are visible
/// as EP0 SETUP packets (USB 2.0 sections 8.5/8.6, 9.4.1/9.4.5/9.4.7).
///
/// The request takes effect at the status stage, but the guest cannot use
/// the affected endpoints before that completes, so applying the reset when
/// the SETUP is ACKed is not guest-observable.
fn apply_setup_toggle_resync(toggles: &mut DataToggles, dev_addr: u8, setup: &SetupPacket) {
    const RECIPIENT_DEVICE: u8 = 0;
    const RECIPIENT_INTERFACE: u8 = 1;
    const RECIPIENT_ENDPOINT: u8 = 2;
    const REQUEST_CLEAR_FEATURE: u8 = 1;
    const REQUEST_SET_CONFIGURATION: u8 = 9;
    const REQUEST_SET_INTERFACE: u8 = 11;
    const FEATURE_ENDPOINT_HALT: u16 = 0;

    let recipient = setup.bm_request_type & 0x1f;
    match (recipient, setup.b_request) {
        (RECIPIENT_DEVICE, REQUEST_SET_CONFIGURATION)
        | (RECIPIENT_INTERFACE, REQUEST_SET_INTERFACE) => {
            toggles.reset_device(dev_addr);
        }
        (RECIPIENT_ENDPOINT, REQUEST_CLEAR_FEATURE) if setup.w_value == FEATURE_ENDPOINT_HALT => {
            let endpoint = (setup.w_index & 0x0f) as u8;
            let is_in = setup.w_index & 0x80 != 0;
            if endpoint != 0 {
                toggles.reset_endpoint(dev_addr, endpoint, is_in);
            }
        }
        _ => {}
    }
}

fn complete_td<M: MemoryBus + ?Sized>(
    mem: &mut M,
    usbsts: &mut u16,
    td_addr: u32,
    mut status: u32,
    actual_len: usize,
    error: bool,
) {
    status &= !TD_STATUS_ACTIVE;
    let al = if actual_len == 0 {
        0x7ffu32
    } else {
        (actual_len as u32).saturating_sub(1) & 0x7ff
    };
    status = (status & !0x7ff) | al;
    mem.write_u32(u64::from(td_addr) + 4, status);

    if error {
        *usbsts |= USBSTS_USBERRINT;
    }
}
