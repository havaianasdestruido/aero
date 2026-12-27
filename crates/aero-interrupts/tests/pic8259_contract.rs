//! Contract tests for the canonical PIC8259 model in `aero-interrupts`.
//!
//! The core model previously had a single unit test here; most behavioral
//! coverage lived in the `aero-devices` port wrapper, which re-exports this
//! type. These tests pin the behavior at the canonical layer so the wrapper
//! tests can eventually shrink to wiring-only checks. They complement (not
//! duplicate) the wrapper tests: power-on state, OCW2 set-priority, specific
//! EOI + OCW3 ISR readback, cascade priority vs. master lines, auto-EOI,
//! edge- vs. level-triggered retriggering, and re-initialization.

use aero_interrupts::pic8259::{DualPic8259, MASTER_CMD, MASTER_DATA, SLAVE_CMD, SLAVE_DATA};

/// Legacy PC init: master base 0x20, slave base 0x28, cascade on IRQ2.
fn init_with(pic: &mut DualPic8259, icw1: u8, icw4: u8) {
    pic.port_write_u8(MASTER_CMD, icw1);
    pic.port_write_u8(MASTER_DATA, 0x20);
    pic.port_write_u8(MASTER_DATA, 0x04);
    pic.port_write_u8(MASTER_DATA, icw4);

    pic.port_write_u8(SLAVE_CMD, icw1);
    pic.port_write_u8(SLAVE_DATA, 0x28);
    pic.port_write_u8(SLAVE_DATA, 0x02);
    pic.port_write_u8(SLAVE_DATA, icw4);
}

fn init_legacy_pc(pic: &mut DualPic8259) {
    init_with(pic, 0x11, 0x01);
}

#[test]
fn power_on_is_fully_masked_and_unknown_ports_float_high() {
    let mut pic = DualPic8259::new();
    assert_eq!(pic.vector_bases(), (0, 0));
    assert_eq!(pic.port_read_u8(MASTER_DATA), 0xff);
    assert_eq!(pic.port_read_u8(SLAVE_DATA), 0xff);

    pic.raise_irq(0);
    pic.raise_irq(9);
    assert_eq!(pic.get_pending_vector(), None);

    assert_eq!(pic.port_read_u8(0x22), 0xff);
    pic.port_write_u8(0x22, 0x00);
    assert_eq!(pic.get_pending_vector(), None);
}

#[test]
fn icw2_vector_base_is_aligned_down_to_eight() {
    let mut pic = DualPic8259::new();
    pic.port_write_u8(MASTER_CMD, 0x11);
    pic.port_write_u8(MASTER_DATA, 0x23);
    pic.port_write_u8(MASTER_DATA, 0x04);
    pic.port_write_u8(MASTER_DATA, 0x01);
    pic.port_write_u8(SLAVE_CMD, 0x11);
    pic.port_write_u8(SLAVE_DATA, 0x2b);
    pic.port_write_u8(SLAVE_DATA, 0x02);
    pic.port_write_u8(SLAVE_DATA, 0x01);

    assert_eq!(pic.vector_bases(), (0x20, 0x28));
    pic.raise_irq(0);
    assert_eq!(pic.get_pending_vector(), Some(0x20));
}

#[test]
fn specific_eoi_clears_only_the_named_isr_bit() {
    let mut pic = DualPic8259::new();
    init_legacy_pc(&mut pic);

    pic.raise_irq(3);
    assert_eq!(pic.acknowledge(0x23), Some(3));
    // IRQ1 outranks the in-service IRQ3, so it is still deliverable.
    pic.raise_irq(1);
    assert_eq!(pic.get_pending_vector(), Some(0x21));
    assert_eq!(pic.acknowledge(0x21), Some(1));

    // OCW3: read ISR instead of IRR.
    pic.port_write_u8(MASTER_CMD, 0x0b);
    assert_eq!(pic.port_read_u8(MASTER_CMD), 0b1010);

    // Specific EOI for IRQ1 leaves IRQ3 in service.
    pic.port_write_u8(MASTER_CMD, 0x61);
    assert_eq!(pic.port_read_u8(MASTER_CMD), 0b1000);

    pic.port_write_u8(MASTER_CMD, 0x0a);
    assert_eq!(pic.port_read_u8(MASTER_CMD), 0x00);

    pic.port_write_u8(MASTER_CMD, 0x20);
    pic.port_write_u8(MASTER_CMD, 0x0b);
    assert_eq!(pic.port_read_u8(MASTER_CMD), 0x00);
}

#[test]
fn cascade_line_priority_sits_between_irq1_and_irq3() {
    let mut pic = DualPic8259::new();
    init_legacy_pc(&mut pic);
    pic.raise_irq(3);
    pic.raise_irq(8);
    assert_eq!(pic.get_pending_vector(), Some(0x28));
    assert_eq!(pic.acknowledge(0x28), Some(8));
    pic.port_write_u8(SLAVE_CMD, 0x20);
    pic.port_write_u8(MASTER_CMD, 0x20);
    assert_eq!(pic.get_pending_vector(), Some(0x23));

    let mut pic = DualPic8259::new();
    init_legacy_pc(&mut pic);
    pic.raise_irq(8);
    pic.raise_irq(1);
    assert_eq!(pic.get_pending_vector(), Some(0x21));
}

#[test]
fn slave_imr_masks_and_reads_back() {
    let mut pic = DualPic8259::new();
    init_legacy_pc(&mut pic);

    pic.port_write_u8(SLAVE_DATA, 0x02);
    assert_eq!(pic.port_read_u8(SLAVE_DATA), 0x02);
    pic.raise_irq(9);
    assert_eq!(pic.get_pending_vector(), None);

    pic.port_write_u8(SLAVE_DATA, 0x00);
    assert_eq!(pic.get_pending_vector(), Some(0x29));
}

#[test]
fn auto_eoi_needs_no_eoi_to_deliver_the_next_irq() {
    let mut pic = DualPic8259::new();
    // ICW4 bit 1: automatic EOI.
    init_with(&mut pic, 0x11, 0x03);

    pic.raise_irq(0);
    assert_eq!(pic.acknowledge(0x20), Some(0));
    pic.port_write_u8(MASTER_CMD, 0x0b);
    assert_eq!(pic.port_read_u8(MASTER_CMD), 0x00);

    pic.lower_irq(0);
    pic.raise_irq(0);
    assert_eq!(pic.get_pending_vector(), Some(0x20));
}

#[test]
fn edge_triggered_held_line_does_not_retrigger() {
    let mut pic = DualPic8259::new();
    init_legacy_pc(&mut pic);

    pic.raise_irq(1);
    assert_eq!(pic.acknowledge(0x21), Some(1));
    pic.port_write_u8(MASTER_CMD, 0x20);
    assert_eq!(pic.get_pending_vector(), None);

    pic.lower_irq(1);
    pic.raise_irq(1);
    assert_eq!(pic.get_pending_vector(), Some(0x21));
}

#[test]
fn level_triggered_line_reasserts_after_eoi_until_lowered() {
    let mut pic = DualPic8259::new();
    // ICW1 bit 3 (LTIM): level-triggered.
    init_with(&mut pic, 0x19, 0x01);

    pic.raise_irq(1);
    assert_eq!(pic.acknowledge(0x21), Some(1));
    pic.port_write_u8(MASTER_CMD, 0x20);
    assert_eq!(pic.get_pending_vector(), Some(0x21));

    pic.lower_irq(1);
    assert_eq!(pic.get_pending_vector(), None);
}

#[test]
fn ocw2_set_priority_rotates_the_order_without_eoi() {
    let mut pic = DualPic8259::new();
    init_legacy_pc(&mut pic);

    // OCW2 rotate / set-priority: IRQ2 becomes lowest, so the order is
    // 3,4,5,6,7,0,1,2 and IRQ3 now beats IRQ0.
    pic.port_write_u8(MASTER_CMD, 0xc2);
    pic.raise_irq(0);
    pic.raise_irq(3);
    assert_eq!(pic.get_pending_vector(), Some(0x23));
}

#[test]
fn acknowledge_of_unrequested_or_unknown_vectors_consumes_nothing() {
    let mut pic = DualPic8259::new();
    init_legacy_pc(&mut pic);

    assert_eq!(pic.acknowledge(0x30), None);
    assert_eq!(pic.acknowledge(0x27), None); // spurious IRQ7
    assert_eq!(pic.acknowledge(0x28), None); // slave IRQ8 never requested

    pic.port_write_u8(MASTER_CMD, 0x0b);
    assert_eq!(pic.port_read_u8(MASTER_CMD), 0x00);
    pic.port_write_u8(SLAVE_CMD, 0x0b);
    assert_eq!(pic.port_read_u8(SLAVE_CMD), 0x00);

    pic.raise_irq(16);
    pic.raise_irq(0xff);
    pic.lower_irq(16);
    assert_eq!(pic.get_pending_vector(), None);
}

#[test]
fn reinitialization_clears_pending_in_service_and_masks() {
    let mut pic = DualPic8259::new();
    init_legacy_pc(&mut pic);
    pic.raise_irq(0);
    assert_eq!(pic.acknowledge(0x20), Some(0));
    pic.raise_irq(1);
    pic.port_write_u8(MASTER_DATA, 0x02);

    // A fresh ICW1 sequence resets ISR/IRR/line levels and clears the IMR.
    init_legacy_pc(&mut pic);
    assert_eq!(pic.get_pending_vector(), None);
    assert_eq!(pic.port_read_u8(MASTER_DATA), 0x00);
    pic.port_write_u8(MASTER_CMD, 0x0b);
    assert_eq!(pic.port_read_u8(MASTER_CMD), 0x00);

    // The still-held IRQ0 line counts as a fresh edge after re-init.
    pic.raise_irq(0);
    assert_eq!(pic.get_pending_vector(), Some(0x20));
}
