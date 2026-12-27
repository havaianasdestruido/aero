use aero_interrupts::pic8259::{DualPic8259, MASTER_CMD, MASTER_DATA, SLAVE_CMD, SLAVE_DATA};
use aero_io_snapshot::io::state::{IoSnapshot, SnapshotResult, SnapshotVersion};

/// Thin wrapper around [`DualPic8259`] that preserves the historical
/// `aero_platform::interrupts::Pic8259` API used by the platform interrupt
/// router and its tests.
#[derive(Debug, Clone)]
pub struct Pic8259 {
    inner: DualPic8259,
}

impl Pic8259 {
    pub fn new(master_base: u8, slave_base: u8) -> Self {
        let mut pic = Self {
            inner: DualPic8259::new(),
        };
        pic.set_offsets(master_base, slave_base);
        pic
    }

    pub fn set_offsets(&mut self, master_base: u8, slave_base: u8) {
        // Standard legacy PC PIC initialization sequence:
        // - ICW1: init, expect ICW4.
        // - ICW2: vector base.
        // - ICW3: master has slave on IRQ2, slave identity is 2.
        // - ICW4: 8086/88 mode.
        self.inner.port_write_u8(MASTER_CMD, 0x11);
        self.inner.port_write_u8(MASTER_DATA, master_base);
        self.inner.port_write_u8(MASTER_DATA, 0x04);
        self.inner.port_write_u8(MASTER_DATA, 0x01);

        self.inner.port_write_u8(SLAVE_CMD, 0x11);
        self.inner.port_write_u8(SLAVE_DATA, slave_base);
        self.inner.port_write_u8(SLAVE_DATA, 0x02);
        self.inner.port_write_u8(SLAVE_DATA, 0x01);
    }

    /// Current vector bases, read from the canonical model so guest ICW2
    /// reprogramming through the I/O ports is reflected immediately.
    pub fn offsets(&self) -> (u8, u8) {
        self.inner.vector_bases()
    }

    pub fn set_masked(&mut self, irq: u8, masked: bool) {
        let (port, bit) = match irq {
            0..=7 => (MASTER_DATA, 1u8 << irq),
            8..=15 => (SLAVE_DATA, 1u8 << (irq - 8)),
            _ => return,
        };

        let mut imr = self.inner.port_read_u8(port);
        if masked {
            imr |= bit;
        } else {
            imr &= !bit;
        }
        self.inner.port_write_u8(port, imr);
    }

    pub fn raise_irq(&mut self, irq: u8) {
        self.inner.raise_irq(irq);
    }

    pub fn lower_irq(&mut self, irq: u8) {
        self.inner.lower_irq(irq);
    }

    pub fn get_pending_vector(&self) -> Option<u8> {
        self.inner.get_pending_vector()
    }

    pub fn acknowledge(&mut self, vector: u8) {
        let _ = self.inner.acknowledge(vector);
    }

    pub fn eoi(&mut self, vector: u8) {
        let Some(irq) = self.vector_to_irq(vector) else {
            return;
        };

        if irq < 8 {
            self.inner.port_write_u8(MASTER_CMD, 0x60 | (irq & 0x07));
        } else {
            self.inner
                .port_write_u8(SLAVE_CMD, 0x60 | ((irq - 8) & 0x07));
            // Slave IRQs are cascaded through master IRQ2.
            self.inner.port_write_u8(MASTER_CMD, 0x60 | 0x02);
        }
    }

    pub fn vector_to_irq(&self, vector: u8) -> Option<u8> {
        let (master_base, slave_base) = self.inner.vector_bases();

        // Wrapping subtraction keeps bases near the top of the vector
        // space (e.g. 0xF8, whose range wraps past 0xFF) working: a plain
        // `vector < base + 8` comparison matches nothing there and would
        // turn eoi() into a no-op.
        let master_offset = vector.wrapping_sub(master_base);
        if master_offset < 8 {
            return Some(master_offset);
        }
        let slave_offset = vector.wrapping_sub(slave_base);
        if slave_offset < 8 {
            return Some(8 + slave_offset);
        }

        None
    }

    pub fn port_read_u8(&self, port: u16) -> u8 {
        self.inner.port_read_u8(port)
    }

    pub fn port_write_u8(&mut self, port: u16, value: u8) {
        self.inner.port_write_u8(port, value);
    }
}

impl IoSnapshot for Pic8259 {
    const DEVICE_ID: [u8; 4] = *b"PIC9";
    const DEVICE_VERSION: SnapshotVersion = SnapshotVersion::new(1, 0);

    fn save_state(&self) -> Vec<u8> {
        self.inner.save_state()
    }

    fn load_state(&mut self, bytes: &[u8]) -> SnapshotResult<()> {
        self.inner.load_state(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vector_to_irq_wraps_at_top_of_vector_space() {
        let pic = Pic8259::new(0xF8, 0x28);
        assert_eq!(pic.vector_to_irq(0xF8), Some(0));
        assert_eq!(pic.vector_to_irq(0xFF), Some(7));
        assert_eq!(pic.vector_to_irq(0x28), Some(8));
        assert_eq!(pic.vector_to_irq(0x2F), Some(15));
        assert_eq!(pic.vector_to_irq(0x30), None);
        assert_eq!(pic.vector_to_irq(0x20), None);
    }

    #[test]
    fn eoi_uses_guest_reprogrammed_bases() {
        let mut pic = Pic8259::new(0x20, 0x28);
        // Guest remaps the master to 0xF8 through the I/O ports (ICW1-4).
        pic.port_write_u8(MASTER_CMD, 0x11);
        pic.port_write_u8(MASTER_DATA, 0xF8);
        pic.port_write_u8(MASTER_DATA, 0x04);
        pic.port_write_u8(MASTER_DATA, 0x01);
        assert_eq!(pic.offsets(), (0xF8, 0x28));

        pic.raise_irq(0);
        assert_eq!(pic.get_pending_vector(), Some(0xF8));
        pic.acknowledge(0xF8);
        // IRQ1 is lower priority: blocked while IRQ0 is in service...
        pic.raise_irq(1);
        assert_eq!(pic.get_pending_vector(), None);
        // ...until EOI for the remapped vector clears the ISR bit.
        pic.eoi(0xF8);
        assert_eq!(pic.get_pending_vector(), Some(0xF9));
    }
}
