//! Contract tests for `aero-types` (previously zero tests in this crate).
//!
//! These pin the semantics the Tier-1 JIT relies on: width truncation /
//! sign-extension, GPR encoding, flag bit positions, `FlagSet` algebra and
//! x86 condition-code evaluation.

use aero_types::{Cond, Flag, FlagSet, Gpr, Width};

#[test]
fn width_bits_bytes_and_mask_agree() {
    let cases = [
        (Width::W8, 8, 1, 0xff),
        (Width::W16, 16, 2, 0xffff),
        (Width::W32, 32, 4, 0xffff_ffff),
        (Width::W64, 64, 8, u64::MAX),
    ];
    for (width, bits, bytes, mask) in cases {
        assert_eq!(width.bits(), bits);
        assert_eq!(width.bytes(), bytes);
        assert_eq!(width.mask(), mask);
        assert_eq!(width.mask().count_ones(), bits);
    }
}

#[test]
fn width_truncate_drops_high_bits_only() {
    assert_eq!(Width::W8.truncate(0x1ab), 0xab);
    assert_eq!(Width::W16.truncate(0x1234_5678), 0x5678);
    assert_eq!(Width::W32.truncate(0xdead_beef_cafe_f00d), 0xcafe_f00d);
    assert_eq!(Width::W64.truncate(u64::MAX), u64::MAX);
    assert_eq!(Width::W8.truncate(0), 0);
}

#[test]
fn width_sign_extend_extends_from_the_sign_bit() {
    assert_eq!(Width::W8.sign_extend(0x7f), 0x7f);
    assert_eq!(Width::W16.sign_extend(0x7fff), 0x7fff);
    assert_eq!(Width::W32.sign_extend(0x7fff_ffff), 0x7fff_ffff);
    assert_eq!(Width::W8.sign_extend(0x80), 0xffff_ffff_ffff_ff80);
    assert_eq!(Width::W8.sign_extend(0xff), u64::MAX);
    assert_eq!(Width::W16.sign_extend(0x8000), 0xffff_ffff_ffff_8000);
    assert_eq!(Width::W32.sign_extend(0x8000_0000), 0xffff_ffff_8000_0000);
    assert_eq!(
        Width::W64.sign_extend(0x8000_0000_0000_0000),
        0x8000_0000_0000_0000
    );
    let v = (-12345i64) as u64;
    assert_eq!(Width::W32.sign_extend(Width::W32.truncate(v)), v);
}

#[test]
fn width_display_names() {
    assert_eq!(Width::W8.to_string(), "i8");
    assert_eq!(Width::W16.to_string(), "i16");
    assert_eq!(Width::W32.to_string(), "i32");
    assert_eq!(Width::W64.to_string(), "i64");
}

#[test]
fn gpr_encoding_round_trips_and_rejects_out_of_range() {
    let all = [
        Gpr::Rax,
        Gpr::Rcx,
        Gpr::Rdx,
        Gpr::Rbx,
        Gpr::Rsp,
        Gpr::Rbp,
        Gpr::Rsi,
        Gpr::Rdi,
        Gpr::R8,
        Gpr::R9,
        Gpr::R10,
        Gpr::R11,
        Gpr::R12,
        Gpr::R13,
        Gpr::R14,
        Gpr::R15,
    ];
    for (i, gpr) in all.iter().enumerate() {
        assert_eq!(gpr.as_u8(), i as u8);
        assert_eq!(Gpr::from_u4(i as u8), Some(*gpr));
    }
    assert_eq!(Gpr::Rsp.as_u8(), 4);
    assert_eq!(Gpr::Rbp.as_u8(), 5);
    assert_eq!(Gpr::from_u4(16), None);
    assert_eq!(Gpr::from_u4(0xff), None);
    assert_eq!(Gpr::Rax.to_string(), "rax");
    assert_eq!(Gpr::R15.to_string(), "r15");
}

#[test]
fn flag_rflags_bits_match_x86_layout() {
    assert_eq!(Flag::Cf.rflags_bit(), 0);
    assert_eq!(Flag::Pf.rflags_bit(), 2);
    assert_eq!(Flag::Af.rflags_bit(), 4);
    assert_eq!(Flag::Zf.rflags_bit(), 6);
    assert_eq!(Flag::Sf.rflags_bit(), 7);
    assert_eq!(Flag::Of.rflags_bit(), 11);
    assert_eq!(Flag::Cf.to_string(), "CF");
    assert_eq!(Flag::Of.to_string(), "OF");
}

#[test]
fn flag_set_algebra() {
    assert!(FlagSet::EMPTY.is_empty());
    assert!(!FlagSet::CF.is_empty());
    assert_eq!(FlagSet::default(), FlagSet::EMPTY);

    let cf_zf = FlagSet::CF.union(FlagSet::ZF);
    assert!(cf_zf.contains(FlagSet::CF));
    assert!(cf_zf.contains(cf_zf));
    assert!(cf_zf.contains(FlagSet::EMPTY));
    assert!(!cf_zf.contains(FlagSet::SF));
    assert!(!FlagSet::CF.contains(cf_zf));

    assert_eq!(
        cf_zf.intersect(FlagSet::ZF.union(FlagSet::SF)),
        FlagSet::ZF
    );
    assert_eq!(cf_zf.without(FlagSet::CF), FlagSet::ZF);
    assert_eq!(cf_zf.without(cf_zf), FlagSet::EMPTY);
    assert_eq!(cf_zf.without(FlagSet::SF), cf_zf);

    for single in [
        FlagSet::CF,
        FlagSet::PF,
        FlagSet::AF,
        FlagSet::ZF,
        FlagSet::SF,
        FlagSet::OF,
    ] {
        assert!(FlagSet::ALU.contains(single));
    }
    assert_eq!(FlagSet::ALU.iter().count(), 6);
}

#[test]
fn flag_set_iteration_order_and_display() {
    let set = FlagSet::OF.union(FlagSet::CF).union(FlagSet::ZF);
    let flags: Vec<Flag> = set.iter().collect();
    assert_eq!(flags, vec![Flag::Cf, Flag::Zf, Flag::Of]);
    assert_eq!(set.to_string(), "CF|ZF|OF");
    assert_eq!(FlagSet::EMPTY.to_string(), "∅");
    assert_eq!(FlagSet::EMPTY.iter().count(), 0);
}

#[test]
fn cond_from_cc_decodes_all_sixteen_and_masks_high_bits() {
    let all = [
        Cond::O,
        Cond::No,
        Cond::B,
        Cond::Ae,
        Cond::E,
        Cond::Ne,
        Cond::Be,
        Cond::A,
        Cond::S,
        Cond::Ns,
        Cond::P,
        Cond::Np,
        Cond::L,
        Cond::Ge,
        Cond::Le,
        Cond::G,
    ];
    for (cc, cond) in all.iter().enumerate() {
        assert_eq!(Cond::from_cc(cc as u8), Some(*cond));
        // Only the low nibble is the condition code; high bits are opcode.
        assert_eq!(Cond::from_cc(0xf0 | cc as u8), Some(*cond));
    }
    assert_eq!(Cond::E.to_string(), "e");
    assert_eq!(Cond::Ge.to_string(), "ge");
}

#[test]
fn cond_eval_complementary_pairs_are_exact_negations() {
    let pairs = [
        (Cond::O, Cond::No),
        (Cond::B, Cond::Ae),
        (Cond::E, Cond::Ne),
        (Cond::Be, Cond::A),
        (Cond::S, Cond::Ns),
        (Cond::P, Cond::Np),
        (Cond::L, Cond::Ge),
        (Cond::Le, Cond::G),
    ];
    for bits in 0u8..32 {
        let (cf, pf, zf, sf, of) = (
            bits & 1 != 0,
            bits & 2 != 0,
            bits & 4 != 0,
            bits & 8 != 0,
            bits & 16 != 0,
        );
        for (cond, negated) in pairs {
            assert_eq!(
                cond.eval(cf, pf, zf, sf, of),
                !negated.eval(cf, pf, zf, sf, of),
                "{cond:?} vs {negated:?} at flags {bits:05b}"
            );
        }
    }
}

#[test]
fn cond_eval_signed_and_unsigned_boundaries() {
    assert!(Cond::Be.eval(true, false, false, false, false));
    assert!(Cond::Be.eval(false, false, true, false, false));
    assert!(!Cond::A.eval(false, false, true, false, false));
    assert!(Cond::A.eval(false, false, false, true, true));
    // Signed: L is SF != OF (overflow flips the naive sign test).
    assert!(Cond::L.eval(false, false, false, true, false));
    assert!(Cond::L.eval(false, false, false, false, true));
    assert!(!Cond::L.eval(false, false, false, true, true));
    assert!(Cond::G.eval(false, false, false, true, true));
    assert!(!Cond::G.eval(false, false, true, true, true));
}

#[test]
fn cond_uses_flags_covers_exactly_the_flags_eval_reads() {
    // (flag, singleton set, index into [cf, pf, zf, sf, of])
    let flags = [
        (Flag::Cf, FlagSet::CF, 0usize),
        (Flag::Pf, FlagSet::PF, 1),
        (Flag::Zf, FlagSet::ZF, 2),
        (Flag::Sf, FlagSet::SF, 3),
        (Flag::Of, FlagSet::OF, 4),
    ];
    let conds = [
        Cond::O,
        Cond::No,
        Cond::B,
        Cond::Ae,
        Cond::E,
        Cond::Ne,
        Cond::Be,
        Cond::A,
        Cond::S,
        Cond::Ns,
        Cond::P,
        Cond::Np,
        Cond::L,
        Cond::Ge,
        Cond::Le,
        Cond::G,
    ];
    for cond in conds {
        // AF is never read by any condition code.
        assert!(!cond.uses_flags().contains(FlagSet::AF), "{cond:?}");
        for bits in 0u8..32 {
            let mut f = [
                bits & 1 != 0,
                bits & 2 != 0,
                bits & 4 != 0,
                bits & 8 != 0,
                bits & 16 != 0,
            ];
            let base = cond.eval(f[0], f[1], f[2], f[3], f[4]);
            for (flag, singleton, idx) in flags {
                if cond.uses_flags().contains(singleton) {
                    continue;
                }
                f[idx] = !f[idx];
                assert_eq!(
                    cond.eval(f[0], f[1], f[2], f[3], f[4]),
                    base,
                    "{cond:?} must not read {flag:?}"
                );
                f[idx] = !f[idx];
            }
        }
    }
    assert_eq!(Cond::Be.uses_flags(), FlagSet::CF.union(FlagSet::ZF));
    assert_eq!(
        Cond::Le.uses_flags(),
        FlagSet::ZF.union(FlagSet::SF).union(FlagSet::OF)
    );
}
