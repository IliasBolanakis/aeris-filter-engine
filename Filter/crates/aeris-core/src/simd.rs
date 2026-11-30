//! SIMD-accelerated 64-bit `POPCNT`, `PDEP`, `PEXT`, rank/select, and 2D Morton
//! (Z-order) interleaving primitives with portable scalar fallbacks.
//!
//! This module is the **only** module in `aeris-core` permitted to contain
//! `unsafe` code. Every `unsafe` block is guarded by compile-time target feature
//! checks or runtime CPU feature detection (`is_x86_feature_detected!`) and has
//! a bit-exact portable scalar fallback verified by unit tests.

use aeris_types::{MortonInterleaver, ScalarMortonInterleaver};

/// Counts the number of set (`1`) bits in `x` using a portable scalar implementation.
///
/// # Complexity
/// `O(1)` time and `O(1)` space.
#[inline]
pub const fn popcnt64_scalar(x: u64) -> u32 {
    x.count_ones()
}

/// Counts the number of set (`1`) bits in `x`.
///
/// Uses the x86-64 `POPCNT` instruction when supported by the host CPU,
/// falling back transparently to [`popcnt64_scalar`] on all other targets.
///
/// # Complexity
/// `O(1)` time and `O(1)` space.
#[inline]
pub fn popcnt64(x: u64) -> u32 {
    #[cfg(all(target_arch = "x86_64", target_feature = "popcnt"))]
    {
        // SAFETY: Compile-time `target_feature = "popcnt"` guarantees CPU support.
        unsafe { popcnt64_x86(x) }
    }
    #[cfg(all(target_arch = "x86_64", not(target_feature = "popcnt")))]
    {
        if std::arch::is_x86_feature_detected!("popcnt") {
            // SAFETY: Runtime feature detection verified that this x86_64 CPU
            // supports the `popcnt` instruction set extension.
            return unsafe { popcnt64_x86(x) };
        }
        popcnt64_scalar(x)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        popcnt64_scalar(x)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "popcnt")]
#[inline]
unsafe fn popcnt64_x86(x: u64) -> u32 {
    // SAFETY: Caller has verified `popcnt` support via `is_x86_feature_detected!`.
    // `_popcnt64` is a pure register-to-register instruction returning a count in `0..=64`.
    core::arch::x86_64::_popcnt64(x as i64) as u32
}

/// Deposits contiguous low bits of `src` into bit positions where `mask` has `1`s,
/// using a portable scalar loop (exact semantics of x86 BMI2 `PDEP`).
///
/// # Postconditions
/// - The `k`-th set bit (0-based from LSB) of `mask` receives bit `k` of `src`.
/// - All bit positions where `mask` is `0` are strictly `0` in the result.
///
/// # Complexity
/// `O(popcnt(mask))` worst-case iterations (`<= 64`), `O(1)` space.
#[inline]
pub const fn pdep_u64_scalar(mut src: u64, mut mask: u64) -> u64 {
    let mut result = 0u64;
    while mask != 0 && src != 0 {
        let lowest_bit = mask.isolate_lowest_one();
        if (src & 1) != 0 {
            result |= lowest_bit;
        }
        mask &= mask - 1;
        src >>= 1;
    }
    result
}

/// Parallel Bits Deposit (`PDEP`): deposits contiguous low bits of `src` into
/// bit positions selected by set bits in `mask`.
///
/// Uses the x86-64 BMI2 `_pdep_u64` instruction when supported by the host CPU,
/// falling back transparently to [`pdep_u64_scalar`] on non-BMI2 CPUs or
/// non-x86 architectures.
///
/// # Complexity
/// `O(1)` time (single instruction on BMI2 CPUs), `O(1)` space.
#[inline]
pub fn pdep_u64(src: u64, mask: u64) -> u64 {
    #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
    {
        // SAFETY: Compile-time `target_feature = "bmi2"` guarantees CPU support.
        unsafe { pdep_u64_bmi2(src, mask) }
    }
    #[cfg(all(target_arch = "x86_64", not(target_feature = "bmi2")))]
    {
        if std::arch::is_x86_feature_detected!("bmi2") {
            // SAFETY: Runtime feature detection verified that this x86_64 CPU
            // supports the `bmi2` instruction set extension.
            return unsafe { pdep_u64_bmi2(src, mask) };
        }
        pdep_u64_scalar(src, mask)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        pdep_u64_scalar(src, mask)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2")]
#[inline]
unsafe fn pdep_u64_bmi2(src: u64, mask: u64) -> u64 {
    // SAFETY: Caller has verified `bmi2` support via `is_x86_feature_detected!`.
    // `_pdep_u64` is a pure register-to-register instruction with no memory accesses.
    core::arch::x86_64::_pdep_u64(src, mask)
}

/// Returns the 0-based bit index (`0..64`) of the `rank`-th (0-based) set bit
/// in `bitmap`, or `64` if `bitmap` contains at most `rank` set bits, using
/// only portable scalar operations.
///
/// # Complexity
/// `O(1)` space, at most 64 loop iterations.
#[inline]
pub const fn select64_scalar(bitmap: u64, rank: u32) -> u32 {
    if rank >= 64 {
        return 64;
    }
    pdep_u64_scalar(1u64 << rank, bitmap).trailing_zeros()
}

/// Returns the 0-based bit index (`0..64`) of the `rank`-th (0-based) set bit
/// in `bitmap`, or `64` if `bitmap` contains at most `rank` set bits.
///
/// Implemented via `pdep_u64(1u64 << rank, bitmap).trailing_zeros()` for `O(1)`
/// selection on BMI2 CPUs with automatic scalar fallback.
///
/// # Postconditions
/// - Returns `i < 64` iff `(bitmap >> i) & 1 == 1` and `rank64(bitmap, i) == rank + 1`.
/// - Returns `64` iff `popcnt64(bitmap) <= rank` (including when `rank >= 64`).
///
/// # Complexity
/// `O(1)` time on BMI2 CPUs, `O(1)` space.
#[inline]
pub fn select64(bitmap: u64, rank: u32) -> u32 {
    if rank >= 64 {
        return 64;
    }
    pdep_u64(1u64 << rank, bitmap).trailing_zeros()
}

/// Counts the number of set bits in `bitmap` within inclusive bit positions `0..=pos`.
///
/// If `pos >= 63`, all 64 bits of `bitmap` are counted.
///
/// # Complexity
/// `O(1)` time and `O(1)` space.
#[inline]
pub fn rank64(bitmap: u64, pos: u32) -> u32 {
    let clamped = if pos > 63 { 63 } else { pos };
    let mask = u64::MAX >> (63 - clamped);
    popcnt64(bitmap & mask)
}

/// Counts the number of set bits in `bitmap` within half-open bit positions `0..pos`
/// (strictly below `pos`).
///
/// Returns `0` when `pos == 0` and `popcnt64(bitmap)` when `pos >= 64`.
///
/// # Complexity
/// `O(1)` time and `O(1)` space.
#[inline]
pub fn rank64_exclusive(bitmap: u64, pos: u32) -> u32 {
    if pos == 0 {
        return 0;
    }
    if pos >= 64 {
        return popcnt64(bitmap);
    }
    let mask = (1u64 << pos) - 1;
    popcnt64(bitmap & mask)
}

/// Extracts bits from `src` at bit positions where `mask` has `1`s and packs them
/// contiguously into the low bits of the result using a portable scalar loop
/// (exact semantics of x86 BMI2 `PEXT`).
///
/// # Postconditions
/// - Bit `k` (0-based from LSB) of the result receives the bit of `src` at the
///   position of the `k`-th set bit of `mask`.
/// - All bit positions `>= popcnt(mask)` in the result are strictly `0`.
///
/// # Complexity
/// `O(popcnt(mask))` worst-case iterations (`<= 64`), `O(1)` space.
#[inline]
pub const fn pext_u64_scalar(src: u64, mut mask: u64) -> u64 {
    let mut result = 0u64;
    let mut out_bit = 1u64;
    while (src & mask) != 0 {
        let lowest_bit = mask.isolate_lowest_one();
        if (src & lowest_bit) != 0 {
            result |= out_bit;
        }
        mask &= mask - 1;
        out_bit <<= 1;
    }
    result
}

/// Parallel Bits Extract (`PEXT`): extracts bits from `src` at bit positions
/// selected by set bits in `mask` and packs them contiguously into the low bits
/// of the result.
///
/// Uses the x86-64 BMI2 `_pext_u64` instruction when supported by the host CPU,
/// falling back transparently to [`pext_u64_scalar`] on non-BMI2 CPUs or
/// non-x86 architectures.
///
/// # Complexity
/// `O(1)` time (single instruction on BMI2 CPUs), `O(1)` space.
#[inline]
pub fn pext_u64(src: u64, mask: u64) -> u64 {
    #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
    {
        // SAFETY: Compile-time `target_feature = "bmi2"` guarantees CPU support.
        unsafe { pext_u64_bmi2(src, mask) }
    }
    #[cfg(all(target_arch = "x86_64", not(target_feature = "bmi2")))]
    {
        if std::arch::is_x86_feature_detected!("bmi2") {
            // SAFETY: Runtime feature detection verified that this x86_64 CPU
            // supports the `bmi2` instruction set extension.
            return unsafe { pext_u64_bmi2(src, mask) };
        }
        pext_u64_scalar(src, mask)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        pext_u64_scalar(src, mask)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2")]
#[inline]
unsafe fn pext_u64_bmi2(src: u64, mask: u64) -> u64 {
    // SAFETY: Caller has verified `bmi2` support via compile-time `target_feature`
    // or runtime `is_x86_feature_detected!("bmi2")`. `_pext_u64` is a pure
    // register-to-register instruction with no memory accesses.
    core::arch::x86_64::_pext_u64(src, mask)
}

/// 64-bit mask selecting all even bit positions (`0, 2, 4, ..., 62`) for 2D Morton
/// (Z-order) `x`-coordinate interleaving and deinterleaving.
pub const MORTON_EVEN_MASK: u64 = 0x5555_5555_5555_5555;

/// 64-bit mask selecting all odd bit positions (`1, 3, 5, ..., 63`) for 2D Morton
/// (Z-order) `y`-coordinate interleaving and deinterleaving.
pub const MORTON_ODD_MASK: u64 = 0xAAAA_AAAA_AAAA_AAAA;

/// Interleaves 32-bit `(x, y)` coordinates into a 64-bit 2D Morton (Z-order) code
/// using the portable `const fn` scalar implementation from
/// [`ScalarMortonInterleaver::interleave_const`].
///
/// # Postconditions
/// - Bit `i` (`0..32`) of `x` is placed at even bit position `2 * i`.
/// - Bit `i` (`0..32`) of `y` is placed at odd bit position `2 * i + 1`.
///
/// # Complexity
/// `O(1)` time and `O(1)` space, zero heap allocation.
#[inline]
#[must_use]
pub const fn morton2d_interleave_scalar(x: u32, y: u32) -> u64 {
    ScalarMortonInterleaver::interleave_const(x, y)
}

/// Interleaves 32-bit `(x, y)` coordinates into a 64-bit 2D Morton (Z-order) code
/// where `x` occupies even bits (`0, 2, ..., 62`) and `y` occupies odd bits
/// (`1, 3, ..., 63`).
///
/// Uses two x86-64 BMI2 `_pdep_u64` instructions behind a single feature check
/// when BMI2 is available, falling back transparently to
/// [`morton2d_interleave_scalar`] on non-BMI2 CPUs or non-x86 architectures.
///
/// # Complexity
/// `O(1)` time (two `PDEP` instructions + OR on BMI2 CPUs), `O(1)` space,
/// zero heap allocation.
#[inline]
#[must_use]
pub fn morton2d_interleave(x: u32, y: u32) -> u64 {
    #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
    {
        // SAFETY: Compile-time `target_feature = "bmi2"` guarantees CPU support.
        unsafe { morton2d_interleave_bmi2(x, y) }
    }
    #[cfg(all(target_arch = "x86_64", not(target_feature = "bmi2")))]
    {
        if std::arch::is_x86_feature_detected!("bmi2") {
            // SAFETY: Runtime feature detection verified that this x86_64 CPU
            // supports the `bmi2` instruction set extension.
            return unsafe { morton2d_interleave_bmi2(x, y) };
        }
        morton2d_interleave_scalar(x, y)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        morton2d_interleave_scalar(x, y)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2")]
#[inline]
unsafe fn morton2d_interleave_bmi2(x: u32, y: u32) -> u64 {
    // SAFETY: Caller has verified `bmi2` support via compile-time `target_feature`
    // or runtime `is_x86_feature_detected!("bmi2")`. Both `_pdep_u64` calls are
    // pure register-to-register instructions with no memory accesses.
    core::arch::x86_64::_pdep_u64(u64::from(x), MORTON_EVEN_MASK)
        | core::arch::x86_64::_pdep_u64(u64::from(y), MORTON_ODD_MASK)
}

/// Deinterleaves a 64-bit 2D Morton (Z-order) code back into `(x, y)` coordinates
/// using the portable `const fn` scalar implementation from
/// [`ScalarMortonInterleaver::deinterleave_const`].
///
/// # Postconditions
/// - Returns `(x, y)` such that `morton2d_interleave_scalar(x, y) == z`.
///
/// # Complexity
/// `O(1)` time and `O(1)` space, zero heap allocation.
#[inline]
#[must_use]
pub const fn morton2d_deinterleave_scalar(z: u64) -> (u32, u32) {
    ScalarMortonInterleaver::deinterleave_const(z)
}

/// Deinterleaves a 64-bit 2D Morton (Z-order) code back into `(x, y)` coordinates,
/// extracting even bits into `x` and odd bits into `y`.
///
/// Uses two x86-64 BMI2 `_pext_u64` instructions behind a single feature check
/// when BMI2 is available, falling back transparently to
/// [`morton2d_deinterleave_scalar`] on non-BMI2 CPUs or non-x86 architectures.
///
/// # Postconditions
/// - Returns `(x, y)` such that `morton2d_interleave(x, y) == z`.
///
/// # Complexity
/// `O(1)` time (two `PEXT` instructions on BMI2 CPUs), `O(1)` space,
/// zero heap allocation.
#[inline]
#[must_use]
pub fn morton2d_deinterleave(z: u64) -> (u32, u32) {
    #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
    {
        // SAFETY: Compile-time `target_feature = "bmi2"` guarantees CPU support.
        unsafe { morton2d_deinterleave_bmi2(z) }
    }
    #[cfg(all(target_arch = "x86_64", not(target_feature = "bmi2")))]
    {
        if std::arch::is_x86_feature_detected!("bmi2") {
            // SAFETY: Runtime feature detection verified that this x86_64 CPU
            // supports the `bmi2` instruction set extension.
            return unsafe { morton2d_deinterleave_bmi2(z) };
        }
        morton2d_deinterleave_scalar(z)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        morton2d_deinterleave_scalar(z)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2")]
#[inline]
unsafe fn morton2d_deinterleave_bmi2(z: u64) -> (u32, u32) {
    // SAFETY: Caller has verified `bmi2` support via compile-time `target_feature`
    // or runtime `is_x86_feature_detected!("bmi2")`. Both `_pext_u64` calls are
    // pure register-to-register instructions with no memory accesses.
    let x = core::arch::x86_64::_pext_u64(z, MORTON_EVEN_MASK) as u32;
    let y = core::arch::x86_64::_pext_u64(z, MORTON_ODD_MASK) as u32;
    (x, y)
}

/// Zero-sized hardware-accelerated 2D Morton (Z-order) interleaver implementing
/// [`MortonInterleaver`].
///
/// Dispatches to x86-64 BMI2 `PDEP`/`PEXT` instructions via
/// [`morton2d_interleave`] and [`morton2d_deinterleave`], falling back
/// transparently to [`ScalarMortonInterleaver`] when BMI2 is unavailable.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct SimdMortonInterleaver;

impl MortonInterleaver for SimdMortonInterleaver {
    #[inline]
    fn interleave(x: u32, y: u32) -> u64 {
        morton2d_interleave(x, y)
    }

    #[inline]
    fn deinterleave(z: u64) -> (u32, u32) {
        morton2d_deinterleave(z)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::RngCore;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn popcnt_matches_scalar_on_edges_and_random() {
        let edges = [
            0u64,
            1,
            2,
            u64::MAX,
            u64::MAX - 1,
            1u64 << 63,
            0xAAAA_AAAA_AAAA_AAAA,
            0x5555_5555_5555_5555,
            0x0F0F_0F0F_0F0F_0F0F,
            0x8000_0000_0000_0001,
        ];
        for x in edges {
            assert_eq!(popcnt64(x), popcnt64_scalar(x), "mismatch for {x:#x}");
        }
        for bit in 0..64 {
            let x = 1u64 << bit;
            assert_eq!(popcnt64(x), 1);
            assert_eq!(popcnt64(!x), 63);
        }

        let mut rng = ChaCha8Rng::seed_from_u64(0x51ED_0001);
        for _ in 0..10_000 {
            let x = rng.next_u64();
            assert_eq!(popcnt64(x), popcnt64_scalar(x));
        }
    }

    #[test]
    fn pdep_matches_scalar_on_edges_and_random() {
        let edges = [
            0u64,
            1,
            0xFF,
            1u64 << 63,
            u64::MAX,
            u64::MAX - 1,
            0xAAAA_AAAA_AAAA_AAAA,
            0x5555_5555_5555_5555,
            0x00FF_00FF_00FF_00FF,
        ];
        for &src in &edges {
            for &mask in &edges {
                assert_eq!(
                    pdep_u64(src, mask),
                    pdep_u64_scalar(src, mask),
                    "pdep mismatch for src={src:#x}, mask={mask:#x}"
                );
            }
        }

        let mut rng = ChaCha8Rng::seed_from_u64(0x51ED_0002);
        for _ in 0..10_000 {
            let src = rng.next_u64();
            let mask = rng.next_u64();
            assert_eq!(pdep_u64(src, mask), pdep_u64_scalar(src, mask));
        }
    }

    #[test]
    fn select_and_rank_invariants_hold() {
        // Empty bitmap
        for r in [0, 1, 63, 64, 100] {
            assert_eq!(select64(0, r), 64);
            assert_eq!(select64_scalar(0, r), 64);
        }
        for p in [0, 1, 31, 63, 64, 100] {
            assert_eq!(rank64(0, p), 0);
            assert_eq!(rank64_exclusive(0, p), 0);
        }

        // Full bitmap
        for r in 0..64 {
            assert_eq!(select64(u64::MAX, r), r);
            assert_eq!(select64_scalar(u64::MAX, r), r);
            assert_eq!(rank64(u64::MAX, r), r + 1);
            assert_eq!(rank64_exclusive(u64::MAX, r), r);
        }
        assert_eq!(select64(u64::MAX, 64), 64);
        assert_eq!(rank64(u64::MAX, 64), 64);
        assert_eq!(rank64_exclusive(u64::MAX, 64), 64);

        // Single-bit bitmaps
        for bit in 0..64u32 {
            let bm = 1u64 << bit;
            assert_eq!(select64(bm, 0), bit);
            assert_eq!(select64(bm, 1), 64);
            for p in 0..64u32 {
                assert_eq!(rank64(bm, p), u32::from(p >= bit));
                assert_eq!(rank64_exclusive(bm, p), u32::from(p > bit));
            }
        }

        // Random bitmaps: verify rank/select round-trip and SIMD == scalar
        let mut rng = ChaCha8Rng::seed_from_u64(0x51ED_0003);
        for _ in 0..2_000 {
            let bm = rng.next_u64();
            let total = popcnt64(bm);
            for r in 0..=total.min(64) {
                let idx = select64(bm, r);
                assert_eq!(idx, select64_scalar(bm, r));
                if r < total {
                    assert!(idx < 64);
                    assert_ne!(bm & (1u64 << idx), 0);
                    assert_eq!(rank64(bm, idx), r + 1);
                    assert_eq!(rank64_exclusive(bm, idx), r);
                } else {
                    assert_eq!(idx, 64);
                }
            }
        }
    }

    #[test]
    fn pext_matches_scalar_on_edges_and_random() {
        let edges = [
            0u64,
            1,
            0xFF,
            1u64 << 63,
            u64::MAX,
            u64::MAX - 1,
            0xAAAA_AAAA_AAAA_AAAA,
            0x5555_5555_5555_5555,
            0x00FF_00FF_00FF_00FF,
            0x8000_0000_0000_0001,
        ];
        for &src in &edges {
            for &mask in &edges {
                let got = pext_u64(src, mask);
                let expected = pext_u64_scalar(src, mask);
                assert_eq!(
                    got, expected,
                    "pext mismatch for src={src:#x}, mask={mask:#x}"
                );

                let bits = popcnt64(mask);
                let low_mask = if bits == 64 {
                    u64::MAX
                } else {
                    (1u64 << bits) - 1
                };
                assert_eq!(
                    pext_u64(pdep_u64(src, mask), mask),
                    src & low_mask,
                    "pext(pdep(src, mask), mask) identity failed for src={src:#x}, mask={mask:#x}"
                );
            }
        }

        assert_eq!(pext_u64(u64::MAX, 0), 0);
        assert_eq!(
            pext_u64(0x0123_4567_89AB_CDEF, u64::MAX),
            0x0123_4567_89AB_CDEF
        );
        assert_eq!(
            pext_u64(MORTON_EVEN_MASK, MORTON_EVEN_MASK),
            u64::from(u32::MAX)
        );
        assert_eq!(pext_u64(MORTON_ODD_MASK, MORTON_EVEN_MASK), 0);
        assert_eq!(
            pext_u64(MORTON_ODD_MASK, MORTON_ODD_MASK),
            u64::from(u32::MAX)
        );

        let mut rng = ChaCha8Rng::seed_from_u64(0x51ED_0004);
        for _ in 0..10_000 {
            let src = rng.next_u64();
            let mask = rng.next_u64();
            assert_eq!(pext_u64(src, mask), pext_u64_scalar(src, mask));

            let bits = popcnt64(mask);
            let low_mask = if bits == 64 {
                u64::MAX
            } else {
                (1u64 << bits) - 1
            };
            assert_eq!(pext_u64(pdep_u64(src, mask), mask), src & low_mask);
        }
    }

    #[test]
    fn morton2d_simd_matches_scalar_and_round_trips() {
        assert_eq!(std::mem::size_of::<SimdMortonInterleaver>(), 0);
        let _interleaver = SimdMortonInterleaver;

        let check_pair = |x: u32, y: u32| {
            let z = morton2d_interleave(x, y);
            let z_scalar = morton2d_interleave_scalar(x, y);
            assert_eq!(z, z_scalar, "interleave mismatch for ({x:#x}, {y:#x})");
            assert_eq!(SimdMortonInterleaver::interleave(x, y), z);
            assert_eq!(ScalarMortonInterleaver::interleave(x, y), z);

            let dec = morton2d_deinterleave(z);
            let dec_scalar = morton2d_deinterleave_scalar(z);
            assert_eq!(dec, dec_scalar, "deinterleave mismatch for z={z:#x}");
            assert_eq!(dec, (x, y), "round-trip mismatch for ({x:#x}, {y:#x})");
            assert_eq!(SimdMortonInterleaver::deinterleave(z), (x, y));
            assert_eq!(ScalarMortonInterleaver::deinterleave(z), (x, y));
        };

        assert_eq!(morton2d_interleave(0, 0), 0);
        assert_eq!(morton2d_interleave(u32::MAX, 0), MORTON_EVEN_MASK);
        assert_eq!(morton2d_interleave(0, u32::MAX), MORTON_ODD_MASK);
        assert_eq!(morton2d_interleave(u32::MAX, u32::MAX), u64::MAX);

        let boundary_and_seam_pairs = [
            (0u32, 0u32),
            (u32::MAX, 0),
            (0, u32::MAX),
            (u32::MAX, u32::MAX),
            (1, 0),
            (0, 1),
            (1, 1),
            (0x7FFF_FFFF, 0x7FFF_FFFF),
            (0x8000_0000, 0x7FFF_FFFF),
            (0x7FFF_FFFF, 0x8000_0000),
            (0x8000_0000, 0x8000_0000),
            (0x0000_FFFF, 0x0001_0000),
            (0x0001_0000, 0x0000_FFFF),
            (0x5555_5555, 0xAAAA_AAAA),
            (0xAAAA_AAAA, 0x5555_5555),
        ];
        for (x, y) in boundary_and_seam_pairs {
            check_pair(x, y);
        }

        for bit in 0..32u32 {
            let p = 1u32 << bit;
            assert_eq!(morton2d_interleave(p, 0), 1u64 << (2 * bit));
            assert_eq!(morton2d_interleave(0, p), 1u64 << (2 * bit + 1));
            check_pair(p, 0);
            check_pair(0, p);
            check_pair(p, p);
            check_pair(p.wrapping_sub(1), p);
            check_pair(p, p.wrapping_sub(1));
        }

        let mut rng = ChaCha8Rng::seed_from_u64(0x51ED_0005);
        for _ in 0..10_000 {
            let x = rng.next_u32();
            let y = rng.next_u32();
            check_pair(x, y);
        }
    }
}
