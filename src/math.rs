//! Numerical primitives for log-space Bayesian marginal likelihood evaluation.

use std::f64::consts::PI;

/// Lanczos coefficients for `g = 7`, `n = 9`.
const LANCZOS_G: f64 = 7.0;
const LANCZOS_P: [f64; 9] = [
    0.999_999_999_999_809_9,
    676.520_368_121_885_1,
    -1_259.139_216_722_402_8,
    771.323_428_777_653_1,
    -176.615_029_162_140_6,
    12.507_343_278_686_905,
    -0.138_571_095_265_720_12,
    9.984_369_578_019_572e-6,
    1.505_632_735_149_311_6e-7,
];

/// Natural logarithm of the Gamma function `ln(Gamma(x))` for `x > 0`.
///
/// Uses the Lanczos approximation (`g = 7`, 9 terms) with reflection for `x < 0.5`.
#[inline]
pub fn lgamma(x: f64) -> f64 {
    if x == 1.0 || x == 2.0 {
        return 0.0;
    }
    if x < 0.5 {
        return PI.ln() - (PI * x).sin().abs().ln() - lgamma(1.0 - x);
    }
    let z = x - 1.0;
    let mut sum = LANCZOS_P[0];
    for (i, &coef) in LANCZOS_P.iter().enumerate().skip(1) {
        sum += coef / (z + i as f64);
    }
    let t = z + LANCZOS_G + 0.5;
    0.5 * (2.0 * PI).ln() + (z + 0.5) * t.ln() - t + sum.ln()
}

/// Numerically stable `ln(exp(a) + exp(b))`.
#[inline]
pub fn log_sum_exp(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
    hi + (lo - hi).exp().ln_1p()
}

/// Converts a probability threshold `p in [0, 1]` to log-odds `ln(p / (1 - p))`.
#[inline]
pub fn logit(p: f64) -> f64 {
    if p <= 0.0 {
        f64::NEG_INFINITY
    } else if p == 0.5 {
        0.0
    } else if p >= 1.0 {
        f64::INFINITY
    } else {
        (p / (1.0 - p)).ln()
    }
}

/// Computes the Dirichlet Process (CRP) partition prior normalizing constant
/// `ln(Gamma(alpha + n) / Gamma(alpha)) = sum_{k=0}^{n-1} ln(alpha + k)` safely across
/// extreme `log_alpha` values without overflow, underflow, or cancellation.
pub fn log_crp_norm(n: usize, log_alpha: f64) -> f64 {
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return log_alpha;
    }
    let nf = n as f64;
    if log_alpha <= -40.0 {
        return log_alpha + lgamma(nf);
    }
    if log_alpha >= 700.0 {
        return nf * log_alpha;
    }
    let alpha = log_alpha.exp();
    if alpha >= 1e4 * nf {
        let s1 = 0.5 * nf * (nf - 1.0);
        let s2 = nf * (nf - 1.0) * (2.0 * nf - 1.0) / 6.0;
        let s3 = s1 * s1;
        let inv = 1.0 / alpha;
        return nf * log_alpha + s1 * inv - 0.5 * s2 * inv * inv + (s3 / 3.0) * inv * inv * inv;
    }
    log_alpha + lgamma(alpha + nf) - lgamma(alpha + 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lgamma_matches_known_values() {
        assert_eq!(lgamma(1.0), 0.0);
        assert_eq!(lgamma(2.0), 0.0);
        assert!((lgamma(5.0) - 24.0_f64.ln()).abs() < 1e-13);
        assert!((lgamma(0.5) - 0.5 * PI.ln()).abs() < 1e-13);
        assert!((lgamma(0.25) - 3.625_609_908_221_908_f64.ln()).abs() < 1e-12);
        // Stirling check at large argument: ln(Gamma(1000.5)) ≈ 5909.698916...
        let expected_large = {
            // Compute exact sum ln(0.5) + sum_{k=0}^{999} ln(0.5 + k) + lgamma(0.5)
            let mut acc = lgamma(0.5);
            for k in 0..1000 {
                acc += (0.5 + k as f64).ln();
            }
            acc
        };
        assert!((lgamma(1000.5) - expected_large).abs() / expected_large < 1e-13);
    }

    #[test]
    fn log_sum_exp_handles_extremes() {
        assert!((log_sum_exp(0.0, 0.0) - 2.0_f64.ln()).abs() < 1e-15);
        assert!((log_sum_exp(1000.0, 1000.0) - (1000.0 + 2.0_f64.ln())).abs() < 1e-12);
        assert!((log_sum_exp(-1000.0, -1000.0) - (-1000.0 + 2.0_f64.ln())).abs() < 1e-12);
        assert_eq!(log_sum_exp(f64::NEG_INFINITY, 3.5), 3.5);
        assert_eq!(log_sum_exp(3.5, f64::NEG_INFINITY), 3.5);
    }

    #[test]
    fn logit_special_values() {
        assert_eq!(logit(0.0), f64::NEG_INFINITY);
        assert_eq!(logit(0.5), 0.0);
        assert_eq!(logit(1.0), f64::INFINITY);
        assert!((logit(0.8) - 4.0_f64.ln()).abs() < 1e-15);
    }

    #[test]
    fn log_crp_norm_matches_direct_sum_and_extremes() {
        assert_eq!(log_crp_norm(0, 0.0), 0.0);
        assert_eq!(log_crp_norm(1, -3.5), -3.5);
        for &n in &[2usize, 10, 100] {
            for &la in &[-15.0_f64, -2.0, 0.0, 3.0, 20.0, 40.0] {
                let alpha = la.exp();
                let direct: f64 = (0..n).map(|k| (alpha + k as f64).ln()).sum();
                let approx = log_crp_norm(n, la);
                assert!(
                    (approx - direct).abs() < 1e-10,
                    "n={n}, la={la}: approx={approx}, direct={direct}"
                );
            }
        }
        let ext_lo = log_crp_norm(4, -5000.0);
        assert!(ext_lo.is_finite());
        assert!((ext_lo - (-5000.0 + lgamma(4.0))).abs() < 1e-12);
        let ext_hi = log_crp_norm(4, 5000.0);
        assert!(ext_hi.is_finite());
        assert!((ext_hi - 20000.0).abs() < 1e-12);
    }
}
