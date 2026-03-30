//! Gamma function and regularized incomplete gamma function.
//!
//! Provides [`ln_gamma`] (Lanczos approximation) and [`gamma_p`]
//! (regularized lower incomplete gamma), which are needed to compute
//! chi-square p-values without external numerical crates.

use crate::error::Error;

/// Lanczos coefficients for g = 7, n = 9.
///
/// These give ~15 significant digits of accuracy for `ln_gamma`.
const LANCZOS_G: f64 = 7.0;

#[allow(clippy::excessive_precision)]
const LANCZOS_COEFFICIENTS: [f64; 9] = [
    0.999_999_999_999_809_93,
    676.520_368_121_885_1,
    -1_259.139_216_722_402_8,
    771.323_428_777_653_1,
    -176.615_029_162_140_6,
    12.507_343_278_686_905,
    -0.138_571_095_265_720_12,
    9.984_369_578_019_572e-6,
    1.505_632_735_149_311_6e-7,
];

/// Maximum iterations for series and continued-fraction expansions.
const MAX_ITERATIONS: u32 = 200;

/// Relative convergence tolerance.
const TOLERANCE: f64 = 1e-12;

/// Natural logarithm of the gamma function via the Lanczos approximation.
///
/// Valid for all positive real arguments.  For non-positive integers
/// the result is `f64::INFINITY`.
///
/// # Examples
///
/// ```
/// use lcalc_cat::gamma::ln_gamma;
///
/// // Gamma(5) = 4! = 24, so ln(24) ~ 3.178
/// let result = ln_gamma(5.0);
/// assert!((result - 24_f64.ln()).abs() < 1e-10);
/// ```
#[must_use]
pub fn ln_gamma(a: f64) -> f64 {
    let x = a - 1.0;
    let (_, ag) = LANCZOS_COEFFICIENTS
        .iter()
        .enumerate()
        .skip(1)
        .fold((x, LANCZOS_COEFFICIENTS[0]), |(x, acc), (idx, &coeff)| {
            let denom = x + f64::from(u32::try_from(idx).unwrap_or(u32::MAX));
            (x, acc + coeff / denom)
        });
    let t = x + LANCZOS_G + 0.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (t.ln() * (x + 0.5)) - t + ag.ln()
}

/// Regularized lower incomplete gamma function P(a, x).
///
/// `P(a, x) = gamma(a, x) / Gamma(a)`, where `gamma(a, x)` is the lower
/// incomplete gamma function.  This is the CDF of the gamma distribution.
///
/// Uses the series expansion when `x < a + 1` and the continued-fraction
/// representation (Lentz's method) otherwise.
///
/// # Errors
///
/// Returns [`Error::Numerical`] if the series or continued fraction
/// does not converge within the iteration budget.
///
/// # Examples
///
/// ```
/// use lcalc_cat::gamma::gamma_p;
///
/// // P(1, 1) = 1 - e^{-1}
/// let p = gamma_p(1.0, 1.0).unwrap();
/// assert!((p - (1.0 - (-1.0_f64).exp())).abs() < 1e-10);
/// ```
pub fn gamma_p(a: f64, x: f64) -> Result<f64, Error> {
    if x < 0.0 || a <= 0.0 {
        Err(Error::Numerical {
            context: format!("`gamma_p` requires a > 0 and x >= 0, got a={a}, x={x}"),
        })
    } else if x.abs() < f64::EPSILON {
        Ok(0.0)
    } else if x < a + 1.0 {
        gamma_p_series(a, x)
    } else {
        gamma_q_cf(a, x).map(|q| 1.0 - q)
    }
}

/// Series expansion for `P(a, x)` when `x < a + 1`.
fn gamma_p_series(a: f64, x: f64) -> Result<f64, Error> {
    let ln_prefix = a * x.ln() - x - ln_gamma(a + 1.0);
    gamma_p_series_recurse(a, x, ln_prefix, 1.0, 1.0, 0)
}

/// Recursive series accumulation for `P(a, x)`.
///
/// `term` tracks `x^n / ((a+1)(a+2)...(a+n))`.
/// `sum` accumulates `1 + term_1 + term_2 + ...`
fn gamma_p_series_recurse(
    a: f64,
    x: f64,
    ln_prefix: f64,
    term: f64,
    sum: f64,
    iteration: u32,
) -> Result<f64, Error> {
    if iteration >= MAX_ITERATIONS {
        Err(Error::Numerical {
            context: format!(
                "`gamma_p` series did not converge after {MAX_ITERATIONS} iterations"
            ),
        })
    } else {
        let ap = a + 1.0 + f64::from(iteration);
        let next_term = term * x / ap;
        let next_sum = sum + next_term;
        if (next_term / next_sum).abs() < TOLERANCE {
            Ok(ln_prefix.exp() * next_sum)
        } else {
            gamma_p_series_recurse(a, x, ln_prefix, next_term, next_sum, iteration + 1)
        }
    }
}

/// Continued-fraction expansion for `Q(a, x) = 1 - P(a, x)` when `x >= a + 1`.
///
/// Uses the modified Lentz method.
fn gamma_q_cf(a: f64, x: f64) -> Result<f64, Error> {
    let ln_prefix = a * x.ln() - x - ln_gamma(a);
    let tiny = 1e-30;
    let b0 = x + 1.0 - a;
    let f0 = if b0.abs() < tiny { tiny } else { b0 };
    gamma_q_cf_step(a, x, ln_prefix, f0, f0, 0.0, 1, tiny)
}

/// Single Lentz iteration for the continued fraction.
#[allow(clippy::too_many_arguments)]
fn gamma_q_cf_step(
    shape: f64,
    arg: f64,
    ln_prefix: f64,
    frac: f64,
    cf_c: f64,
    cf_d: f64,
    iteration: u32,
    tiny: f64,
) -> Result<f64, Error> {
    if iteration > MAX_ITERATIONS {
        Err(Error::Numerical {
            context: format!(
                "`gamma_q` continued fraction did not converge after {MAX_ITERATIONS} iterations"
            ),
        })
    } else {
        let step_f = f64::from(iteration);
        let a_n = step_f * (shape - step_f);
        let b_n = arg + 2.0 * step_f + 1.0 - shape;
        let d_raw = b_n + a_n * cf_d;
        let d_safe = if d_raw.abs() < tiny { tiny } else { d_raw };
        let d_inv = 1.0 / d_safe;
        let c_raw = b_n + a_n / cf_c;
        let c_safe = if c_raw.abs() < tiny { tiny } else { c_raw };
        let delta = c_safe * d_inv;
        let frac_next = frac * delta;
        if (delta - 1.0).abs() < TOLERANCE {
            Ok(ln_prefix.exp() / frac_next)
        } else {
            gamma_q_cf_step(shape, arg, ln_prefix, frac_next, c_safe, d_inv, iteration + 1, tiny)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ln_gamma_of_1_is_zero() {
        assert!(ln_gamma(1.0).abs() < 1e-10);
    }

    #[test]
    fn ln_gamma_of_factorial() {
        let expected = 24_f64.ln();
        assert!((ln_gamma(5.0) - expected).abs() < 1e-10);
    }

    #[test]
    fn ln_gamma_of_half() {
        let expected = std::f64::consts::PI.sqrt().ln();
        assert!((ln_gamma(0.5) - expected).abs() < 1e-10);
    }

    #[test]
    fn gamma_p_at_zero_is_zero() -> Result<(), Error> {
        assert!(gamma_p(1.0, 0.0)?.abs() < f64::EPSILON);
        Ok(())
    }

    #[test]
    fn gamma_p_of_1_1() -> Result<(), Error> {
        let expected = 1.0 - (-1.0_f64).exp();
        let result = gamma_p(1.0, 1.0)?;
        assert!((result - expected).abs() < 1e-10);
        Ok(())
    }

    #[test]
    fn gamma_p_of_2_3() -> Result<(), Error> {
        let expected = 1.0 - 4.0 * (-3.0_f64).exp();
        let result = gamma_p(2.0, 3.0)?;
        assert!((result - expected).abs() < 1e-10);
        Ok(())
    }

    #[test]
    fn gamma_p_of_half_1() -> Result<(), Error> {
        let expected = 0.842_700_792_949_715;
        let result = gamma_p(0.5, 1.0)?;
        assert!((result - expected).abs() < 1e-10);
        Ok(())
    }

    #[test]
    fn gamma_p_large_x_uses_cf() -> Result<(), Error> {
        let result = gamma_p(2.0, 10.0)?;
        assert!(result > 0.99);
        assert!(result <= 1.0);
        Ok(())
    }

    #[test]
    fn gamma_p_chi_square_critical_value() -> Result<(), Error> {
        let result = gamma_p(0.5, 3.841 / 2.0)?;
        assert!((result - 0.95).abs() < 0.001);
        Ok(())
    }
}
