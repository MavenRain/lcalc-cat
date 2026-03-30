# lcalc-cat

Limiting dilution analysis (LDA) with maximum likelihood estimation, built on [comp-cat-rs](https://crates.io/crates/comp-cat-rs).

A functional, type-driven Rust/WASM replacement for STEMCELL Technologies' L-Calc software.  Runs in the browser via WebAssembly or as a native Rust library.

## What it does

Given serial dilution data (dose levels, wells tested, negative wells), `lcalc-cat`:

1. **Estimates cell frequency** via maximum likelihood under the single-hit Poisson model
2. **Computes profile likelihood confidence intervals** (exact, not Wald approximation)
3. **Performs a chi-square goodness-of-fit test** to assess whether the single-hit model is appropriate
4. **Wraps everything in `Io<Error, AnalysisResult>`** for composable, lazy evaluation

## Usage

```rust
use lcalc_cat::assay::{Assay, Dose, WellCount, NegativeCount, DilutionRow};
use lcalc_cat::confidence::ConfidenceLevel;
use lcalc_cat::analyze;

let assay = Assay::new(vec![
    DilutionRow::new(Dose::new(100.0)?, WellCount::new(24)?, NegativeCount::new(20)?)?,
    DilutionRow::new(Dose::new(300.0)?, WellCount::new(24)?, NegativeCount::new(12)?)?,
    DilutionRow::new(Dose::new(1000.0)?, WellCount::new(24)?, NegativeCount::new(2)?)?,
])?;

let result = analyze(assay, ConfidenceLevel::new(0.95)?).run()?;

println!("Frequency: {}", result.frequency());
println!("1/Frequency: {}", 1.0 / result.frequency().value());
println!("95% CI: [{}, {}]",
    result.confidence_interval().lower(),
    result.confidence_interval().upper());
println!("Chi-square: {} (p={})",
    result.goodness().chi_square(),
    result.goodness().p_value());
println!("Fit: {}", result.goodness().fit_quality());
```

## WASM

Build for the browser with the `wasm` feature:

```sh
wasm-pack build --target web -- --features wasm
```

The WASM module exports a single `analyze` function that takes JSON input and returns JSON output:

```json
{
  "rows": [
    { "dose": 100, "tested": 24, "negative": 20 },
    { "dose": 300, "tested": 24, "negative": 12 },
    { "dose": 1000, "tested": 24, "negative": 2 }
  ],
  "confidence_level": 0.95
}
```

## Architecture

- **`assay`** -- Domain types: `Dose`, `WellCount`, `NegativeCount`, `DilutionRow`, `Assay`
- **`likelihood`** -- Log-likelihood function, derivatives, MLE via Newton-Raphson
- **`confidence`** -- Profile likelihood confidence intervals via bisection
- **`goodness`** -- Chi-square goodness-of-fit test
- **`gamma`** -- Regularized incomplete gamma function (hand-rolled, no external deps)
- **`solve`** -- Generic numerical solvers (Newton-Raphson, bisection)
- **`wasm`** -- WASM boundary (feature-gated)
- **`error`** -- Single project-wide error enum

All numerical methods are implemented in pure Rust with no external numerical crates.  The gamma function uses the Lanczos approximation; series and continued-fraction expansions are used for the incomplete gamma.

## Mathematical background

The single-hit Poisson model assumes that the probability of a well being negative at dose `d` with cell frequency `f` is:

```
P(negative) = exp(-f * d)
```

The MLE maximizes the log-likelihood, which is strictly concave, guaranteeing convergence of Newton-Raphson from any positive initial guess.  Confidence intervals use the profile likelihood ratio, and the chi-square test compares observed vs. expected counts under the fitted model.

## License

Dual-licensed under MIT or Apache-2.0 at your option.
