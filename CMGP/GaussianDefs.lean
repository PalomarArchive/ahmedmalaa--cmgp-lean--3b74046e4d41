module

public import CMGP.Defs
public import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
public import Mathlib.Probability.Distributions.Gaussian.HasGaussianLaw.Independence
public import Mathlib.Probability.HasLaw

@[expose] public section

/-!
# The multi-task Gaussian process model at the data

These definitions are repeated verbatim in `Challenge.lean`.
-/

namespace CMGP

open MeasureTheory ProbabilityTheory Matrix
open scoped NNReal

/-- The multi-task Gaussian process model of Sections 3 and 5 of the paper, restricted to the
`n` subjects of the dataset. `f i w` stands for the latent value `f_w(Xᵢ)` and `ε i w` for the
noise variable `εᵢ,w` of equation (2).

* Under the prior `f ∼ GP(0, K_θ)` the `2n` latent values are jointly Gaussian with mean zero and
  covariance `K (i, w) (j, v)`, the `(w, v)` entry of the `2 × 2` matrix `K_θ(Xᵢ, Xⱼ)`.
* The noise variables are independent, independent of the latent values, and `εᵢ,w` has law
  `N(0, σ_w²)`. -/
structure IsGaussianProcessModel {n : ℕ} {Ω : Type*} {mΩ : MeasurableSpace Ω} (P : Measure Ω)
    (f ε : Fin n → Bool → Ω → ℝ) (K : Matrix (Fin n × Bool) (Fin n × Bool) ℝ)
    (σ : Bool → ℝ≥0) : Prop where
  /-- The latent values are random variables. -/
  measurable_f : ∀ i w, Measurable (f i w)
  /-- The noise variables are random variables. -/
  measurable_ε : ∀ i w, Measurable (ε i w)
  /-- The latent values are jointly Gaussian. -/
  hasGaussianLaw_f : HasGaussianLaw (fun ω (p : Fin n × Bool) => f p.1 p.2 ω) P
  /-- The prior mean of the latent values is zero. -/
  integral_f : ∀ i w, ∫ ω, f i w ω ∂P = 0
  /-- The prior covariance of the latent values is the kernel matrix. -/
  covariance_f : ∀ i w j v, cov[f i w, f j v; P] = K (i, w) (j, v)
  /-- The noise variable `εᵢ,w` has law `N(0, σ_w²)`. -/
  hasLaw_ε : ∀ i w, HasLaw (ε i w) (gaussianReal 0 (σ w ^ 2)) P
  /-- The noise variables are mutually independent. -/
  iIndepFun_ε : iIndepFun (fun p : Fin n × Bool => ε p.1 p.2) P
  /-- The noise variables are independent of the latent values. -/
  indepFun_f_ε : IndepFun (fun ω (p : Fin n × Bool) => f p.1 p.2 ω)
    (fun ω (p : Fin n × Bool) => ε p.1 p.2 ω) P

/-- The covariance matrix of the factual outcomes, `K_θ(X, X) + Σ` in Algorithm 1 of the paper:
entry `(j, l)` is `K (j, W j) (l, W l)`, plus the noise variance `σ_{W j}²` on the diagonal. -/
noncomputable def factualCovariance {n : ℕ} (W : Fin n → Bool)
    (K : Matrix (Fin n × Bool) (Fin n × Bool) ℝ) (σ : Bool → ℝ≥0) : Matrix (Fin n) (Fin n) ℝ :=
  Matrix.of fun j l => K (j, W j) (l, W l) + if j = l then (σ (W j) : ℝ) ^ 2 else 0

/-- The vector of prior covariances between the latent value with index `p = (i, w)` and the
factual outcomes; this is `K_θ(x)` in Algorithm 1 of the paper. -/
def crossCovariance {n : ℕ} (W : Fin n → Bool) (K : Matrix (Fin n × Bool) (Fin n × Bool) ℝ)
    (p : Fin n × Bool) : Fin n → ℝ :=
  fun j => K p (j, W j)

/-- The Gaussian process posterior mean of the latent value with index `p = (i, w)` given factual
outcomes `y`: `K_θ(x)ᵀ (K_θ(X, X) + Σ)⁻¹ y`, as in line 14 of Algorithm 1 of the paper. The
formula uses Mathlib's matrix inverse, which is `0` for a singular matrix; it is the posterior
mean when the factual covariance is invertible and the data follow the Gaussian process model
(`gaussianProcess_posteriorMean`). -/
noncomputable def gpPosteriorMean {n : ℕ} (W : Fin n → Bool)
    (K : Matrix (Fin n × Bool) (Fin n × Bool) ℝ) (σ : Bool → ℝ≥0) (y : Fin n → ℝ)
    (p : Fin n × Bool) : ℝ :=
  crossCovariance W K p ⬝ᵥ ((factualCovariance W K σ)⁻¹ *ᵥ y)

/-- The Gaussian process posterior variance of the counterfactual outcome of subject `i`:
the prior variance `K (i, 1 - Wᵢ) (i, 1 - Wᵢ) + σ_{1-Wᵢ}²` minus the reduction
`K_θ(x)ᵀ (K_θ(X, X) + Σ)⁻¹ K_θ(x)` (line 15 of Algorithm 1 of the paper, plus the noise
variance of the counterfactual outcome). It does not depend on the observed outcomes. -/
noncomputable def gpCounterfactualVariance {n : ℕ} (W : Fin n → Bool)
    (K : Matrix (Fin n × Bool) (Fin n × Bool) ℝ) (σ : Bool → ℝ≥0) (i : Fin n) : ℝ :=
  K (i, !W i) (i, !W i) + (σ (!W i) : ℝ) ^ 2
    - crossCovariance W K (i, !W i) ⬝ᵥ
      ((factualCovariance W K σ)⁻¹ *ᵥ crossCovariance W K (i, !W i))

/-- The objective of Theorem 2 in closed form for the Gaussian process model, as a function of
the factual outcomes `y`: the squared error of the posterior mean at the factual outcomes plus
the 1-norm of the vector of posterior variances of the counterfactual outcomes. -/
noncomputable def gpEmpiricalBayesObjective {n : ℕ} (W : Fin n → Bool)
    (K : Matrix (Fin n × Bool) (Fin n × Bool) ℝ) (σ : Bool → ℝ≥0) (y : Fin n → ℝ) : ℝ :=
  ∑ i, (y i - gpPosteriorMean W K σ y (i, W i)) ^ 2 + ∑ i, |gpCounterfactualVariance W K σ i|

end CMGP
