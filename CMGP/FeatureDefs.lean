module

public import CMGP.GaussianDefs
public import Mathlib.Analysis.InnerProductSpace.GramMatrix

@[expose] public section

/-!
# Feature-space definitions for Theorems 4, 5 and 6

These definitions are repeated verbatim in `Challenge.lean`.
-/

namespace CMGP

open MeasureTheory ProbabilityTheory Matrix
open scoped NNReal RealInnerProductSpace

/-- The posterior mean, given factual outcomes `y`, of the linear functional of the
potential-outcomes function that is represented by `g` in a feature space `H` of the kernel:
`k_gᵀ (K_θ(X, X) + Σ)⁻¹ y` with `k_g = (⟪g, Φ (j, W j)⟫)ⱼ`.

Here `Φ (i, w)` is the representation `Φ_θ(Xᵢ) u_w` of the latent value `f_w(Xᵢ)`, so that the
kernel matrix is the Gram matrix `Matrix.gram ℝ Φ`. For `g = Φ (i, w)` this is
`gpPosteriorMean W (Matrix.gram ℝ Φ) σ y (i, w)`, and for `g = Φ_θ(x) e` it is the estimate
`T̂_θ(x)` of the treatment effect at a feature `x`. The formula uses Mathlib's matrix inverse;
the factual covariance is invertible when the noise standard deviations are positive. -/
noncomputable def featurePosteriorMean {n : ℕ} {H : Type*} [NormedAddCommGroup H]
    [InnerProductSpace ℝ H] (Φ : Fin n × Bool → H) (W : Fin n → Bool) (σ : Bool → ℝ≥0)
    (y : Fin n → ℝ) (g : H) : ℝ :=
  (fun j => ⟪g, Φ (j, W j)⟫) ⬝ᵥ ((factualCovariance W (Matrix.gram ℝ Φ) σ)⁻¹ *ᵥ y)

/-- The posterior variance of the linear functional represented by `g`:
`‖g‖² - k_gᵀ (K_θ(X, X) + Σ)⁻¹ k_g`. For `g = Φ_θ(x) e` this is `Var_θ[T(x) | D]`. It does not
depend on the outcomes. -/
noncomputable def featurePosteriorVariance {n : ℕ} {H : Type*} [NormedAddCommGroup H]
    [InnerProductSpace ℝ H] (Φ : Fin n × Bool → H) (W : Fin n → Bool) (σ : Bool → ℝ≥0)
    (g : H) : ℝ :=
  ‖g‖ ^ 2 - (fun j => ⟪g, Φ (j, W j)⟫) ⬝ᵥ
    ((factualCovariance W (Matrix.gram ℝ Φ) σ)⁻¹ *ᵥ fun j => ⟪g, Φ (j, W j)⟫)

/-- The in-sample PEHE `(1/n) ∑ᵢ (T̂_θ(Xᵢ) - T(Xᵢ))²` of the Gaussian process estimate of the
treatment effects, where `T̂_θ(Xᵢ)` is the difference of the posterior means of the two latent
values of subject `i` given the factual outcomes `y`, and `T i` is the true effect `T(Xᵢ)`.
This is the latent-effect PEHE: the error is against the latent effect `f_1(Xᵢ) - f_0(Xᵢ)`,
unlike the oracle loss `empiricalPEHE` of Theorem 2, whose target is the difference of the two
noisy potential outcomes. -/
noncomputable def inSamplePEHE {n : ℕ} (W : Fin n → Bool)
    (K : Matrix (Fin n × Bool) (Fin n × Bool) ℝ) (σ : Bool → ℝ≥0) (y : Fin n → ℝ)
    (T : Fin n → ℝ) : ℝ :=
  (1 / (n : ℝ)) * ∑ i, (gpPosteriorMean W K σ y (i, true) - gpPosteriorMean W K σ y (i, false)
    - T i) ^ 2

/-- The number `n_w` of units in treatment arm `w`. -/
def armSize {n : ℕ} (W : Fin n → Bool) (w : Bool) : ℕ :=
  (Finset.univ.filter fun i => W i = w).card

/-- The mean, over the units of arm `w`, of their counterfactual representations
`Φ_θ(Xᵢ) u_{1-w}`. -/
noncomputable def armMeanEmbedding {n : ℕ} {H : Type*} [NormedAddCommGroup H]
    [InnerProductSpace ℝ H] (Φ : Fin n × Bool → H) (W : Fin n → Bool) (w : Bool) : H :=
  (1 / (armSize W w : ℝ)) • ∑ i ∈ Finset.univ.filter (fun i => W i = w), Φ (i, !w)

/-- The ridge-penalized kernel mean matching discrepancy `KMM_θ(P̂_w, P̂_{1-w})` of Theorem 4:
the factual representations `Φ_θ(Xⱼ) u_{Wⱼ}` of all units are reweighted to match the mean
counterfactual representation of arm `w`, with a ridge penalty `∑ⱼ σ²_{Wⱼ} aⱼ²` on the
weights. The weights range over the units of both arms. It is defined as an infimum over all
weight vectors; no minimizing weight vector is part of the definition. -/
noncomputable def kernelMeanMatching {n : ℕ} {H : Type*} [NormedAddCommGroup H]
    [InnerProductSpace ℝ H] (Φ : Fin n × Bool → H) (W : Fin n → Bool) (σ : Bool → ℝ≥0)
    (w : Bool) : ℝ :=
  ⨅ a : Fin n → ℝ, ‖armMeanEmbedding Φ W w - ∑ j, a j • Φ (j, W j)‖ ^ 2
    + ∑ j, (σ (W j) : ℝ) ^ 2 * a j ^ 2

/-- The separable multi-task kernel `K_θ(x, x') = B k(x, x')` at the data: `ψ i` is the feature
vector of `Xᵢ` for the scalar kernel `k`, so that `k(Xᵢ, Xⱼ) = ⟪ψ i, ψ j⟫`, and `B` is the
`2 × 2` coregionalization matrix. -/
noncomputable def separableKernel {n : ℕ} {H : Type*} [NormedAddCommGroup H]
    [InnerProductSpace ℝ H] (B : Matrix Bool Bool ℝ) (ψ : Fin n → H) :
    Matrix (Fin n × Bool) (Fin n × Bool) ℝ :=
  Matrix.of fun p q => B p.2 q.2 * ⟪ψ p.1, ψ q.1⟫

/-- The prior variance `v_T = eᵀ B e = b₀₀ + b₁₁ - 2 b₀₁` of the treatment effect, for a
symmetric `B`. -/
def effectVariance (B : Matrix Bool Bool ℝ) : ℝ :=
  B false false + B true true - B false true - B false true

/-- The coefficient `γ = (b₀₁ - b₀₀) / v_T` of Theorem 3. -/
noncomputable def sharedCoefficient (B : Matrix Bool Bool ℝ) : ℝ :=
  (B false true - B false false) / effectVariance B

/-- The prior variance `v_m = det B / v_T` of the shared component `m = f₀ - γ T`. -/
noncomputable def sharedVariance (B : Matrix Bool Bool ℝ) : ℝ :=
  (B false false * B true true - B false true ^ 2) / effectVariance B

/-- The objective (8) of Theorem 3, in feature-space form: a function `f ∈ H_k` is represented
by a vector of the feature space `H` of `k`, with `f(Xᵢ) = ⟪f, ψ i⟫`. The two penalties are
squared norms of feature vectors. They are the RKHS norms `‖·‖_{H_k}` of the paper when `ψ` is
the canonical feature map of `k` into its RKHS; in a general feature space a representing
vector can have a larger norm than the function it represents. The arguments are the baseline
`f₀` and the treatment effect `T`, not the pair of potential-outcome functions. -/
noncomputable def multiTaskObjective {n : ℕ} {H : Type*} [NormedAddCommGroup H]
    [InnerProductSpace ℝ H] (ψ : Fin n → H) (W : Fin n → Bool) (σ : Bool → ℝ≥0)
    (B : Matrix Bool Bool ℝ) (y : Fin n → ℝ) (f0 T : H) : ℝ :=
  ∑ i, (1 / (σ (W i) : ℝ) ^ 2) * (y i - ⟪f0, ψ i⟫ - treatmentIndicator (W i) * ⟪T, ψ i⟫) ^ 2
    + (1 / effectVariance B) * ‖T‖ ^ 2
    + (1 / sharedVariance B) * ‖f0 - sharedCoefficient B • T‖ ^ 2

/-- The formula of the Gaussian process posterior mean of `f_w` under the separable kernel, as a
vector of the feature space: `∑ⱼ b_{w, Wⱼ} cⱼ ψ j` with `c = (K_θ(X, X) + Σ)⁻¹ y`. Its value at a
feature `x` is `∑ⱼ b_{w, Wⱼ} k(x, Xⱼ) cⱼ`. The formula uses Mathlib's matrix inverse, which is
`0` for a singular matrix; it is the posterior mean when the factual covariance is invertible
and the data follow the Gaussian process model. -/
noncomputable def separablePosteriorMean {n : ℕ} {H : Type*} [NormedAddCommGroup H]
    [InnerProductSpace ℝ H] (ψ : Fin n → H) (W : Fin n → Bool) (σ : Bool → ℝ≥0)
    (B : Matrix Bool Bool ℝ) (y : Fin n → ℝ) (w : Bool) : H :=
  ∑ j, (B w (W j) * ((factualCovariance W (separableKernel B ψ) σ)⁻¹ *ᵥ y) j) • ψ j

end CMGP
