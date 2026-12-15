module

public import Mathlib.Analysis.InnerProductSpace.GramMatrix
public import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
public import Mathlib.LinearAlgebra.Matrix.PosDef
public import Mathlib.MeasureTheory.Integral.Prod
public import Mathlib.Probability.CondVar
public import Mathlib.Probability.Distributions.Gaussian.HasGaussianLaw.Independence
public import Mathlib.Probability.Distributions.Gaussian.Real
public import Mathlib.Probability.HasLaw
public import Mathlib.Probability.Independence.Basic
public import Mathlib.Probability.Moments.SubGaussian

@[expose] public section

/-!
# Risk-based empirical Bayes for multi-task Gaussian process causal inference

This file is the statement surface for Theorems 2 to 5 of the revised manuscript of

> A. M. Alaa and M. van der Schaar, *Bayesian Inference of Individualized Treatment Effects using
> Multi-task Gaussian Processes*, NIPS 2017 (arXiv:1704.02801),

and for a guarantee on the selected hyper-parameter, called Theorem 6 here, that combines them.
Theorem 6 is not in the paper. It was developed during this formalization, and its novelty has
not been assessed.

## Setting

Subject `i` of `n` has a treatment assignment `W i : Bool` (`true` is `Wᵢ = 1`) and potential
outcomes `Yᵢ^(w) = f_w(Xᵢ) + εᵢ,w` (equation (2)). Features and treatment assignments are fixed
throughout. The potential-outcomes function enters only through its values at the features of
the dataset, and `f i w` stands for `f_w(Xᵢ)`. The factual outcome is `Yᵢ^(Wᵢ)` and the
counterfactual outcome is `Yᵢ^(1-Wᵢ)`, with `1 - Wᵢ` written `!W i`.

Two error measures appear and are different quantities. Theorem 2 is about the oracle loss of
equation (4), `(1/n) ∑ᵢ (f̂_1(Xᵢ) - f̂_0(Xᵢ) - (Yᵢ^(1) - Yᵢ^(0)))²`, which compares the estimated
effect with the difference of the two noisy potential outcomes (`empiricalPEHE`). Its posterior
expectation is what the paper calls the Bayesian PEHE risk; it includes the counterfactual
noise and can be positive when the latent effect is estimated exactly. Theorems 5 and 6 are
about the latent-effect PEHE, the squared error `(T̂(x) - T(x))²` against the latent effect
`T = f_1 - f_0`, at a point, integrated over `x`, or averaged over the dataset (`inSamplePEHE`).

## Informal statements

* **Theorem 2.** For the posterior mean estimator `f̂_θ = E_θ[f | D]`, the posterior expectation
  of the oracle loss against the noisy potential outcomes (the Bayesian PEHE risk) is
  `R(θ, f̂_θ; D) = (1/n) (‖Y^(W) - E_θ[f | D]‖₂² + ‖Var_θ[Y^(1-W) | D]‖₁)`, so its minimizers
  over `θ` are the minimizers of the bracket.
* **Theorem 3.** For a separable kernel `K_θ = B k` with `B ≻ 0` and positive noise standard
  deviations, let `f̂₀, f̂₁` be the posterior
  means of the two potential-outcome functions and `T̂ = f̂₁ - f̂₀`. In the coordinates
  `(f₀, T)`, the pair `(f̂₀, T̂)` is the minimizer of
  `∑ᵢ σ_{Wᵢ}⁻² (Yᵢ - f₀(Xᵢ) - Wᵢ T(Xᵢ))² + ‖T‖²/v_T + ‖f₀ - γT‖²/v_m`; the fitted
  potential-outcome functions are `(f̂₀, f̂₀ + T̂)`.
* **Theorem 4.** `‖Var_θ[Y^(1-W) | D]‖₁ ≥ n₁ KMM_θ(P̂₁, P̂₀) + n₀ KMM_θ(P̂₀, P̂₁) + n₁σ₀² + n₀σ₁²`
  for a ridge-penalized kernel mean matching discrepancy and positive noise standard
  deviations.
* **Theorem 5.** Let the model's noise standard deviations be strictly positive in both arms.
  If the truth is represented by a feature vector of norm at most `B` and the noise is
  independent and centred with variances at most the model's, then
  `E_ε (T̂_θ(x) - T(x))² ≤ max(1, B²) Var_θ[T(x) | D]`. If moreover the model's noise standard
  deviations are equal in the two arms, the expected in-sample latent-effect PEHE is at most
  `(2 max(1, B²) / n) ‖Var_θ[Y^(1-W) | D]‖₁`.
* **Theorem 6.** Let `Θ` be finite. Suppose every `θ ∈ Θ` represents the same true latent values
  by a feature vector of norm at most `B_θ`, has model noise standard deviations that are
  strictly positive in both arms and equal in the two arms, and has model noise variances at
  least the variance proxies of the independent sub-Gaussian noise. Then with probability at
  least `1 - δ` the in-sample latent-effect PEHE is at most
  `(2 (B_θ² + 2 log(2n|Θ|/δ)) / n) ‖Var_θ[Y^(1-W) | D]‖₁` simultaneously for all `θ`, hence at
  any minimizer of the objective of Theorem 2. The paper's Algorithm 1 minimizes a
  leave-one-out objective, which this guarantee does not cover.

Theorem 2 is stated for arbitrary posterior laws, inside the Bayesian model, and in closed form
for the Gaussian process model. In the first form the means are Mathlib integrals, which are
`0` for latent values that are not integrable, so those two statements are about ordinary
posterior means only when the latent values are integrable. Theorems 3 to 6 are stated in a
feature space of the kernel: a function is represented by a vector `v` with values
`⟪v, Φ(x)⟫`. The RKHS norm of a function is the minimum of the norms of the vectors
representing it. The penalties and bounds in the statements use the norm of the particular
vector supplied, which equals the RKHS norm for the canonical feature map and can be larger
otherwise: adding a component orthogonal to all feature vectors keeps the function and
increases the norm. The closed forms use Mathlib's matrix inverse, which is
`0` for a singular matrix. The `sorry`s below are the deliberate statement holes; the proofs
are in `Solution.lean`.
-/

namespace CMGP

open MeasureTheory ProbabilityTheory Matrix
open scoped NNReal RealInnerProductSpace

/-! ## Definitions -/

/-- The treatment assignment `W ∈ {0, 1}` of a subject, as a real number:
`true` (treated) is `1` and `false` (control) is `0`. -/
noncomputable def treatmentIndicator (w : Bool) : ℝ := if w then 1 else 0

/-- The oracle's finite-sample empirical PEHE loss, equation (4) of the paper:
`L̂(f̂; Y^(W), Y^(1-W)) = (1/n) ∑ᵢ (f̂ᵀ(Xᵢ) e - (1 - 2 Wᵢ) (Yᵢ^(1-Wᵢ) - Yᵢ^(Wᵢ)))²`
with `e = [-1, 1]ᵀ`.

Here `fhat i w` is the value `f̂_w(Xᵢ)` of the estimated potential-outcomes function at the
feature of subject `i`, so that `f̂ᵀ(Xᵢ) e = fhat i true - fhat i false` is the estimated
treatment effect, `yF i` is the factual outcome `Yᵢ^(Wᵢ)` and `yC i` is the counterfactual
outcome `Yᵢ^(1-Wᵢ)`. For `n = 0` the value is `0`.

The target `(1 - 2 Wᵢ) (Yᵢ^(1-Wᵢ) - Yᵢ^(Wᵢ))` is the difference `Yᵢ^(1) - Yᵢ^(0)` of the two noisy
potential outcomes, not the latent effect `f_1(Xᵢ) - f_0(Xᵢ)`. This loss therefore includes the
noise of both outcomes. The squared error against the latent effect, used in Theorems 5 and 6,
is `inSamplePEHE`. -/
noncomputable def empiricalPEHE {n : ℕ} (W : Fin n → Bool) (fhat : Fin n → Bool → ℝ)
    (yF yC : Fin n → ℝ) : ℝ :=
  (1 / (n : ℝ)) * ∑ i, (fhat i true - fhat i false
    - (1 - 2 * treatmentIndicator (W i)) * (yC i - yF i)) ^ 2

/-- The Bayesian PEHE risk of a point estimate, equations (7) and (13) of the paper: the oracle
loss `empiricalPEHE` integrated over the posterior law of the counterfactual outcomes given the
observed data. It is a risk for the oracle loss against the noisy potential outcomes and
includes the counterfactual noise; it is not the latent-effect PEHE of Theorems 5 and 6. The posterior is represented by a measure `Q` on a sample space `S` together with
the random variables `yC i : S → ℝ` (the counterfactual outcomes `Yᵢ^(1-Wᵢ)`); the factual
outcomes `yF` and the point estimate `fhat` are fixed given the data. -/
noncomputable def bayesianPEHERisk {n : ℕ} {S : Type*} [MeasurableSpace S]
    (W : Fin n → Bool) (fhat : Fin n → Bool → ℝ) (yF : Fin n → ℝ)
    (Q : Measure S) (yC : Fin n → S → ℝ) : ℝ :=
  ∫ s, empiricalPEHE W fhat yF (fun i => yC i s) ∂Q

/-- The posterior mean estimator `f̂_θ = E_θ[f | D]` at the data: `posteriorMean Q f i w` is the
mean under the posterior law `Q` of the latent value `f i w`, which stands for `f_w(Xᵢ)`.
It is Mathlib's integral, which is `0` when `f i w` is not integrable for `Q`; it is the
ordinary posterior mean when `f i w` is integrable. -/
noncomputable def posteriorMean {n : ℕ} {S : Type*} [MeasurableSpace S]
    (Q : Measure S) (f : Fin n → Bool → S → ℝ) (i : Fin n) (w : Bool) : ℝ :=
  ∫ s, f i w s ∂Q

/-- The objective of Theorem 2,
`‖Y^(W) - E_θ[f | D]‖₂² + ‖Var_θ[Y^(1-W) | D]‖₁`:
the empirical factual error of the posterior mean plus the total posterior variance of the
counterfactual outcomes. The second sum is the 1-norm of the vector of posterior variances. -/
noncomputable def empiricalBayesObjective {n : ℕ} {S : Type*} [MeasurableSpace S]
    (W : Fin n → Bool) (yF : Fin n → ℝ) (Q : Measure S)
    (f : Fin n → Bool → S → ℝ) (yC : Fin n → S → ℝ) : ℝ :=
  ∑ i, (yF i - posteriorMean Q f i (W i)) ^ 2 + ∑ i, |Var[yC i; Q]|

/-- The potential outcomes of equation (2) of the paper, `Yᵢ^(w) = f_w(Xᵢ) + εᵢ,w`, as random
variables on a sample space `Ω`; `f i w` stands for the latent value `f_w(Xᵢ)`. -/
def potentialOutcome {n : ℕ} {Ω : Type*} (f ε : Fin n → Bool → Ω → ℝ)
    (i : Fin n) (w : Bool) (ω : Ω) : ℝ :=
  f i w ω + ε i w ω

/-- The σ-algebra generated by the observed data: the vector of factual outcomes
`(Yᵢ^(Wᵢ))ᵢ`. Features and treatment assignments are fixed throughout, so conditioning on this
σ-algebra is conditioning on the dataset `D`. -/
@[reducible] def dataSigmaAlgebra {n : ℕ} {Ω : Type*} (W : Fin n → Bool)
    (Y : Fin n → Bool → Ω → ℝ) : MeasurableSpace Ω :=
  MeasurableSpace.comap (fun ω (i : Fin n) => Y i (W i) ω) inferInstance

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

/-! ## Theorem 2 for an arbitrary posterior law -/

section Posterior
variable {n : ℕ} {S : Type*} [MeasurableSpace S]

/-- **Theorem 2, risk identity.** Fix the treatment assignments `W` and the observed factual
outcomes `yF`. Let `Q` be the posterior law, given the data and a hyper-parameter `θ`, of the
latent values `f i w` (standing for `f_w(Xᵢ)`) and of the counterfactual outcomes `yC i`.
Assume that the counterfactual outcomes are square-integrable and that the posterior mean of
each counterfactual outcome equals the posterior mean of the corresponding latent value,
`E_θ[Yᵢ^(1-Wᵢ) | D] = E_θ[f_{1-Wᵢ}(Xᵢ) | D]`; in the paper this holds because the counterfactual
noise has mean zero and is independent of the data and of `f`.

Then the Bayesian PEHE risk of the posterior mean estimator `f̂_θ = E_θ[f | D]` is
`R(θ, f̂_θ; D) = (1/n) (‖Y^(W) - E_θ[f | D]‖₂² + ‖Var_θ[Y^(1-W) | D]‖₁)`.
The latent values are not assumed integrable. `posteriorMean` is Mathlib's integral, which is `0`
for a latent value that is not integrable for `Q`. For such a latent value `posteriorMean`, the
hypothesis `hmean` and the conclusion refer to this conventional value, not to an ordinary
posterior mean. When every latent value is `Q`-integrable, all quantities are ordinary
posterior means and variances. -/
theorem theorem2_bayesianPEHERisk_posteriorMean (Q : Measure S) [IsProbabilityMeasure Q]
    (W : Fin n → Bool) (yF : Fin n → ℝ) (f : Fin n → Bool → S → ℝ) (yC : Fin n → S → ℝ)
    (hyC : ∀ i, MemLp (yC i) 2 Q)
    (hmean : ∀ i, ∫ s, yC i s ∂Q = posteriorMean Q f i (!W i)) :
    bayesianPEHERisk W (posteriorMean Q f) yF Q yC
      = (1 / (n : ℝ)) * empiricalBayesObjective W yF Q f yC := by
  sorry

/-- **Theorem 2, risk-based empirical Bayes.** Let `Q θ` be the posterior law given the data for
the hyper-parameter `θ ∈ Θ`, each satisfying the hypotheses of
`theorem2_bayesianPEHERisk_posteriorMean`. Then `θ*` minimizes the Bayesian PEHE risk
`θ ↦ R(θ, f̂_θ; D)` of the posterior mean estimator if and only if it minimizes
`θ ↦ ‖Y^(W) - E_θ[f | D]‖₂² + ‖Var_θ[Y^(1-W) | D]‖₁`.
The hyper-parameter set `Θ` is an arbitrary type, and no minimizer is asserted to exist. As in
`theorem2_bayesianPEHERisk_posteriorMean`, the means are Mathlib integrals and are ordinary
posterior means only for integrable latent values. -/
theorem theorem2_riskBasedEmpiricalBayes {Θ : Type*}
    (Q : Θ → Measure S) [∀ θ, IsProbabilityMeasure (Q θ)]
    (W : Fin n → Bool) (yF : Fin n → ℝ) (f : Fin n → Bool → S → ℝ) (yC : Fin n → S → ℝ)
    (hyC : ∀ θ i, MemLp (yC i) 2 (Q θ))
    (hmean : ∀ θ i, ∫ s, yC i s ∂(Q θ) = posteriorMean (Q θ) f i (!W i)) (θstar : Θ) :
    (∀ θ, bayesianPEHERisk W (posteriorMean (Q θstar) f) yF (Q θstar) yC
        ≤ bayesianPEHERisk W (posteriorMean (Q θ) f) yF (Q θ) yC)
      ↔ ∀ θ, empiricalBayesObjective W yF (Q θstar) f yC
        ≤ empiricalBayesObjective W yF (Q θ) f yC := by
  sorry

end Posterior

/-! ## Theorem 2 inside the Bayesian model, and the Gaussian process case -/

section Model
variable {n : ℕ} {Ω : Type*} {mΩ : MeasurableSpace Ω} (P : Measure Ω) (W : Fin n → Bool)
  (f ε : Fin n → Bool → Ω → ℝ)

-- `Y` are the potential outcomes (2) and `𝒟` is the σ-algebra generated by the factual outcomes.
local notation "Y" => potentialOutcome f ε
local notation "𝒟" => dataSigmaAlgebra W (potentialOutcome f ε)

/-- **Theorem 2, conditional-expectation form.** On a probability space `(Ω, P)` (the Bayesian
model for a fixed hyper-parameter) let `f i w` be the latent values and `ε i w` the noise
variables, all square-integrable, with potential outcomes `Y i w = f i w + ε i w`
(equation (2)). Assume, as in Appendix A of the paper, that for every subject the counterfactual
noise `ε i (!W i)` has mean zero and is independent of the data, i.e. of the σ-algebra `𝒟`
generated by the factual outcomes. No distributional assumption is made on `f`.

Then, almost surely, the conditional expectation given the data of the oracle loss (4) of the
posterior mean estimator `E[f | 𝒟]` equals `1/n` times the empirical factual error plus the
1-norm of the conditional variances of the counterfactual outcomes. Here `P[· | 𝒟]` is the
conditional expectation and `Var[· ; P | 𝒟]` the conditional variance. -/
theorem theorem2_condExp [IsProbabilityMeasure P]
    (hf_meas : ∀ i w, Measurable (f i w)) (hε_meas : ∀ i w, Measurable (ε i w))
    (hf : ∀ i w, MemLp (f i w) 2 P) (hε : ∀ i w, MemLp (ε i w) 2 P)
    (hε_mean : ∀ i, ∫ ω, ε i (!W i) ω ∂P = 0)
    (hε_indep : ∀ i, Indep (MeasurableSpace.comap (ε i (!W i)) inferInstance) 𝒟 P) :
    P[fun ω => empiricalPEHE W (fun i w => (P[f i w | 𝒟]) ω)
        (fun i => Y i (W i) ω) (fun i => Y i (!W i) ω) | 𝒟]
      =ᵐ[P] fun ω => (1 / (n : ℝ)) *
        (∑ i, (Y i (W i) ω - (P[f i (W i) | 𝒟]) ω) ^ 2
          + ∑ i, |(Var[Y i (!W i); P | 𝒟]) ω|) := by
  sorry

variable {P f ε} {K : Matrix (Fin n × Bool) (Fin n × Bool) ℝ} {σ : Bool → ℝ≥0}

/-- **Gaussian process posterior mean.** In the multi-task Gaussian process model with positive
noise standard deviations, the conditional expectation of the latent value `f_w(Xᵢ)` given the
data is, almost surely, `K_θ(x)ᵀ (K_θ(X, X) + Σ)⁻¹ Y^(W)` (line 14 of Algorithm 1). -/
theorem gaussianProcess_posteriorMean (h : IsGaussianProcessModel P f ε K σ)
    (hσ : ∀ w, 0 < σ w) (i : Fin n) (w : Bool) :
    P[f i w | 𝒟] =ᵐ[P] fun ω => gpPosteriorMean W K σ (fun j => Y j (W j) ω) (i, w) := by
  sorry

/-- **Gaussian process posterior variance of a counterfactual outcome.** In the multi-task
Gaussian process model with positive noise standard deviations, the conditional variance of the
counterfactual outcome `Yᵢ^(1-Wᵢ)` given the data is, almost surely, the constant
`gpCounterfactualVariance W K σ i`. -/
theorem gaussianProcess_counterfactualVariance (h : IsGaussianProcessModel P f ε K σ)
    (hσ : ∀ w, 0 < σ w) (i : Fin n) :
    Var[Y i (!W i); P | 𝒟] =ᵐ[P] fun _ => gpCounterfactualVariance W K σ i := by
  sorry

/-- **Theorem 2 for the multi-task Gaussian process model.** In the model of the paper, with
positive noise standard deviations, the Bayesian PEHE risk of the posterior mean estimator is,
almost surely, `1/n` times `gpEmpiricalBayesObjective W K σ` evaluated at the factual outcomes:
an explicit function of the data, the kernel matrix and the noise variances. Minimizing the
risk over the kernel and noise hyper-parameters, the theoretical criterion of Theorem 2, is
therefore minimizing `gpEmpiricalBayesObjective`. Algorithm 1 of the paper minimizes a
leave-one-out objective instead, which is not formalized. -/
theorem theorem2_gaussianProcess (h : IsGaussianProcessModel P f ε K σ) (hσ : ∀ w, 0 < σ w) :
    P[fun ω => empiricalPEHE W (fun i w => (P[f i w | 𝒟]) ω)
        (fun i => Y i (W i) ω) (fun i => Y i (!W i) ω) | 𝒟]
      =ᵐ[P] fun ω =>
        (1 / (n : ℝ)) * gpEmpiricalBayesObjective W K σ (fun i => Y i (W i) ω) := by
  sorry

end Model

/-- **The Gaussian process model is not vacuous.** For every positive semidefinite kernel matrix
`K` and all noise standard deviations `σ` there is a probability space carrying latent values
and noise variables that satisfy `IsGaussianProcessModel`. -/
theorem exists_isGaussianProcessModel {n : ℕ} (K : Matrix (Fin n × Bool) (Fin n × Bool) ℝ)
    (hK : K.PosSemidef) (σ : Bool → ℝ≥0) :
    ∃ (Ω : Type) (_ : MeasurableSpace Ω) (P : Measure Ω) (f ε : Fin n → Bool → Ω → ℝ),
      IsGaussianProcessModel P f ε K σ := by
  sorry

/-! ## Theorem 3: the multi-task prior as a regularizer -/

section Regularizer
variable {n : ℕ} {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H] (ψ : Fin n → H)
  (W : Fin n → Bool) (σ : Bool → ℝ≥0) (B : Matrix Bool Bool ℝ) (y : Fin n → ℝ)

/-- An algebraic identity between two formulas, with no condition on `B`, `σ` or `y`: the value at
`Xᵢ` of the vector `separablePosteriorMean ψ W σ B y w` is `gpPosteriorMean` for the kernel
matrix `separableKernel B ψ` of `B k`. Both sides use Mathlib's matrix inverse, which is `0`
for a singular matrix, so the identity alone does not say that either side is a posterior mean.
Both are the posterior mean of `f_w(Xᵢ)` when the factual covariance `K_θ(X, X) + Σ` is
invertible and the data follow the multi-task Gaussian process model: this is
`gaussianProcess_posteriorMean` with `K = separableKernel B ψ`, whose hypotheses (the model
`IsGaussianProcessModel` and positive noise standard deviations) make that matrix positive
definite. -/
theorem theorem3_posteriorMean (i : Fin n) (w : Bool) :
    ⟪separablePosteriorMean ψ W σ B y w, ψ i⟫
      = gpPosteriorMean W (separableKernel B ψ) σ y (i, w) := by
  sorry

/-- **Theorem 3 (multi-task priors as regularizers).** For the separable kernel
`K_θ = B k` with `B ≻ 0` and positive noise standard deviations, write
`f̂_w = separablePosteriorMean ψ W σ B y w` and `T̂ = f̂₁ - f̂₀`. In the coordinates `(f₀, T)`
(baseline, treatment effect) of the objective (8),
`∑ᵢ σ_{Wᵢ}⁻² (Yᵢ - f₀(Xᵢ) - Wᵢ T(Xᵢ))² + ‖T‖² / v_T + ‖f₀ - γ T‖² / v_m`,
the pair `(f̂₀, T̂)` minimizes it over all pairs of vectors of the feature space of `k`. The
corresponding pair of fitted potential-outcome functions is `(f̂₀, f̂₁) = (f̂₀, f̂₀ + T̂)`.
The penalties are squared norms of feature vectors; they are the RKHS norms of the paper when
`ψ` is the canonical feature map of `k` into its RKHS. -/
theorem theorem3_multiTaskRegularizer (hB : B.PosDef) (hσ : ∀ w, 0 < σ w) (f0 T : H) :
    multiTaskObjective ψ W σ B y (separablePosteriorMean ψ W σ B y false)
        (separablePosteriorMean ψ W σ B y true - separablePosteriorMean ψ W σ B y false)
      ≤ multiTaskObjective ψ W σ B y f0 T := by
  sorry

/-- **Theorem 3, uniqueness.** In the coordinates `(f₀, T)`, the pair `(f̂₀, T̂)` of
`theorem3_multiTaskRegularizer` is the only minimizer of the objective (8). -/
theorem theorem3_unique (hB : B.PosDef) (hσ : ∀ w, 0 < σ w) (f0 T : H)
    (hle : multiTaskObjective ψ W σ B y f0 T
      ≤ multiTaskObjective ψ W σ B y (separablePosteriorMean ψ W σ B y false)
          (separablePosteriorMean ψ W σ B y true - separablePosteriorMean ψ W σ B y false)) :
    f0 = separablePosteriorMean ψ W σ B y false ∧
      T = separablePosteriorMean ψ W σ B y true - separablePosteriorMean ψ W σ B y false := by
  sorry

end Regularizer

/-! ## Theorems 4, 5 and 6 in a feature space of the kernel

`Φ (i, w)` is the representation `Φ_θ(Xᵢ) u_w` of the latent value `f_w(Xᵢ)` in a real inner
product space `H`, so that the kernel matrix is `Matrix.gram ℝ Φ`. Any feature space may be
used. The norms in the statements are norms of feature vectors. For the canonical feature map of
`K_θ` into its vvRKHS they are RKHS norms. In a general Hilbert feature space the RKHS norm of
a function is the smallest norm of a vector representing it, so a function of RKHS norm at
most `B` is represented by some `β` with `‖β‖ ≤ B`, while a particular representing vector can
have a larger norm. These identifications are not formalized. -/

section FeatureSpace
variable {n : ℕ} {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
  {Ω : Type*} {mΩ : MeasurableSpace Ω} {P : Measure Ω}
  (Φ : Fin n × Bool → H) (W : Fin n → Bool) (σ : Bool → ℝ≥0)

/-- **Theorem 4 (counterfactual variance as a balancing criterion).**
`‖Var_θ[Y^(1-W) | D]‖₁ ≥ n₁ KMM_θ(P̂₁, P̂₀) + n₀ KMM_θ(P̂₀, P̂₁) + n₁ σ₀² + n₀ σ₁²`, with the
posterior variances in closed form. The noise standard deviations are strictly positive. -/
theorem theorem4_kernelMeanMatching (hσ : ∀ w, 0 < σ w) :
    (armSize W true : ℝ) * kernelMeanMatching Φ W σ true
        + (armSize W false : ℝ) * kernelMeanMatching Φ W σ false
        + (armSize W true : ℝ) * (σ false : ℝ) ^ 2 + (armSize W false : ℝ) * (σ true : ℝ) ^ 2
      ≤ ∑ i, |gpCounterfactualVariance W (Matrix.gram ℝ Φ) σ i| := by
  sorry

/-- **Theorem 4**, for the conditional variances of the counterfactual outcomes in the
multi-task Gaussian process model; the inequality holds almost surely. -/
theorem theorem4_condVar {f ε : Fin n → Bool → Ω → ℝ}
    (h : IsGaussianProcessModel P f ε (Matrix.gram ℝ Φ) σ) (hσ : ∀ w, 0 < σ w) :
    ∀ᵐ ω ∂P, (armSize W true : ℝ) * kernelMeanMatching Φ W σ true
        + (armSize W false : ℝ) * kernelMeanMatching Φ W σ false
        + (armSize W true : ℝ) * (σ false : ℝ) ^ 2 + (armSize W false : ℝ) * (σ true : ℝ) ^ 2
      ≤ ∑ i, |(Var[potentialOutcome f ε i (!W i); P |
          dataSigmaAlgebra W (potentialOutcome f ε)]) ω| := by
  sorry

/-- The infimum defining the kernel mean matching discrepancy equals the posterior variance of the
functional represented by the arm's mean counterfactual representation. This statement gives
the value of the infimum only. That the infimum is attained, at the Gaussian process
regression weights, is the supporting lemma `CMGP.IsRidgeGram.ridgeMin_eq_ridgeObjective` of
the library (`CMGP/Ridge.lean`), which the proof uses and which is not among the compared
statements. -/
theorem kernelMeanMatching_eq_posteriorVariance (hσ : ∀ w, 0 < σ w) (w : Bool) :
    kernelMeanMatching Φ W σ w = featurePosteriorVariance Φ W σ (armMeanEmbedding Φ W w) := by
  sorry

/-- In the multi-task Gaussian process model, `featurePosteriorVariance` at
`Φ_θ(Xᵢ) e = Φ (i, true) - Φ (i, false)` is the conditional variance `Var_θ[T(Xᵢ) | D]` of the
treatment effect of subject `i`, almost surely. -/
theorem gaussianProcess_effectVariance {f ε : Fin n → Bool → Ω → ℝ}
    (h : IsGaussianProcessModel P f ε (Matrix.gram ℝ Φ) σ) (hσ : ∀ w, 0 < σ w) (i : Fin n) :
    Var[fun ω => f i true ω - f i false ω; P | dataSigmaAlgebra W (potentialOutcome f ε)]
      =ᵐ[P] fun _ => featurePosteriorVariance Φ W σ (Φ (i, true) - Φ (i, false)) := by
  sorry

/-- **Theorem 5, pointwise form.** The true potential-outcomes function is represented by a
feature vector `β` with `‖β‖ ≤ B`; for the canonical feature map this is `‖f‖_{H_{K_θ}} ≤ B`.
The prior need not be correct. The factual outcomes
are `Yⱼ = ⟪β, Φ (j, W j)⟫ + εⱼ` with independent, centred, square-integrable noise of variance at
most `σ²_{Wⱼ}` (Gaussianity is not needed), where the model's noise standard deviations are
strictly positive in both arms. Then for the linear functional represented by any
`g`, the mean squared error of its posterior mean is at most `max(1, B²)` times its posterior
variance. With `g = Φ_θ(x) e` this bounds `E_ε (T̂_θ(x) - T(x))²`, the squared error against
the latent treatment effect, by `max(1, B²) Var_θ[T(x) | D]`. The bound `B` is on the norm of
the supplied vector `β`, which can exceed the RKHS norm of the function it represents. -/
theorem theorem5_pointwise [IsProbabilityMeasure P] (hσ : ∀ w, 0 < σ w) (β : H) (B : ℝ)
    (hβ : ‖β‖ ≤ B) (ε : Fin n → Ω → ℝ) (hindep : iIndepFun ε P) (hε : ∀ j, MemLp (ε j) 2 P)
    (hε0 : ∀ j, ∫ ω, ε j ω ∂P = 0) (hεvar : ∀ j, Var[ε j; P] ≤ (σ (W j) : ℝ) ^ 2) (g : H) :
    ∫ ω, (featurePosteriorMean Φ W σ (fun j => ⟪β, Φ (j, W j)⟫ + ε j ω) g - ⟪β, g⟫) ^ 2 ∂P
      ≤ max 1 (B ^ 2) * featurePosteriorVariance Φ W σ g := by
  sorry

/-- **Theorem 5, second bound.** Under the hypotheses of `theorem5_pointwise` (strictly positive
model noise standard deviations; independent, centred noise with variances at most the model's)
and equal model noise standard deviations in the two arms, the expected in-sample PEHE against
the latent treatment effects is at most
`2 max(1, B²) / n` times `‖Var_θ[Y^(1-W) | D]‖₁`. -/
theorem theorem5_inSample [IsProbabilityMeasure P] (hσ : ∀ w, 0 < σ w)
    (hσeq : σ true = σ false) (β : H) (B : ℝ) (hβ : ‖β‖ ≤ B) (ε : Fin n → Ω → ℝ)
    (hindep : iIndepFun ε P) (hε : ∀ j, MemLp (ε j) 2 P) (hε0 : ∀ j, ∫ ω, ε j ω ∂P = 0)
    (hεvar : ∀ j, Var[ε j; P] ≤ (σ (W j) : ℝ) ^ 2) :
    ∫ ω, inSamplePEHE W (Matrix.gram ℝ Φ) σ (fun j => ⟪β, Φ (j, W j)⟫ + ε j ω)
        (fun i => ⟪β, Φ (i, true)⟫ - ⟪β, Φ (i, false)⟫) ∂P
      ≤ 2 * max 1 (B ^ 2) / n * ∑ i, |gpCounterfactualVariance W (Matrix.gram ℝ Φ) σ i| := by
  sorry

end FeatureSpace

/-- **Theorem 5, first bound.** Let `φ x w` be the representation `Φ_θ(x) u_w` for every
feature `x`, with `x ↦ ⟪φ x w, v⟫` measurable for every `v` (every function of the RKHS is
measurable), let `X i` be the features of the dataset, and let `μX` be the distribution of a
test feature. Under the hypotheses of `theorem5_pointwise`, if the posterior variance of the
treatment effect is integrable, then the squared error `(T̂_θ(x) - T(x))²` is integrable for the
product of `μX` and the noise distribution, and the expectation over the noise of the PEHE (3)
of `T̂_θ` is at most `max(1, B²) ∫ Var_θ[T(x) | D] dμX(x)`. -/
theorem theorem5_population {n : ℕ} {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
    {Ω : Type*} {mΩ : MeasurableSpace Ω} {P : Measure Ω} [IsProbabilityMeasure P]
    {𝒳 : Type*} [MeasurableSpace 𝒳] (μX : Measure 𝒳) [SFinite μX] (φ : 𝒳 → Bool → H)
    (hφ : ∀ (w : Bool) (v : H), Measurable fun x => ⟪φ x w, v⟫) (X : Fin n → 𝒳)
    (W : Fin n → Bool) (σ : Bool → ℝ≥0) (hσ : ∀ w, 0 < σ w) (β : H) (B : ℝ) (hβ : ‖β‖ ≤ B)
    (ε : Fin n → Ω → ℝ) (hindep : iIndepFun ε P) (hε : ∀ j, MemLp (ε j) 2 P)
    (hε0 : ∀ j, ∫ ω, ε j ω ∂P = 0) (hεvar : ∀ j, Var[ε j; P] ≤ (σ (W j) : ℝ) ^ 2)
    (hint : Integrable (fun x => featurePosteriorVariance (fun p => φ (X p.1) p.2) W σ
      (φ x true - φ x false)) μX) :
    Integrable (fun z : 𝒳 × Ω =>
        (featurePosteriorMean (fun p => φ (X p.1) p.2) W σ
            (fun j => ⟪β, φ (X j) (W j)⟫ + ε j z.2) (φ z.1 true - φ z.1 false)
          - (⟪β, φ z.1 true⟫ - ⟪β, φ z.1 false⟫)) ^ 2) (μX.prod P) ∧
      ∫ ω, ∫ x, (featurePosteriorMean (fun p => φ (X p.1) p.2) W σ
            (fun j => ⟪β, φ (X j) (W j)⟫ + ε j ω) (φ x true - φ x false)
          - (⟪β, φ x true⟫ - ⟪β, φ x false⟫)) ^ 2 ∂μX ∂P
        ≤ max 1 (B ^ 2) * ∫ x, featurePosteriorVariance (fun p => φ (X p.1) p.2) W σ
            (φ x true - φ x false) ∂μX := by
  sorry

/-- **Theorem 6 (risk-based empirical Bayes certifies the in-sample PEHE).** Let `Θ` be a finite
set of hyper-parameters, each with its own feature space `H θ`, representation `Φ θ` and model
noise standard deviations `σ θ`, strictly positive in both arms and equal in the two arms.
Suppose every candidate represents the same
truth: the true latent values `fstar i w` are represented in the feature space of every `θ` by
some feature vector `β θ` with `‖β θ‖ ≤ B θ`. Suppose the noise variables are independent and
sub-Gaussian, and that the model noise variance `σ²_{θ,Wⱼ}` of every candidate is at least the
variance proxy of `εⱼ`. Then with probability at least `1 - δ`, simultaneously for all `θ`, the
in-sample PEHE against the latent treatment effects is at most `2 (B_θ² + 2 log(2 n |Θ| / δ)) / n` times `‖Var_θ[Y^(1-W) | D]‖₁`, which in turn is at
most the same multiple of the objective of Theorem 2 (factual squared error plus
counterfactual variance, `gpEmpiricalBayesObjective`). Since the event does not depend on `θ`,
the bound holds at any hyper-parameter selected from the data, in particular at a minimizer of
that objective. It says nothing about the leave-one-out objective that Algorithm 1 of the
paper minimizes. This statement is not in the paper; it was developed during the
formalization. -/
theorem theorem6_selectionGuarantee {n : ℕ} {Ω : Type*} {mΩ : MeasurableSpace Ω}
    {P : Measure Ω} [IsProbabilityMeasure P] {Θ : Type*} [Fintype Θ] {H : Θ → Type*}
    [∀ θ, NormedAddCommGroup (H θ)] [∀ θ, InnerProductSpace ℝ (H θ)]
    (Φ : ∀ θ, Fin n × Bool → H θ) (W : Fin n → Bool) (σ : Θ → Bool → ℝ≥0)
    (hσ : ∀ θ w, 0 < σ θ w) (hσeq : ∀ θ, σ θ true = σ θ false)
    (fstar : Fin n → Bool → ℝ) (β : ∀ θ, H θ) (B : Θ → ℝ) (hβ : ∀ θ, ‖β θ‖ ≤ B θ)
    (hf : ∀ θ i w, ⟪β θ, Φ θ (i, w)⟫ = fstar i w)
    (ε : Fin n → Ω → ℝ) (hindep : iIndepFun ε P) (c : Fin n → ℝ≥0)
    (hsub : ∀ j, HasSubgaussianMGF (ε j) (c j) P)
    (hc : ∀ θ j, (c j : ℝ) ≤ (σ θ (W j) : ℝ) ^ 2) {δ : ℝ} (hδ : 0 < δ) (hδ1 : δ ≤ 1) :
    1 - δ ≤ P.real {ω | ∀ θ,
      inSamplePEHE W (Matrix.gram ℝ (Φ θ)) (σ θ) (fun j => fstar j (W j) + ε j ω)
          (fun i => fstar i true - fstar i false)
        ≤ 2 * (B θ ^ 2 + 2 * Real.log (2 * n * Fintype.card Θ / δ)) / n
          * ∑ i, |gpCounterfactualVariance W (Matrix.gram ℝ (Φ θ)) (σ θ) i| ∧
      2 * (B θ ^ 2 + 2 * Real.log (2 * n * Fintype.card Θ / δ)) / n
          * ∑ i, |gpCounterfactualVariance W (Matrix.gram ℝ (Φ θ)) (σ θ) i|
        ≤ 2 * (B θ ^ 2 + 2 * Real.log (2 * n * Fintype.card Θ / δ)) / n
          * gpEmpiricalBayesObjective W (Matrix.gram ℝ (Φ θ)) (σ θ)
              (fun j => fstar j (W j) + ε j ω)} := by
  sorry

/-- **Theorem 6 at the risk-based empirical Bayes choice.** Under the hypotheses of
`theorem6_selectionGuarantee` with a common norm bound `B`, with probability at least `1 - δ`
every hyper-parameter `θ̂` that minimizes the theoretical criterion of Theorem 2 (factual
squared error plus counterfactual variance, `gpEmpiricalBayesObjective`) on the observed data
has in-sample PEHE at most `2 (B² + 2 log(2 n |Θ| / δ)) / n` times the minimum of that
criterion: among the bounds certified for the candidates, the selected one is the smallest.
The guarantee is for minimizers of this criterion, not of the leave-one-out objective used by
Algorithm 1 of the paper. -/
theorem theorem6_minimizer {n : ℕ} {Ω : Type*} {mΩ : MeasurableSpace Ω}
    {P : Measure Ω} [IsProbabilityMeasure P] {Θ : Type*} [Fintype Θ] {H : Θ → Type*}
    [∀ θ, NormedAddCommGroup (H θ)] [∀ θ, InnerProductSpace ℝ (H θ)]
    (Φ : ∀ θ, Fin n × Bool → H θ) (W : Fin n → Bool) (σ : Θ → Bool → ℝ≥0)
    (hσ : ∀ θ w, 0 < σ θ w) (hσeq : ∀ θ, σ θ true = σ θ false)
    (fstar : Fin n → Bool → ℝ) (β : ∀ θ, H θ) (B : ℝ) (hβ : ∀ θ, ‖β θ‖ ≤ B)
    (hf : ∀ θ i w, ⟪β θ, Φ θ (i, w)⟫ = fstar i w)
    (ε : Fin n → Ω → ℝ) (hindep : iIndepFun ε P) (c : Fin n → ℝ≥0)
    (hsub : ∀ j, HasSubgaussianMGF (ε j) (c j) P)
    (hc : ∀ θ j, (c j : ℝ) ≤ (σ θ (W j) : ℝ) ^ 2) {δ : ℝ} (hδ : 0 < δ) (hδ1 : δ ≤ 1) :
    1 - δ ≤ P.real {ω | ∀ θhat,
      (∀ θ, gpEmpiricalBayesObjective W (Matrix.gram ℝ (Φ θhat)) (σ θhat)
            (fun j => fstar j (W j) + ε j ω)
          ≤ gpEmpiricalBayesObjective W (Matrix.gram ℝ (Φ θ)) (σ θ)
            (fun j => fstar j (W j) + ε j ω)) →
      ∀ θ, inSamplePEHE W (Matrix.gram ℝ (Φ θhat)) (σ θhat) (fun j => fstar j (W j) + ε j ω)
          (fun i => fstar i true - fstar i false)
        ≤ 2 * (B ^ 2 + 2 * Real.log (2 * n * Fintype.card Θ / δ)) / n
          * gpEmpiricalBayesObjective W (Matrix.gram ℝ (Φ θ)) (σ θ)
              (fun j => fstar j (W j) + ε j ω)} := by
  sorry

/-- Centred Gaussian noise with variance `v` satisfies the noise hypothesis of Theorem 6 with
variance proxy `v`. -/
theorem gaussianNoise_hasSubgaussianMGF {Ω : Type*} {mΩ : MeasurableSpace Ω} {P : Measure Ω}
    {X : Ω → ℝ} {v : ℝ≥0} (hX : HasLaw X (gaussianReal 0 v) P) : HasSubgaussianMGF X v P := by
  sorry

end CMGP
