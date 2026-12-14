module

public import CMGP.Frequentist
public import Mathlib.MeasureTheory.Integral.Prod
public import Mathlib.Probability.Distributions.Gaussian.Real

public section

/-!
# Theorems 5 and 6 for the multi-task Gaussian process estimate

The abstract bounds of `CMGP.Frequentist` are specialised to the feature-space form of the
Gaussian process posterior, and combined with a union bound over a finite set of
hyper-parameters.
-/

namespace CMGP

open MeasureTheory ProbabilityTheory Matrix
open scoped NNReal RealInnerProductSpace

variable {n : ℕ} {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
  {Ω : Type*} {mΩ : MeasurableSpace Ω} {P : Measure Ω}

section Deterministic

variable (Φ : Fin n × Bool → H) (W : Fin n → Bool) (σ : Bool → ℝ≥0)

theorem featurePosteriorMean_sub (y : Fin n → ℝ) (x z : H) :
    featurePosteriorMean Φ W σ y (x - z)
      = featurePosteriorMean Φ W σ y x - featurePosteriorMean Φ W σ y z := by
  have hfun : (fun j => ⟪x - z, Φ (j, W j)⟫)
      = (fun j => ⟪x, Φ (j, W j)⟫) - fun j => ⟪z, Φ (j, W j)⟫ := by
    funext j
    simp [inner_sub_left]
  simp only [featurePosteriorMean, hfun, sub_dotProduct]

/-- The error of the estimated treatment effect of subject `i` is the error of the posterior
mean of the functional represented by `Φ (i, true) - Φ (i, false)`. -/
theorem ite_error_eq (y : Fin n → ℝ) (β : H) (i : Fin n) :
    gpPosteriorMean W (Matrix.gram ℝ Φ) σ y (i, true)
        - gpPosteriorMean W (Matrix.gram ℝ Φ) σ y (i, false)
        - (⟪β, Φ (i, true)⟫ - ⟪β, Φ (i, false)⟫)
      = featurePosteriorMean Φ W σ y (Φ (i, true) - Φ (i, false))
        - ⟪β, Φ (i, true) - Φ (i, false)⟫ := by
  rw [gpPosteriorMean_gram, gpPosteriorMean_gram, featurePosteriorMean_sub, inner_sub_right]

/-- With equal noise variances in the two arms, the posterior variance of the treatment effect
of subject `i` is at most twice the posterior variance of the counterfactual outcome. -/
theorem featurePosteriorVariance_ite_le (hσ : ∀ w, 0 < σ w) (hσeq : σ true = σ false)
    (i : Fin n) :
    featurePosteriorVariance Φ W σ (Φ (i, true) - Φ (i, false))
      ≤ 2 * gpCounterfactualVariance W (Matrix.gram ℝ Φ) σ i := by
  have hA := isRidgeGram Φ W σ hσ
  have hself : featurePosteriorVariance Φ W σ (Φ (i, W i)) ≤ (σ (W i) : ℝ) ^ 2 :=
    hA.ridgeMin_self_le i
  have hsub : featurePosteriorVariance Φ W σ (Φ (i, true) - Φ (i, false))
      ≤ 2 * featurePosteriorVariance Φ W σ (Φ (i, true))
        + 2 * featurePosteriorVariance Φ W σ (Φ (i, false)) := hA.ridgeMin_sub_le _ _
  have hσ' : (σ true : ℝ) ^ 2 = (σ false : ℝ) ^ 2 := by rw [hσeq]
  rw [gpCounterfactualVariance_gram]
  cases hW : W i
  · rw [hW] at hself
    simp only [Bool.not_false]
    linarith
  · rw [hW] at hself
    simp only [Bool.not_true]
    linarith

/-- Deterministic step of Theorems 5 and 6: pointwise control of the squared errors by the
posterior variances gives control of the in-sample PEHE by the counterfactual variances. -/
theorem inSamplePEHE_le_of_forall_sq_error_le (hσ : ∀ w, 0 < σ w) (hσeq : σ true = σ false)
    (β : H) (y : Fin n → ℝ) {C : ℝ} (hC : 0 ≤ C)
    (herr : ∀ i, (featurePosteriorMean Φ W σ y (Φ (i, true) - Φ (i, false))
        - ⟪β, Φ (i, true) - Φ (i, false)⟫) ^ 2
      ≤ C * featurePosteriorVariance Φ W σ (Φ (i, true) - Φ (i, false))) :
    inSamplePEHE W (Matrix.gram ℝ Φ) σ y (fun i => ⟪β, Φ (i, true)⟫ - ⟪β, Φ (i, false)⟫)
      ≤ 2 * C / n * ∑ i, |gpCounterfactualVariance W (Matrix.gram ℝ Φ) σ i| := by
  have hterm : ∀ i, (gpPosteriorMean W (Matrix.gram ℝ Φ) σ y (i, true)
        - gpPosteriorMean W (Matrix.gram ℝ Φ) σ y (i, false)
        - (⟪β, Φ (i, true)⟫ - ⟪β, Φ (i, false)⟫)) ^ 2
      ≤ 2 * C * |gpCounterfactualVariance W (Matrix.gram ℝ Φ) σ i| := by
    intro i
    rw [ite_error_eq]
    refine (herr i).trans ?_
    have h1 := featurePosteriorVariance_ite_le Φ W σ hσ hσeq i
    have h2 := le_abs_self (gpCounterfactualVariance W (Matrix.gram ℝ Φ) σ i)
    nlinarith
  have hsum := Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => hterm i
  rw [← Finset.mul_sum] at hsum
  unfold inSamplePEHE
  calc (1 / (n : ℝ)) * ∑ i, (gpPosteriorMean W (Matrix.gram ℝ Φ) σ y (i, true)
        - gpPosteriorMean W (Matrix.gram ℝ Φ) σ y (i, false)
        - (⟪β, Φ (i, true)⟫ - ⟪β, Φ (i, false)⟫)) ^ 2
      ≤ (1 / (n : ℝ)) * (2 * C * ∑ i, |gpCounterfactualVariance W (Matrix.gram ℝ Φ) σ i|) :=
        mul_le_mul_of_nonneg_left hsum (by positivity)
    _ = _ := by ring

/-- The objective of Theorem 2 dominates its variance term. -/
theorem sum_abs_gpCounterfactualVariance_le_objective
    (K : Matrix (Fin n × Bool) (Fin n × Bool) ℝ) (y : Fin n → ℝ) :
    ∑ i, |gpCounterfactualVariance W K σ i| ≤ gpEmpiricalBayesObjective W K σ y :=
  le_add_of_nonneg_left (Finset.sum_nonneg fun _ _ => sq_nonneg _)

end Deterministic

section Expectation

variable [IsProbabilityMeasure P] (Φ : Fin n × Bool → H) (W : Fin n → Bool) (σ : Bool → ℝ≥0)

/-- **Theorem 5, pointwise form.** -/
theorem integral_sq_featurePosteriorMean_sub_le (hσ : ∀ w, 0 < σ w) (β : H) {B : ℝ}
    (hβ : ‖β‖ ≤ B) (ε : Fin n → Ω → ℝ) (hindep : iIndepFun ε P) (hε : ∀ j, MemLp (ε j) 2 P)
    (hε0 : ∀ j, ∫ ω, ε j ω ∂P = 0) (hεvar : ∀ j, Var[ε j; P] ≤ (σ (W j) : ℝ) ^ 2) (g : H) :
    ∫ ω, (featurePosteriorMean Φ W σ (fun j => ⟪β, Φ (j, W j)⟫ + ε j ω) g - ⟪β, g⟫) ^ 2 ∂P
      ≤ max 1 (B ^ 2) * featurePosteriorVariance Φ W σ g :=
  (isRidgeGram Φ W σ hσ).integral_sq_error_le g β ε hβ hindep hε hε0 hεvar

/-- **Theorem 5, first bound**, integrated over a distribution of test points. -/
theorem integral_integral_sq_featurePosteriorMean_sub_le {𝒳 : Type*} [MeasurableSpace 𝒳]
    (μX : Measure 𝒳) (g : 𝒳 → H) (hσ : ∀ w, 0 < σ w) (β : H) {B : ℝ}
    (hβ : ‖β‖ ≤ B) (ε : Fin n → Ω → ℝ) (hindep : iIndepFun ε P) (hε : ∀ j, MemLp (ε j) 2 P)
    (hε0 : ∀ j, ∫ ω, ε j ω ∂P = 0) (hεvar : ∀ j, Var[ε j; P] ≤ (σ (W j) : ℝ) ^ 2)
    (hint : Integrable (fun x => featurePosteriorVariance Φ W σ (g x)) μX) :
    ∫ x, ∫ ω, (featurePosteriorMean Φ W σ (fun j => ⟪β, Φ (j, W j)⟫ + ε j ω) (g x)
        - ⟪β, g x⟫) ^ 2 ∂P ∂μX
      ≤ max 1 (B ^ 2) * ∫ x, featurePosteriorVariance Φ W σ (g x) ∂μX := by
  rw [← integral_const_mul]
  exact integral_mono_of_nonneg (ae_of_all _ fun x => integral_nonneg fun ω => sq_nonneg _)
    (hint.const_mul _) (ae_of_all _ fun x =>
      integral_sq_featurePosteriorMean_sub_le Φ W σ hσ β hβ ε hindep hε hε0 hεvar (g x))

/-- **Theorem 5, first bound**, with the expectation over the noise outside the integral over
the test point. If the functionals `x ↦ ⟪g x, v⟫` are measurable, the squared error is
integrable for the product of `μX` and the noise distribution, so the two orders of
integration agree. -/
theorem integrable_and_integral_integral_sq_featurePosteriorMean_sub_le {𝒳 : Type*}
    [MeasurableSpace 𝒳] (μX : Measure 𝒳) [SFinite μX] (g : 𝒳 → H)
    (hg : ∀ v : H, Measurable fun x => ⟪g x, v⟫) (hσ : ∀ w, 0 < σ w) (β : H) {B : ℝ}
    (hβ : ‖β‖ ≤ B) (ε : Fin n → Ω → ℝ) (hindep : iIndepFun ε P) (hε : ∀ j, MemLp (ε j) 2 P)
    (hε0 : ∀ j, ∫ ω, ε j ω ∂P = 0) (hεvar : ∀ j, Var[ε j; P] ≤ (σ (W j) : ℝ) ^ 2)
    (hint : Integrable (fun x => featurePosteriorVariance Φ W σ (g x)) μX) :
    Integrable (fun z : 𝒳 × Ω =>
        (featurePosteriorMean Φ W σ (fun j => ⟪β, Φ (j, W j)⟫ + ε j z.2) (g z.1)
          - ⟪β, g z.1⟫) ^ 2) (μX.prod P) ∧
      ∫ ω, ∫ x, (featurePosteriorMean Φ W σ (fun j => ⟪β, Φ (j, W j)⟫ + ε j ω) (g x)
          - ⟪β, g x⟫) ^ 2 ∂μX ∂P
        ≤ max 1 (B ^ 2) * ∫ x, featurePosteriorVariance Φ W σ (g x) ∂μX := by
  have hA := isRidgeGram Φ W σ hσ
  have hbound := fun x => integral_sq_featurePosteriorMean_sub_le Φ W σ hσ β hβ ε hindep hε hε0
    hεvar (g x)
  have hmeas : AEStronglyMeasurable (fun z : 𝒳 × Ω =>
      (featurePosteriorMean Φ W σ (fun j => ⟪β, Φ (j, W j)⟫ + ε j z.2) (g z.1)
        - ⟪β, g z.1⟫) ^ 2) (μX.prod P) := by
    have hε' : ∀ l, AEMeasurable (fun z : 𝒳 × Ω => ε l z.2) (μX.prod P) := fun l =>
      (hε l).aestronglyMeasurable.aemeasurable.comp_snd
    have hk : ∀ v : H, AEMeasurable (fun z : 𝒳 × Ω => ⟪g z.1, v⟫) (μX.prod P) := fun v =>
      ((hg v).comp measurable_fst).aemeasurable
    have hβg : AEMeasurable (fun z : 𝒳 × Ω => ⟪β, g z.1⟫) (μX.prod P) := by
      simp_rw [real_inner_comm (g _) β]
      exact hk β
    refine AEMeasurable.aestronglyMeasurable ?_
    simp only [featurePosteriorMean, dotProduct, mulVec]
    refine ((Finset.aemeasurable_fun_sum _ fun j _ => (hk _).mul
      (Finset.aemeasurable_fun_sum _ fun l _ => ((hε' l).const_add _).const_mul _)).sub hβg).pow_const 2
  have hprod : Integrable (fun z : 𝒳 × Ω =>
      (featurePosteriorMean Φ W σ (fun j => ⟪β, Φ (j, W j)⟫ + ε j z.2) (g z.1)
        - ⟪β, g z.1⟫) ^ 2) (μX.prod P) := by
    refine (integrable_prod_iff hmeas).2 ⟨ae_of_all _ fun x => hA.integrable_sq_error (g x) β ε hε,
      (hint.const_mul (max 1 (B ^ 2))).mono' hmeas.norm.integral_prod_right'
        (ae_of_all _ fun x => ?_)⟩
    have hnn : 0 ≤ ∫ ω, ‖(featurePosteriorMean Φ W σ (fun j => ⟪β, Φ (j, W j)⟫ + ε j ω) (g x)
        - ⟪β, g x⟫) ^ 2‖ ∂P := integral_nonneg fun ω => norm_nonneg _
    rw [Real.norm_of_nonneg hnn]
    simp only [Real.norm_of_nonneg (sq_nonneg _)]
    exact hbound x
  refine ⟨hprod, ?_⟩
  rw [← integral_integral_swap (f := fun x ω =>
    (featurePosteriorMean Φ W σ (fun j => ⟪β, Φ (j, W j)⟫ + ε j ω) (g x) - ⟪β, g x⟫) ^ 2) hprod]
  exact integral_integral_sq_featurePosteriorMean_sub_le Φ W σ μX g hσ β hβ ε hindep hε hε0 hεvar
    hint

/-- **Theorem 5, first bound**, for a feature map on the whole feature space. -/
theorem integrable_and_integral_integral_sq_effect_error_le {𝒳 : Type*} [MeasurableSpace 𝒳]
    (μX : Measure 𝒳) [SFinite μX] (φ : 𝒳 → Bool → H)
    (hφ : ∀ (w : Bool) (v : H), Measurable fun x => ⟪φ x w, v⟫) (X : Fin n → 𝒳)
    (hσ : ∀ w, 0 < σ w) (β : H) {B : ℝ} (hβ : ‖β‖ ≤ B)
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
  have h := integrable_and_integral_integral_sq_featurePosteriorMean_sub_le (P := P)
    (fun p : Fin n × Bool => φ (X p.1) p.2) W σ μX (fun x => φ x true - φ x false)
    (fun v => by simp only [inner_sub_left]; exact (hφ true v).sub (hφ false v))
    hσ β hβ ε hindep hε hε0 hεvar hint
  simpa only [inner_sub_right] using h

/-- **Theorem 5, second bound.** -/
theorem integral_inSamplePEHE_le (hσ : ∀ w, 0 < σ w) (hσeq : σ true = σ false) (β : H)
    {B : ℝ} (hβ : ‖β‖ ≤ B) (ε : Fin n → Ω → ℝ) (hindep : iIndepFun ε P)
    (hε : ∀ j, MemLp (ε j) 2 P) (hε0 : ∀ j, ∫ ω, ε j ω ∂P = 0)
    (hεvar : ∀ j, Var[ε j; P] ≤ (σ (W j) : ℝ) ^ 2) :
    ∫ ω, inSamplePEHE W (Matrix.gram ℝ Φ) σ (fun j => ⟪β, Φ (j, W j)⟫ + ε j ω)
        (fun i => ⟪β, Φ (i, true)⟫ - ⟪β, Φ (i, false)⟫) ∂P
      ≤ 2 * max 1 (B ^ 2) / n * ∑ i, |gpCounterfactualVariance W (Matrix.gram ℝ Φ) σ i| := by
  have hA := isRidgeGram Φ W σ hσ
  have hfun : (fun ω => inSamplePEHE W (Matrix.gram ℝ Φ) σ (fun j => ⟪β, Φ (j, W j)⟫ + ε j ω)
        (fun i => ⟪β, Φ (i, true)⟫ - ⟪β, Φ (i, false)⟫))
      = fun ω => (1 / (n : ℝ)) * ∑ i, (featurePosteriorMean Φ W σ
          (fun j => ⟪β, Φ (j, W j)⟫ + ε j ω) (Φ (i, true) - Φ (i, false))
          - ⟪β, Φ (i, true) - Φ (i, false)⟫) ^ 2 := by
    funext ω
    simp only [inSamplePEHE, ite_error_eq]
  have hint : ∀ i ∈ Finset.univ, Integrable (fun ω => (featurePosteriorMean Φ W σ
      (fun j => ⟪β, Φ (j, W j)⟫ + ε j ω) (Φ (i, true) - Φ (i, false))
      - ⟪β, Φ (i, true) - Φ (i, false)⟫) ^ 2) P := fun i _ =>
    hA.integrable_sq_error (Φ (i, true) - Φ (i, false)) β ε hε
  have hterm : ∀ i, ∫ ω, (featurePosteriorMean Φ W σ
        (fun j => ⟪β, Φ (j, W j)⟫ + ε j ω) (Φ (i, true) - Φ (i, false))
        - ⟪β, Φ (i, true) - Φ (i, false)⟫) ^ 2 ∂P
      ≤ 2 * max 1 (B ^ 2) * |gpCounterfactualVariance W (Matrix.gram ℝ Φ) σ i| := by
    intro i
    refine (integral_sq_featurePosteriorMean_sub_le Φ W σ hσ β hβ ε hindep hε hε0 hεvar _).trans ?_
    have h1 := featurePosteriorVariance_ite_le Φ W σ hσ hσeq i
    have h2 := le_abs_self (gpCounterfactualVariance W (Matrix.gram ℝ Φ) σ i)
    have h3 : (0 : ℝ) ≤ max 1 (B ^ 2) := le_trans zero_le_one (le_max_left _ _)
    nlinarith
  have hsum := Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => hterm i
  rw [← Finset.mul_sum] at hsum
  rw [hfun, integral_const_mul, integral_finsetSum _ hint]
  calc (1 / (n : ℝ)) * ∑ i, ∫ ω, (featurePosteriorMean Φ W σ
          (fun j => ⟪β, Φ (j, W j)⟫ + ε j ω) (Φ (i, true) - Φ (i, false))
          - ⟪β, Φ (i, true) - Φ (i, false)⟫) ^ 2 ∂P
      ≤ (1 / (n : ℝ)) * (2 * max 1 (B ^ 2)
          * ∑ i, |gpCounterfactualVariance W (Matrix.gram ℝ Φ) σ i|) :=
        mul_le_mul_of_nonneg_left hsum (by positivity)
    _ = _ := by ring

end Expectation

/-- Centred Gaussian noise with variance `v` is sub-Gaussian with variance proxy `v`. -/
theorem hasSubgaussianMGF_of_hasLaw_gaussianReal {X : Ω → ℝ} {v : ℝ≥0}
    (hX : HasLaw X (gaussianReal 0 v) P) : HasSubgaussianMGF X v P where
  integrable_exp_mul t := by
    have h := integrable_exp_mul_gaussianReal (μ := 0) (v := v) t
    rw [← hX.map_eq] at h
    exact (integrable_map_measure (by fun_prop) hX.aemeasurable).1 h
  mgf_le t := by
    rw [mgf_gaussianReal hX t]
    simp

end CMGP
