module

public import CMGP.GaussianDefs
public import CMGP.GaussianConditioning
public import Mathlib.Probability.Distributions.Gaussian.HasGaussianLaw.Basic
public import CMGP.Model
public import Mathlib.Algebra.Order.Star.Real
public import Mathlib.LinearAlgebra.Matrix.PosDef
public import Mathlib.Probability.Distributions.Gaussian.Real

public section

/-!
# Theorem 2 in closed form for the multi-task Gaussian process model

We derive the Gaussian process regression equations for the model `IsGaussianProcessModel` and
substitute them into the conditional-expectation form of Theorem 2.
-/

namespace CMGP

open MeasureTheory ProbabilityTheory Matrix
open scoped NNReal

variable {n : ℕ} {Ω : Type*} {mΩ : MeasurableSpace Ω} {P : Measure Ω}
  {f ε : Fin n → Bool → Ω → ℝ} {K : Matrix (Fin n × Bool) (Fin n × Bool) ℝ} {σ : Bool → ℝ≥0}

namespace IsGaussianProcessModel

variable (h : IsGaussianProcessModel P f ε K σ)
include h

theorem isProbabilityMeasure : IsProbabilityMeasure P := h.hasGaussianLaw_f.isProbabilityMeasure

theorem memLp_f (i : Fin n) (w : Bool) : MemLp (f i w) 2 P :=
  (h.hasGaussianLaw_f.eval (i, w)).memLp_two

theorem hasGaussianLaw_ε : HasGaussianLaw (fun ω (p : Fin n × Bool) => ε p.1 p.2 ω) P :=
  h.iIndepFun_ε.hasGaussianLaw fun p => (h.hasLaw_ε p.1 p.2).hasGaussianLaw

theorem memLp_ε (i : Fin n) (w : Bool) : MemLp (ε i w) 2 P :=
  (h.hasLaw_ε i w).hasGaussianLaw.memLp_two

theorem integral_ε (i : Fin n) (w : Bool) : ∫ ω, ε i w ω ∂P = 0 :=
  (h.hasLaw_ε i w).integral_eq.trans integral_id_gaussianReal

theorem variance_ε (i : Fin n) (w : Bool) : Var[ε i w; P] = (σ w : ℝ) ^ 2 := by
  rw [(h.hasLaw_ε i w).variance_eq, variance_id_gaussianReal]
  push_cast
  rfl

theorem covariance_ε (i : Fin n) (w : Bool) (j : Fin n) (v : Bool) :
    cov[ε i w, ε j v; P] = if (i, w) = (j, v) then (σ w : ℝ) ^ 2 else 0 := by
  have := h.isProbabilityMeasure
  split_ifs with hp
  · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hp
    rw [covariance_self (h.measurable_ε i w).aemeasurable, h.variance_ε]
  · exact (h.iIndepFun_ε.indepFun hp).covariance_eq_zero (h.memLp_ε i w) (h.memLp_ε j v)

theorem covariance_f_ε (i : Fin n) (w : Bool) (j : Fin n) (v : Bool) :
    cov[f i w, ε j v; P] = 0 := by
  have := h.isProbabilityMeasure
  exact (h.indepFun_f_ε.comp (measurable_pi_apply (i, w))
    (measurable_pi_apply (j, v))).covariance_eq_zero (h.memLp_f i w) (h.memLp_ε j v)

theorem measurable_Y (i : Fin n) (w : Bool) : Measurable (potentialOutcome f ε i w) :=
  (h.measurable_f i w).add (h.measurable_ε i w)

theorem memLp_Y (i : Fin n) (w : Bool) : MemLp (potentialOutcome f ε i w) 2 P :=
  (h.memLp_f i w).add (h.memLp_ε i w)

theorem integral_Y (i : Fin n) (w : Bool) : ∫ ω, potentialOutcome f ε i w ω ∂P = 0 := by
  have := h.isProbabilityMeasure
  have h1 : ∫ ω, potentialOutcome f ε i w ω ∂P = ∫ ω, f i w ω ∂P + ∫ ω, ε i w ω ∂P :=
    integral_add ((h.memLp_f i w).integrable one_le_two) ((h.memLp_ε i w).integrable one_le_two)
  rw [h1, h.integral_f, h.integral_ε, add_zero]

theorem covariance_f_Y (i : Fin n) (w : Bool) (j : Fin n) (v : Bool) :
    cov[f i w, potentialOutcome f ε j v; P] = K (i, w) (j, v) := by
  have := h.isProbabilityMeasure
  have h1 : cov[f i w, potentialOutcome f ε j v; P] = cov[f i w, f j v; P] + cov[f i w, ε j v; P] :=
    covariance_add_right (h.memLp_f i w) (h.memLp_f j v) (h.memLp_ε j v)
  rw [h1, h.covariance_f, h.covariance_f_ε, add_zero]

theorem covariance_ε_Y (i : Fin n) (w : Bool) (j : Fin n) (v : Bool) :
    cov[ε i w, potentialOutcome f ε j v; P] = if (i, w) = (j, v) then (σ w : ℝ) ^ 2 else 0 := by
  have := h.isProbabilityMeasure
  have h1 : cov[ε i w, potentialOutcome f ε j v; P] = cov[ε i w, f j v; P] + cov[ε i w, ε j v; P] :=
    covariance_add_right (h.memLp_ε i w) (h.memLp_f j v) (h.memLp_ε j v)
  rw [h1, covariance_comm, h.covariance_f_ε, zero_add, h.covariance_ε]

theorem covariance_Y_Y (i : Fin n) (w : Bool) (j : Fin n) (v : Bool) :
    cov[potentialOutcome f ε i w, potentialOutcome f ε j v; P]
      = K (i, w) (j, v) + if (i, w) = (j, v) then (σ w : ℝ) ^ 2 else 0 := by
  have := h.isProbabilityMeasure
  have h1 : cov[potentialOutcome f ε i w, potentialOutcome f ε j v; P]
      = cov[f i w, potentialOutcome f ε j v; P] + cov[ε i w, potentialOutcome f ε j v; P] :=
    covariance_add_left (h.memLp_f i w) (h.memLp_ε i w) (h.memLp_Y j v)
  rw [h1, h.covariance_f_Y, h.covariance_ε_Y]

theorem hasGaussianLaw_joint :
    HasGaussianLaw (fun ω => ((fun p : Fin n × Bool => f p.1 p.2 ω),
      (fun p : Fin n × Bool => ε p.1 p.2 ω))) P :=
  h.indepFun_f_ε.hasGaussianLaw h.hasGaussianLaw_f h.hasGaussianLaw_ε

/-- Any continuous linear functional of the latent values and the noise is jointly Gaussian with
the vector of factual outcomes. -/
theorem hasGaussianLaw_pair (W : Fin n → Bool)
    (ℓ : ((Fin n × Bool → ℝ) × (Fin n × Bool → ℝ)) →L[ℝ] ℝ) :
    HasGaussianLaw (fun ω => (ℓ (fun p => f p.1 p.2 ω, fun p => ε p.1 p.2 ω),
      fun j => potentialOutcome f ε j (W j) ω)) P := by
  let L : ((Fin n × Bool → ℝ) × (Fin n × Bool → ℝ)) →L[ℝ] (ℝ × (Fin n → ℝ)) :=
    ℓ.prod (ContinuousLinearMap.pi fun j =>
      (ContinuousLinearMap.proj (j, W j)).comp (ContinuousLinearMap.fst ℝ _ _)
        + (ContinuousLinearMap.proj (j, W j)).comp (ContinuousLinearMap.snd ℝ _ _))
  have hL := h.hasGaussianLaw_joint.map_fun L
  have hfun : (fun ω => L (fun p => f p.1 p.2 ω, fun p => ε p.1 p.2 ω))
      = fun ω => (ℓ (fun p => f p.1 p.2 ω, fun p => ε p.1 p.2 ω),
        fun j => potentialOutcome f ε j (W j) ω) := by
    funext ω
    simp [L, potentialOutcome]
  rwa [hfun] at hL

theorem hasGaussianLaw_f_pair (W : Fin n → Bool) (i : Fin n) (w : Bool) :
    HasGaussianLaw (fun ω => (f i w ω, fun j => potentialOutcome f ε j (W j) ω)) P := by
  simpa using h.hasGaussianLaw_pair W
    ((ContinuousLinearMap.proj (i, w)).comp (ContinuousLinearMap.fst ℝ _ _))

theorem hasGaussianLaw_ε_pair (W : Fin n → Bool) (i : Fin n) (w : Bool) :
    HasGaussianLaw (fun ω => (ε i w ω, fun j => potentialOutcome f ε j (W j) ω)) P := by
  simpa using h.hasGaussianLaw_pair W
    ((ContinuousLinearMap.proj (i, w)).comp (ContinuousLinearMap.snd ℝ _ _))

theorem hasGaussianLaw_Y_pair (W : Fin n → Bool) (i : Fin n) (w : Bool) :
    HasGaussianLaw (fun ω => (potentialOutcome f ε i w ω,
      fun j => potentialOutcome f ε j (W j) ω)) P := by
  refine (h.hasGaussianLaw_pair W
    ((ContinuousLinearMap.proj (i, w)).comp (ContinuousLinearMap.fst ℝ _ _)
      + (ContinuousLinearMap.proj (i, w)).comp (ContinuousLinearMap.snd ℝ _ _))).congr
    (ae_of_all _ fun ω => ?_)
  simp [potentialOutcome]

/-- The matrix `factualCovariance` is the covariance matrix of the factual outcomes. -/
theorem factualCovariance_apply (W : Fin n → Bool) (j l : Fin n) :
    factualCovariance W K σ j l
      = cov[potentialOutcome f ε j (W j), potentialOutcome f ε l (W l); P] := by
  rw [h.covariance_Y_Y]
  by_cases hjl : j = l
  · subst hjl
    simp [factualCovariance]
  · have : (j, W j) ≠ (l, W l) := fun hp => hjl (Prod.mk.inj hp).1
    simp [factualCovariance, hjl, this]

theorem factualCovariance_symm (W : Fin n → Bool) (j l : Fin n) :
    factualCovariance W K σ j l = factualCovariance W K σ l j := by
  rw [h.factualCovariance_apply, h.factualCovariance_apply, covariance_comm]

/-- The covariance matrix of the factual outcomes is positive definite when the noise variances
are positive. -/
theorem posDef_factualCovariance (hσ : ∀ w, 0 < σ w) (W : Fin n → Bool) :
    (factualCovariance W K σ).PosDef := by
  have := h.isProbabilityMeasure
  have hA : factualCovariance W K σ = (Matrix.of fun j l => K (j, W j) (l, W l))
      + Matrix.diagonal fun j => (σ (W j) : ℝ) ^ 2 := by
    ext j l
    simp [factualCovariance, Matrix.diagonal_apply]
  rw [hA]
  refine Matrix.PosDef.posSemidef_add ?_ (Matrix.PosDef.diagonal fun j => ?_)
  · refine Matrix.PosSemidef.of_dotProduct_mulVec_nonneg ?_ fun x => ?_
    · ext j l
      simp only [Matrix.conjTranspose_apply, Matrix.of_apply, star_trivial]
      rw [← h.covariance_f, ← h.covariance_f, covariance_comm]
    · have hx2 : ∀ j, MemLp (fun ω => x j * f j (W j) ω) 2 P := fun j =>
        (h.memLp_f j (W j)).const_mul (x j)
      have hmeas : Measurable fun ω => ∑ j, x j * f j (W j) ω :=
        Finset.measurable_sum _ fun j _ => (h.measurable_f j (W j)).const_mul (x j)
      have hvar : Var[fun ω => ∑ j, x j * f j (W j) ω; P]
          = ∑ j, ∑ l, x j * (x l * K (j, W j) (l, W l)) := by
        rw [← covariance_self hmeas.aemeasurable, covariance_fun_sum_fun_sum hx2 hx2]
        simp_rw [covariance_const_mul_left, covariance_const_mul_right, h.covariance_f]
      have hquad : star x ⬝ᵥ ((Matrix.of fun j l => K (j, W j) (l, W l)) *ᵥ x)
          = ∑ j, ∑ l, x j * (x l * K (j, W j) (l, W l)) := by
        simp only [dotProduct, mulVec, Matrix.of_apply, star_trivial, Finset.mul_sum]
        refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun l _ => ?_
        ring
      rw [hquad, ← hvar]
      exact variance_nonneg _ _
  · have : (0 : ℝ) < σ (W j) := by exact_mod_cast hσ (W j)
    positivity

end IsGaussianProcessModel

/-- For a symmetric invertible matrix, `k ⬝ᵥ A⁻¹ *ᵥ y = (A⁻¹ *ᵥ k) ⬝ᵥ y`. -/
theorem dotProduct_inv_mulVec_comm {A : Matrix (Fin n) (Fin n) ℝ} (hA : Aᵀ = A)
    (k y : Fin n → ℝ) : k ⬝ᵥ (A⁻¹ *ᵥ y) = ∑ j, (A⁻¹ *ᵥ k) j * y j := by
  rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose, Matrix.transpose_nonsing_inv, hA]
  rfl

/-- The normal equations solved by `A⁻¹ *ᵥ k` for a symmetric invertible matrix `A`. -/
theorem normal_equations {A : Matrix (Fin n) (Fin n) ℝ} (hdet : IsUnit A.det)
    (hsymm : ∀ j l, A j l = A l j) (k : Fin n → ℝ) (j : Fin n) :
    k j = ∑ l, (A⁻¹ *ᵥ k) l * A l j := by
  have h1 : A *ᵥ (A⁻¹ *ᵥ k) = k := by
    rw [Matrix.mulVec_mulVec, Matrix.mul_nonsing_inv _ hdet, Matrix.one_mulVec]
  have h2 := congrFun h1 j
  rw [← h2]
  simp only [Matrix.mulVec, dotProduct]
  refine Finset.sum_congr rfl fun l _ => ?_
  rw [hsymm j l, mul_comm]

section Main

variable (W : Fin n → Bool)

local notation "𝒟" => dataSigmaAlgebra W (potentialOutcome f ε)
local notation "Y" => potentialOutcome f ε

/-- **Gaussian process posterior mean.** -/
theorem condExp_latent_ae_eq (h : IsGaussianProcessModel P f ε K σ) (hσ : ∀ w, 0 < σ w)
    (i : Fin n) (w : Bool) :
    P[f i w | 𝒟] =ᵐ[P] fun ω => gpPosteriorMean W K σ (fun j => Y j (W j) ω) (i, w) := by
  have := h.isProbabilityMeasure
  have hpd := h.posDef_factualCovariance hσ W
  have hdet : IsUnit (factualCovariance W K σ).det :=
    (Matrix.isUnit_iff_isUnit_det _).1 hpd.isUnit
  have hsymm := h.factualCovariance_symm W
  have hT : (factualCovariance W K σ)ᵀ = factualCovariance W K σ := by
    ext j l
    exact hsymm l j
  have hc : ∀ j, cov[f i w, Y j (W j); P]
      = ∑ l, ((factualCovariance W K σ)⁻¹ *ᵥ crossCovariance W K (i, w)) l
          * cov[Y l (W l), Y j (W j); P] := by
    intro j
    rw [h.covariance_f_Y]
    simp_rw [← h.factualCovariance_apply W]
    exact normal_equations hdet hsymm (crossCovariance W K (i, w)) j
  have hmain := (gaussian_condExp_condVar P (f i w) (fun j => Y j (W j)) (h.measurable_f i w)
    (fun j => h.measurable_Y j (W j)) (h.hasGaussianLaw_f_pair W i w) (h.integral_f i w)
    (fun j => h.integral_Y j (W j)) _ hc).1
  refine hmain.trans (ae_of_all _ fun ω => ?_)
  exact (dotProduct_inv_mulVec_comm hT _ _).symm

/-- **Gaussian process posterior variance of a counterfactual outcome.** -/
theorem condVar_counterfactual_ae_eq (h : IsGaussianProcessModel P f ε K σ)
    (hσ : ∀ w, 0 < σ w) (i : Fin n) :
    Var[Y i (!W i); P | 𝒟] =ᵐ[P] fun _ => gpCounterfactualVariance W K σ i := by
  have := h.isProbabilityMeasure
  have hpd := h.posDef_factualCovariance hσ W
  have hdet : IsUnit (factualCovariance W K σ).det :=
    (Matrix.isUnit_iff_isUnit_det _).1 hpd.isUnit
  have hsymm := h.factualCovariance_symm W
  have hT : (factualCovariance W K σ)ᵀ = factualCovariance W K σ := by
    ext j l
    exact hsymm l j
  have hne : ∀ j, (i, !W i) ≠ (j, W j) := by
    intro j hp
    obtain ⟨rfl, hw⟩ := Prod.mk.inj hp
    cases hW : W i <;> simp [hW] at hw
  have hk : ∀ j, cov[Y i (!W i), Y j (W j); P] = crossCovariance W K (i, !W i) j := by
    intro j
    rw [h.covariance_Y_Y]
    simp [hne j, crossCovariance]
  have hc : ∀ j, cov[Y i (!W i), Y j (W j); P]
      = ∑ l, ((factualCovariance W K σ)⁻¹ *ᵥ crossCovariance W K (i, !W i)) l
          * cov[Y l (W l), Y j (W j); P] := by
    intro j
    rw [hk]
    simp_rw [← h.factualCovariance_apply W]
    exact normal_equations hdet hsymm (crossCovariance W K (i, !W i)) j
  have hmain := (gaussian_condExp_condVar P (Y i (!W i)) (fun j => Y j (W j))
    (h.measurable_Y i (!W i)) (fun j => h.measurable_Y j (W j)) (h.hasGaussianLaw_Y_pair W i (!W i))
    (h.integral_Y i (!W i)) (fun j => h.integral_Y j (W j)) _ hc).2
  refine hmain.trans (ae_of_all _ fun ω => ?_)
  have hvar : Var[Y i (!W i); P] = K (i, !W i) (i, !W i) + (σ (!W i) : ℝ) ^ 2 := by
    rw [← covariance_self (h.measurable_Y i (!W i)).aemeasurable, h.covariance_Y_Y]
    simp
  simp only [hk, hvar, gpCounterfactualVariance]
  rw [dotProduct_inv_mulVec_comm hT]

/-- The counterfactual noise is independent of the data in the Gaussian process model. -/
theorem indep_counterfactual_noise (h : IsGaussianProcessModel P f ε K σ) (i : Fin n) :
    Indep (MeasurableSpace.comap (ε i (!W i)) inferInstance) 𝒟 P := by
  have hne : ∀ j, (i, !W i) ≠ (j, W j) := by
    intro j hp
    obtain ⟨rfl, hw⟩ := Prod.mk.inj hp
    cases hW : W i <;> simp [hW] at hw
  refine (IndepFun_iff_Indep _ _ _).1
    (indepFun_of_hasGaussianLaw_of_covariance_eq_zero (h.hasGaussianLaw_ε_pair W i (!W i))
      fun j => ?_)
  rw [h.covariance_ε_Y]
  simp [hne j]

/-- **Theorem 2 for the multi-task Gaussian process model, in closed form.** -/
theorem condExp_empiricalPEHE_gaussianProcess_ae_eq (h : IsGaussianProcessModel P f ε K σ)
    (hσ : ∀ w, 0 < σ w) :
    P[fun ω => empiricalPEHE W (fun i w => (P[f i w | 𝒟]) ω)
        (fun i => Y i (W i) ω) (fun i => Y i (!W i) ω) | 𝒟]
      =ᵐ[P] fun ω => (1 / (n : ℝ)) * gpEmpiricalBayesObjective W K σ (fun i => Y i (W i) ω) := by
  have := h.isProbabilityMeasure
  have hmodel := condExp_empiricalPEHE_ae_eq P W f ε h.measurable_f h.measurable_ε h.memLp_f
    h.memLp_ε (fun i => h.integral_ε i (!W i)) (indep_counterfactual_noise W h)
  have hmean : ∀ i, P[f i (W i) | 𝒟]
      =ᵐ[P] fun ω => gpPosteriorMean W K σ (fun j => Y j (W j) ω) (i, W i) := fun i =>
    condExp_latent_ae_eq W h hσ i (W i)
  have hvar := condVar_counterfactual_ae_eq W h hσ
  filter_upwards [hmodel, ae_all_iff.2 hmean, ae_all_iff.2 hvar] with ω h1 h2 h3
  rw [h1]
  simp only [gpEmpiricalBayesObjective, h2, h3]

end Main

end CMGP
