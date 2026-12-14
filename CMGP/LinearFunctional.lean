module

public import CMGP.KernelMeanMatching

public section

/-!
# The posterior of linear functionals in the Gaussian process model

In the model `IsGaussianProcessModel` with kernel matrix the Gram matrix of `Φ`, the conditional
mean and variance of a linear combination `∑ₚ aₚ f_p` of the latent values are
`featurePosteriorMean` and `featurePosteriorVariance` at `g = ∑ₚ aₚ Φ p`. In particular the
quantity bounded from above in Theorems 5 and 6 is the posterior variance of the treatment
effect.
-/

namespace CMGP

open MeasureTheory ProbabilityTheory Matrix
open scoped NNReal RealInnerProductSpace

variable {n : ℕ} {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
  {Ω : Type*} {mΩ : MeasurableSpace Ω} {P : Measure Ω} {f ε : Fin n → Bool → Ω → ℝ}
  {σ : Bool → ℝ≥0} (Φ : Fin n × Bool → H) (W : Fin n → Bool)

local notation "𝒟" => dataSigmaAlgebra W (potentialOutcome f ε)
local notation "Y" => potentialOutcome f ε

/-- Conditional mean and variance of a linear functional of the latent values. -/
theorem condExp_condVar_linearFunctional (h : IsGaussianProcessModel P f ε (Matrix.gram ℝ Φ) σ)
    (hσ : ∀ w, 0 < σ w) (a : Fin n × Bool → ℝ) :
    (P[fun ω => ∑ p, a p * f p.1 p.2 ω | 𝒟]
        =ᵐ[P] fun ω => featurePosteriorMean Φ W σ (fun j => Y j (W j) ω) (∑ p, a p • Φ p)) ∧
      (Var[fun ω => ∑ p, a p * f p.1 p.2 ω; P | 𝒟]
        =ᵐ[P] fun _ => featurePosteriorVariance Φ W σ (∑ p, a p • Φ p)) := by
  have := h.isProbabilityMeasure
  have hpd := h.posDef_factualCovariance hσ W
  have hdet : IsUnit (factualCovariance W (Matrix.gram ℝ Φ) σ).det :=
    (Matrix.isUnit_iff_isUnit_det _).1 hpd.isUnit
  have hsymm := h.factualCovariance_symm W
  have hT : (factualCovariance W (Matrix.gram ℝ Φ) σ)ᵀ = factualCovariance W (Matrix.gram ℝ Φ) σ := by
    ext j l
    exact hsymm l j
  have hX2 : ∀ p : Fin n × Bool, MemLp (fun ω => a p * f p.1 p.2 ω) 2 P := fun p =>
    (h.memLp_f p.1 p.2).const_mul (a p)
  have hmeas : Measurable fun ω => ∑ p, a p * f p.1 p.2 ω :=
    Finset.measurable_sum _ fun p _ => (h.measurable_f p.1 p.2).const_mul (a p)
  have hG : HasGaussianLaw (fun ω => (∑ p, a p * f p.1 p.2 ω, fun j => Y j (W j) ω)) P := by
    refine (h.hasGaussianLaw_pair W (∑ p, a p •
      ((ContinuousLinearMap.proj p).comp (ContinuousLinearMap.fst ℝ _ _)))).congr
      (ae_of_all _ fun ω => ?_)
    simp
  have h0 : ∫ ω, ∑ p, a p * f p.1 p.2 ω ∂P = 0 := by
    rw [integral_finsetSum _ fun p _ => (hX2 p).integrable one_le_two]
    simp [integral_const_mul, h.integral_f]
  have hk : ∀ j, cov[fun ω => ∑ p, a p * f p.1 p.2 ω, Y j (W j); P]
      = ⟪∑ p, a p • Φ p, Φ (j, W j)⟫ := by
    intro j
    rw [covariance_fun_sum_left hX2 (h.memLp_Y j (W j)), sum_inner]
    refine Finset.sum_congr rfl fun p _ => ?_
    rw [covariance_const_mul_left, h.covariance_f_Y, real_inner_smul_left]
    rfl
  have hvar : Var[fun ω => ∑ p, a p * f p.1 p.2 ω; P] = ‖∑ p, a p • Φ p‖ ^ 2 := by
    rw [← covariance_self hmeas.aemeasurable, covariance_fun_sum_fun_sum hX2 hX2,
      ← real_inner_self_eq_norm_sq, sum_inner]
    refine Finset.sum_congr rfl fun p _ => ?_
    rw [inner_sum]
    refine Finset.sum_congr rfl fun q _ => ?_
    rw [covariance_const_mul_left, covariance_const_mul_right, h.covariance_f,
      real_inner_smul_left, real_inner_smul_right]
    rfl
  have hc : ∀ j, cov[fun ω => ∑ p, a p * f p.1 p.2 ω, Y j (W j); P]
      = ∑ l, ((factualCovariance W (Matrix.gram ℝ Φ) σ)⁻¹ *ᵥ
          fun j => ⟪∑ p, a p • Φ p, Φ (j, W j)⟫) l * cov[Y l (W l), Y j (W j); P] := by
    intro j
    rw [hk]
    simp_rw [← h.factualCovariance_apply W]
    exact normal_equations hdet hsymm (fun j => ⟪∑ p, a p • Φ p, Φ (j, W j)⟫) j
  have hmain := gaussian_condExp_condVar P (fun ω => ∑ p, a p * f p.1 p.2 ω)
    (fun j => Y j (W j)) hmeas (fun j => h.measurable_Y j (W j)) hG h0
    (fun j => h.integral_Y j (W j)) _ hc
  refine ⟨hmain.1.trans (ae_of_all _ fun ω => ?_), hmain.2.trans (ae_of_all _ fun ω => ?_)⟩
  · exact (dotProduct_inv_mulVec_comm hT _ _).symm
  · simp only [hk, hvar, featurePosteriorVariance]
    rw [dotProduct_inv_mulVec_comm hT]

/-- The posterior variance of the treatment effect of subject `i`. -/
theorem condVar_ite_ae_eq (h : IsGaussianProcessModel P f ε (Matrix.gram ℝ Φ) σ)
    (hσ : ∀ w, 0 < σ w) (i : Fin n) :
    Var[fun ω => f i true ω - f i false ω; P | 𝒟]
      =ᵐ[P] fun _ => featurePosteriorVariance Φ W σ (Φ (i, true) - Φ (i, false)) := by
  classical
  have hmain := (condExp_condVar_linearFunctional Φ W h hσ
    (Pi.single (i, true) 1 - Pi.single (i, false) 1)).2
  have hfun : (fun ω => ∑ p : Fin n × Bool,
        ((Pi.single (i, true) (1 : ℝ) - Pi.single (i, false) (1 : ℝ) : Fin n × Bool → ℝ) p)
          * f p.1 p.2 ω)
      = fun ω => f i true ω - f i false ω := by
    funext ω
    simp [sub_mul, Finset.sum_sub_distrib, Pi.single_apply]
  have hg : ∑ p : Fin n × Bool,
        ((Pi.single (i, true) (1 : ℝ) - Pi.single (i, false) (1 : ℝ) : Fin n × Bool → ℝ) p) • Φ p
      = Φ (i, true) - Φ (i, false) := by
    simp [sub_smul, Finset.sum_sub_distrib, Pi.single_apply, ite_smul]
  rwa [hfun, hg] at hmain

end CMGP
