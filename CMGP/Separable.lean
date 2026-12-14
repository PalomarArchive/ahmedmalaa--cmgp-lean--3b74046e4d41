module

public import CMGP.FeatureDefs
public import CMGP.Posterior
public import Mathlib.Algebra.Order.Star.Real
public import Mathlib.Analysis.Matrix.Order
public import Mathlib.LinearAlgebra.Matrix.Hadamard
public import Mathlib.LinearAlgebra.Matrix.PosDef

public section

/-!
# Theorem 3: the multi-task prior as a regularizer

For the separable kernel `K_θ = B k`, with `f̂₀, f̂₁` the Gaussian process posterior means and
`T̂ = f̂₁ - f̂₀`, the pair `(f̂₀, T̂)` minimizes the objective (8) in its coordinates `(f₀, T)`. The proof verifies the first-order conditions directly: with
`c = (K_θ(X, X) + Σ)⁻¹ y`, the residuals of the posterior mean are `σᵢ² cᵢ`, and
`T̂ = v_T (γ P₀ + P₁)`, `f̂₀ - γ T̂ = v_m P₀` for `P₀ = ∑ᵢ cᵢ ψᵢ` and `P₁ = ∑ᵢ Wᵢ cᵢ ψᵢ`.
-/

namespace CMGP

open Matrix
open scoped NNReal RealInnerProductSpace

variable {n : ℕ} {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]

section PosDef

variable {B : Matrix Bool Bool ℝ}

theorem apply_symm_of_posDef (hB : B.PosDef) (w v : Bool) : B w v = B v w := by
  have := hB.isHermitian.apply w v
  simpa using this.symm

/-- The quadratic form of `B` at `x = (x₀, x₁)`. -/
theorem quadratic_pos_of_posDef (hB : B.PosDef) (x0 x1 : ℝ) (hx : x0 ≠ 0 ∨ x1 ≠ 0) :
    0 < x0 * (B false false * x0 + B false true * x1)
      + x1 * (B false true * x0 + B true true * x1) := by
  have hsymm := apply_symm_of_posDef hB true false
  have hne : (fun w : Bool => if w then x1 else x0) ≠ 0 := by
    intro h0
    rcases hx with h | h
    · exact h (by simpa using congrFun h0 false)
    · exact h (by simpa using congrFun h0 true)
  have h := hB.dotProduct_mulVec_pos hne
  simp only [star_trivial, dotProduct, mulVec, Fintype.sum_bool, ite_true, Bool.false_eq_true,
    ite_false, hsymm] at h
  linarith

theorem effectVariance_pos (hB : B.PosDef) : 0 < effectVariance B := by
  have h := quadratic_pos_of_posDef hB (-1) 1 (Or.inr one_ne_zero)
  rw [effectVariance]
  linarith

theorem det_pos_of_posDef (hB : B.PosDef) :
    0 < B false false * B true true - B false true ^ 2 := by
  have h00 : 0 < B false false := by
    have h := quadratic_pos_of_posDef hB 1 0 (Or.inl one_ne_zero)
    linarith
  have h := quadratic_pos_of_posDef hB (B false true) (-B false false) (Or.inr (by
    rw [neg_ne_zero]
    exact h00.ne'))
  have hfac : B false true * (B false false * B false true + B false true * -B false false)
        + -B false false * (B false true * B false true + B true true * -B false false)
      = B false false * (B false false * B true true - B false true ^ 2) := by ring
  rw [hfac] at h
  exact (pos_iff_pos_of_mul_pos h).1 h00

theorem sharedVariance_pos (hB : B.PosDef) : 0 < sharedVariance B :=
  div_pos (det_pos_of_posDef hB) (effectVariance_pos hB)

theorem posSemidef_separableKernel (hB : B.PosDef) (ψ : Fin n → H) :
    (separableKernel B ψ).PosSemidef := by
  have h := (hB.posSemidef.submatrix (Prod.snd : Fin n × Bool → Bool)).hadamard
    ((Matrix.posSemidef_gram ℝ ψ).submatrix (Prod.fst : Fin n × Bool → Fin n))
  have heq : separableKernel B ψ = (B.submatrix Prod.snd Prod.snd)
      ⊙ ((Matrix.gram ℝ ψ).submatrix Prod.fst Prod.fst) := by
    ext p q
    simp [separableKernel, Matrix.hadamard_apply]
  rw [heq]
  exact h

end PosDef

/-- The covariance matrix of the factual outcomes is positive definite for a positive
semidefinite kernel matrix and positive noise standard deviations. -/
theorem posDef_factualCovariance_of_posSemidef {K : Matrix (Fin n × Bool) (Fin n × Bool) ℝ}
    (hK : K.PosSemidef) (W : Fin n → Bool) {σ : Bool → ℝ≥0} (hσ : ∀ w, 0 < σ w) :
    (factualCovariance W K σ).PosDef := by
  have hA : factualCovariance W K σ = K.submatrix (fun j => (j, W j)) (fun j => (j, W j))
      + Matrix.diagonal fun j => (σ (W j) : ℝ) ^ 2 := by
    ext j l
    simp [factualCovariance, Matrix.diagonal_apply]
  rw [hA]
  refine Matrix.PosDef.posSemidef_add (hK.submatrix _) (Matrix.PosDef.diagonal fun j => ?_)
  have : (0 : ℝ) < σ (W j) := by exact_mod_cast hσ (W j)
  positivity

section Main

variable (ψ : Fin n → H) (W : Fin n → Bool) (σ : Bool → ℝ≥0) (B : Matrix Bool Bool ℝ)
  (y : Fin n → ℝ)

/-- The coefficient vector `c = (K_θ(X, X) + Σ)⁻¹ y`. -/
local notation "c" => (factualCovariance W (separableKernel B ψ) σ)⁻¹ *ᵥ y

/-- The posterior mean vector represents the Gaussian process posterior mean at the data. -/
theorem inner_separablePosteriorMean (i : Fin n) (w : Bool) :
    ⟪separablePosteriorMean ψ W σ B y w, ψ i⟫
      = gpPosteriorMean W (separableKernel B ψ) σ y (i, w) := by
  simp only [separablePosteriorMean, sum_inner, real_inner_smul_left, gpPosteriorMean,
    crossCovariance, dotProduct, separableKernel, Matrix.of_apply]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [real_inner_comm]
  ring

variable {B}

/-- The residual of the posterior mean at subject `i` is `σ²_{Wᵢ} cᵢ`. -/
theorem residual_separablePosteriorMean (hB : B.PosDef) (hσ : ∀ w, 0 < σ w) (i : Fin n) :
    y i - ⟪separablePosteriorMean ψ W σ B y false, ψ i⟫
        - treatmentIndicator (W i) * ⟪separablePosteriorMean ψ W σ B y true
          - separablePosteriorMean ψ W σ B y false, ψ i⟫
      = (σ (W i) : ℝ) ^ 2 * (c) i := by
  have hpd := posDef_factualCovariance_of_posSemidef (posSemidef_separableKernel hB ψ) W hσ
  have hdet : IsUnit (factualCovariance W (separableKernel B ψ) σ).det :=
    (Matrix.isUnit_iff_isUnit_det _).1 hpd.isUnit
  have hAc : factualCovariance W (separableKernel B ψ) σ *ᵥ (c) = y := by
    rw [Matrix.mulVec_mulVec, Matrix.mul_nonsing_inv _ hdet, Matrix.one_mulVec]
  have hi := congrFun hAc i
  have hfit : ⟪separablePosteriorMean ψ W σ B y (W i), ψ i⟫ + (σ (W i) : ℝ) ^ 2 * (c) i
      = y i := by
    rw [← hi]
    simp only [separablePosteriorMean, sum_inner, real_inner_smul_left, Matrix.mulVec,
      dotProduct, factualCovariance, separableKernel, Matrix.of_apply, add_mul,
      Finset.sum_add_distrib, ite_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, ite_true]
    congr 1
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [real_inner_comm]
    ring
  rw [inner_sub_left]
  cases hW : W i
  · rw [hW] at hfit
    simp only [treatmentIndicator_false]
    linarith
  · rw [hW] at hfit
    simp only [treatmentIndicator_true]
    linarith

/-- The vectors `P₀ = ∑ᵢ cᵢ ψᵢ` and `P₁ = ∑ᵢ Wᵢ cᵢ ψᵢ` determine the posterior mean. -/
theorem separablePosteriorMean_eq (w : Bool) :
    separablePosteriorMean ψ W σ B y w
      = B w false • ∑ j, (c) j • ψ j
        + (B w true - B w false) • ∑ j, (treatmentIndicator (W j) * (c) j) • ψ j := by
  rw [separablePosteriorMean, Finset.smul_sum, Finset.smul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [smul_smul, smul_smul, ← add_smul]
  congr 1
  cases W j
  · simp only [treatmentIndicator_false]
    ring
  · simp only [treatmentIndicator_true]
    ring

/-- **Theorem 3, exact form.** The objective (8) at an arbitrary pair `(f₀, T)` exceeds its value
at the posterior mean by a sum of squares in the difference. -/
theorem multiTaskObjective_eq_add (hB : B.PosDef) (hσ : ∀ w, 0 < σ w) (f0 T : H) :
    multiTaskObjective ψ W σ B y f0 T
      = multiTaskObjective ψ W σ B y (separablePosteriorMean ψ W σ B y false)
          (separablePosteriorMean ψ W σ B y true - separablePosteriorMean ψ W σ B y false)
        + (∑ i, (1 / (σ (W i) : ℝ) ^ 2) * (⟪f0 - separablePosteriorMean ψ W σ B y false, ψ i⟫
              + treatmentIndicator (W i) * ⟪T - (separablePosteriorMean ψ W σ B y true
                - separablePosteriorMean ψ W σ B y false), ψ i⟫) ^ 2
          + (1 / effectVariance B) * ‖T - (separablePosteriorMean ψ W σ B y true
              - separablePosteriorMean ψ W σ B y false)‖ ^ 2
          + (1 / sharedVariance B) * ‖(f0 - separablePosteriorMean ψ W σ B y false)
              - sharedCoefficient B • (T - (separablePosteriorMean ψ W σ B y true
                - separablePosteriorMean ψ W σ B y false))‖ ^ 2) := by
  have hvT := effectVariance_pos hB
  have hvm := sharedVariance_pos hB
  have hsymm := apply_symm_of_posDef hB true false
  -- abbreviations
  obtain ⟨P0, hP0⟩ : ∃ P0 : H, P0 = ∑ j, (c) j • ψ j := ⟨_, rfl⟩
  obtain ⟨P1, hP1⟩ : ∃ P1 : H, P1 = ∑ j, (treatmentIndicator (W j) * (c) j) • ψ j := ⟨_, rfl⟩
  have hf0 : separablePosteriorMean ψ W σ B y false
      = B false false • P0 + (B false true - B false false) • P1 := by
    rw [separablePosteriorMean_eq ψ W σ y, hP0, hP1]
  have hf1 : separablePosteriorMean ψ W σ B y true
      = B false true • P0 + (B true true - B false true) • P1 := by
    rw [separablePosteriorMean_eq ψ W σ y, hP0, hP1, hsymm]
  have hres := residual_separablePosteriorMean ψ W σ y hB hσ
  obtain ⟨fh, hfh⟩ : ∃ fh : H, fh = separablePosteriorMean ψ W σ B y false := ⟨_, rfl⟩
  obtain ⟨Th, hTh⟩ : ∃ Th : H, Th = separablePosteriorMean ψ W σ B y true
      - separablePosteriorMean ψ W σ B y false := ⟨_, rfl⟩
  rw [← hTh, ← hfh]
  simp_rw [← hTh, ← hfh] at hres
  -- the first-order conditions
  have hThat : Th = effectVariance B • (sharedCoefficient B • P0 + P1) := by
    rw [hTh, hf1, hf0, sharedCoefficient, effectVariance]
    have hne : B false false + B true true - B false true - B false true ≠ 0 := hvT.ne'
    rw [smul_add, smul_smul, mul_div_cancel₀ _ hne]
    module
  have hmhat : fh - sharedCoefficient B • Th = sharedVariance B • P0 := by
    rw [hThat, hfh, hf0, sharedVariance, sharedCoefficient]
    have hne : effectVariance B ≠ 0 := hvT.ne'
    rw [smul_smul, smul_add, smul_smul]
    have h1 : (B false true - B false false) / effectVariance B * effectVariance B
        = B false true - B false false := div_mul_cancel₀ _ hne
    have h2 : B false false - (B false true - B false false)
          * ((B false true - B false false) / effectVariance B)
        = (B false false * B true true - B false true ^ 2) / effectVariance B := by
      rw [eq_div_iff hne]
      have hv : effectVariance B = B false false + B true true - B false true - B false true :=
        rfl
      calc (B false false - (B false true - B false false)
              * ((B false true - B false false) / effectVariance B)) * effectVariance B
          = B false false * effectVariance B - (B false true - B false false)
              * ((B false true - B false false) / effectVariance B * effectVariance B) := by ring
        _ = B false false * effectVariance B
              - (B false true - B false false) * (B false true - B false false) := by rw [h1]
        _ = B false false * B true true - B false true ^ 2 := by rw [hv]; ring
    rw [h1, ← h2]
    module
  obtain ⟨d0, hd0⟩ : ∃ d0 : H, d0 = f0 - fh := ⟨_, rfl⟩
  obtain ⟨dT, hdT⟩ : ∃ dT : H, dT = T - Th := ⟨_, rfl⟩
  have hf0' : f0 = fh + d0 := by rw [hd0]; abel
  have hT' : T = Th + dT := by rw [hdT]; abel
  have hcross : ∑ i, (c) i * (⟪d0, ψ i⟫ + treatmentIndicator (W i) * ⟪dT, ψ i⟫)
      = ⟪P0, d0⟫ + ⟪P1, dT⟫ := by
    rw [hP0, hP1, sum_inner, sum_inner, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [real_inner_smul_left, real_inner_smul_left, real_inner_comm d0, real_inner_comm dT]
    ring
  -- expand the three parts of the objective
  have hfit : ∑ i, (1 / (σ (W i) : ℝ) ^ 2)
        * (y i - ⟪f0, ψ i⟫ - treatmentIndicator (W i) * ⟪T, ψ i⟫) ^ 2
      = ∑ i, (1 / (σ (W i) : ℝ) ^ 2)
          * (y i - ⟪fh, ψ i⟫ - treatmentIndicator (W i) * ⟪Th, ψ i⟫) ^ 2
        - 2 * (⟪P0, d0⟫ + ⟪P1, dT⟫)
        + ∑ i, (1 / (σ (W i) : ℝ) ^ 2)
          * (⟪d0, ψ i⟫ + treatmentIndicator (W i) * ⟪dT, ψ i⟫) ^ 2 := by
    rw [← hcross, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    have hσi : (σ (W i) : ℝ) ≠ 0 := by
      have : (0 : ℝ) < σ (W i) := by exact_mod_cast hσ (W i)
      exact this.ne'
    rw [hf0', hT', inner_add_left, inner_add_left]
    have hr := hres i
    have hy : y i = ⟪fh, ψ i⟫ + treatmentIndicator (W i) * ⟪Th, ψ i⟫
        + (σ (W i) : ℝ) ^ 2 * (c) i := by linarith
    rw [hy]
    field_simp
    ring
  have hT2 : ‖T‖ ^ 2 = ‖Th‖ ^ 2
      + 2 * (effectVariance B * (sharedCoefficient B * ⟪P0, dT⟫ + ⟪P1, dT⟫)) + ‖dT‖ ^ 2 := by
    rw [hT', norm_add_sq_real]
    congr 2
    rw [hThat, real_inner_smul_left, inner_add_left, real_inner_smul_left]
  have hm2 : ‖f0 - sharedCoefficient B • T‖ ^ 2 = ‖fh - sharedCoefficient B • Th‖ ^ 2
      + 2 * (sharedVariance B * (⟪P0, d0⟫ - sharedCoefficient B * ⟪P0, dT⟫))
      + ‖d0 - sharedCoefficient B • dT‖ ^ 2 := by
    have hsplit : f0 - sharedCoefficient B • T
        = (fh - sharedCoefficient B • Th) + (d0 - sharedCoefficient B • dT) := by
      rw [hf0', hT', smul_add]
      abel
    rw [hsplit, norm_add_sq_real]
    congr 2
    rw [hmhat, real_inner_smul_left, inner_sub_right, real_inner_smul_right]
  unfold multiTaskObjective
  rw [hfit, hT2, hm2, ← hd0, ← hdT]
  field_simp
  ring

/-- **Theorem 3.** The pair `(f̂₀, T̂)`, with `T̂ = f̂₁ - f̂₀`, minimizes the objective (8). -/
theorem multiTaskObjective_separablePosteriorMean_le (hB : B.PosDef) (hσ : ∀ w, 0 < σ w)
    (f0 T : H) :
    multiTaskObjective ψ W σ B y (separablePosteriorMean ψ W σ B y false)
        (separablePosteriorMean ψ W σ B y true - separablePosteriorMean ψ W σ B y false)
      ≤ multiTaskObjective ψ W σ B y f0 T := by
  have hvT := effectVariance_pos hB
  have hvm := sharedVariance_pos hB
  rw [multiTaskObjective_eq_add ψ W σ y hB hσ f0 T]
  refine le_add_of_nonneg_right (add_nonneg (add_nonneg (Finset.sum_nonneg fun i _ => ?_) ?_) ?_)
  · exact mul_nonneg (by positivity) (sq_nonneg _)
  · exact mul_nonneg (by positivity) (sq_nonneg _)
  · exact mul_nonneg (by positivity) (sq_nonneg _)

/-- **Theorem 3, uniqueness.** The pair `(f̂₀, T̂)` is the only minimizer of the objective (8). -/
theorem eq_separablePosteriorMean_of_multiTaskObjective_le (hB : B.PosDef) (hσ : ∀ w, 0 < σ w)
    (f0 T : H)
    (hle : multiTaskObjective ψ W σ B y f0 T
      ≤ multiTaskObjective ψ W σ B y (separablePosteriorMean ψ W σ B y false)
          (separablePosteriorMean ψ W σ B y true - separablePosteriorMean ψ W σ B y false)) :
    f0 = separablePosteriorMean ψ W σ B y false ∧
      T = separablePosteriorMean ψ W σ B y true - separablePosteriorMean ψ W σ B y false := by
  have hvT := effectVariance_pos hB
  have hvm := sharedVariance_pos hB
  rw [multiTaskObjective_eq_add ψ W σ y hB hσ f0 T] at hle
  have h1 : 0 ≤ ∑ i, (1 / (σ (W i) : ℝ) ^ 2)
      * (⟪f0 - separablePosteriorMean ψ W σ B y false, ψ i⟫
        + treatmentIndicator (W i) * ⟪T - (separablePosteriorMean ψ W σ B y true
          - separablePosteriorMean ψ W σ B y false), ψ i⟫) ^ 2 :=
    Finset.sum_nonneg fun i _ => mul_nonneg (by positivity) (sq_nonneg _)
  have h2 : 0 ≤ (1 / effectVariance B) * ‖T - (separablePosteriorMean ψ W σ B y true
      - separablePosteriorMean ψ W σ B y false)‖ ^ 2 := mul_nonneg (by positivity) (sq_nonneg _)
  have h3 : 0 ≤ (1 / sharedVariance B) * ‖(f0 - separablePosteriorMean ψ W σ B y false)
      - sharedCoefficient B • (T - (separablePosteriorMean ψ W σ B y true
        - separablePosteriorMean ψ W σ B y false))‖ ^ 2 :=
    mul_nonneg (by positivity) (sq_nonneg _)
  have hT0 : T - (separablePosteriorMean ψ W σ B y true
      - separablePosteriorMean ψ W σ B y false) = 0 := by
    have : (1 / effectVariance B) * ‖T - (separablePosteriorMean ψ W σ B y true
        - separablePosteriorMean ψ W σ B y false)‖ ^ 2 = 0 := by linarith
    rcases mul_eq_zero.1 this with h | h
    · exact absurd h (by positivity)
    · exact norm_eq_zero.1 (pow_eq_zero_iff two_ne_zero |>.1 h)
  have hf00 : f0 - separablePosteriorMean ψ W σ B y false = 0 := by
    have : (1 / sharedVariance B) * ‖(f0 - separablePosteriorMean ψ W σ B y false)
        - sharedCoefficient B • (T - (separablePosteriorMean ψ W σ B y true
          - separablePosteriorMean ψ W σ B y false))‖ ^ 2 = 0 := by linarith
    rcases mul_eq_zero.1 this with h | h
    · exact absurd h (by positivity)
    · have h' := norm_eq_zero.1 (pow_eq_zero_iff two_ne_zero |>.1 h)
      rwa [hT0, smul_zero, sub_zero] at h'
  exact ⟨sub_eq_zero.1 hf00, sub_eq_zero.1 hT0⟩

end Main

end CMGP
