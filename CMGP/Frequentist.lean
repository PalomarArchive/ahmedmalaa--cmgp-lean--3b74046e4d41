module

public import CMGP.KernelMeanMatching
public import Mathlib.Probability.Independence.Basic
public import Mathlib.Probability.Moments.SubGaussian
public import Mathlib.Probability.Moments.Variance

public section

/-!
# Theorem 5: frequentist bounds on the estimation error

The true potential-outcomes function is a fixed element `β` of the feature space, the outcomes
are `Yⱼ = ⟪β, hⱼ⟫ + εⱼ`, and the only randomness is the noise. The error of the posterior mean
of a linear functional splits into a deterministic bias, controlled by `‖β‖`, and a weighted
sum of the noise variables.
-/

namespace CMGP

open MeasureTheory ProbabilityTheory Matrix
open scoped NNReal RealInnerProductSpace

variable {n : ℕ} {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
  {Ω : Type*} {mΩ : MeasurableSpace Ω} {P : Measure Ω}

theorem memLp_noise (ε : Fin n → Ω → ℝ) (hε : ∀ j, MemLp (ε j) 2 P) (a : Fin n → ℝ) :
    MemLp (fun ω => ∑ j, a j * ε j ω) 2 P := by
  have hfun : (fun ω => ∑ j, a j * ε j ω) = ∑ j, fun ω => a j * ε j ω := by
    funext ω
    simp
  rw [hfun]
  exact memLp_finsetSum' _ fun j _ => (hε j).const_mul (a j)

namespace IsRidgeGram

variable {A : Matrix (Fin n) (Fin n) ℝ} {h : Fin n → H} {s : Fin n → ℝ}

/-- Decomposition of the estimation error into bias and noise. -/
theorem error_eq (hA : IsRidgeGram A h s) (g β : H) (e : Fin n → ℝ) :
    (fun j => ⟪g, h j⟫) ⬝ᵥ (A⁻¹ *ᵥ fun j => ⟪β, h j⟫ + e j) - ⟪β, g⟫
      = ⟪β, ∑ j, ridgeWeights A h g j • h j - g⟫ + ∑ j, ridgeWeights A h g j * e j := by
  rw [hA.dotProduct_inv_mulVec, inner_sub_right, inner_sum]
  simp only [real_inner_smul_right, mul_add, Finset.sum_add_distrib]
  ring

/-- Cauchy–Schwarz bound on the squared bias. -/
theorem sq_bias_le (g β : H) {B : ℝ} (hβ : ‖β‖ ≤ B) (a : Fin n → ℝ) :
    ⟪β, ∑ j, a j • h j - g⟫ ^ 2 ≤ B ^ 2 * ‖g - ∑ j, a j • h j‖ ^ 2 := by
  have h1 := abs_real_inner_le_norm β (∑ j, a j • h j - g)
  rw [norm_sub_rev] at h1
  have h2 : |⟪β, ∑ j, a j • h j - g⟫| ≤ B * ‖g - ∑ j, a j • h j‖ :=
    h1.trans (mul_le_mul_of_nonneg_right hβ (norm_nonneg _))
  calc ⟪β, ∑ j, a j • h j - g⟫ ^ 2 = |⟪β, ∑ j, a j • h j - g⟫| ^ 2 := (sq_abs _).symm
    _ ≤ (B * ‖g - ∑ j, a j • h j‖) ^ 2 := pow_le_pow_left₀ (abs_nonneg _) h2 2
    _ = _ := by ring

section Expectation

variable [IsProbabilityMeasure P] (hA : IsRidgeGram A h s) (g β : H) (ε : Fin n → Ω → ℝ)
include hA

theorem integrable_sq_error (hε : ∀ j, MemLp (ε j) 2 P) :
    Integrable (fun ω => ((fun j => ⟪g, h j⟫) ⬝ᵥ (A⁻¹ *ᵥ fun j => ⟪β, h j⟫ + ε j ω)
      - ⟪β, g⟫) ^ 2) P := by
  obtain ⟨b, hb⟩ : ∃ b, b = ⟪β, ∑ j, ridgeWeights A h g j • h j - g⟫ := ⟨_, rfl⟩
  obtain ⟨S, hS⟩ : ∃ S : Ω → ℝ, S = fun ω => ∑ j, ridgeWeights A h g j * ε j ω := ⟨_, rfl⟩
  have hfun : (fun ω => ((fun j => ⟪g, h j⟫) ⬝ᵥ (A⁻¹ *ᵥ fun j => ⟪β, h j⟫ + ε j ω)
      - ⟪β, g⟫) ^ 2) = fun ω => (b + S ω) ^ 2 :=
    funext fun ω => by rw [hb, hS]; exact congrArg (· ^ 2) (hA.error_eq g β fun j => ε j ω)
  have hS2 : MemLp S 2 P := hS ▸ memLp_noise ε hε _
  have h2 : MemLp (fun ω => b + S ω) 2 P := (memLp_const b).add hS2
  rw [hfun]
  exact h2.integrable_sq

/-- The mean squared error of the posterior mean of a linear functional is at most
`max(1, B²)` times its posterior variance. -/
theorem integral_sq_error_le {B : ℝ} (hβ : ‖β‖ ≤ B) (hindep : iIndepFun ε P)
    (hε : ∀ j, MemLp (ε j) 2 P) (hε0 : ∀ j, ∫ ω, ε j ω ∂P = 0)
    (hεvar : ∀ j, Var[ε j; P] ≤ s j) :
    ∫ ω, ((fun j => ⟪g, h j⟫) ⬝ᵥ (A⁻¹ *ᵥ fun j => ⟪β, h j⟫ + ε j ω) - ⟪β, g⟫) ^ 2 ∂P
      ≤ max 1 (B ^ 2) * ridgeMin A h g := by
  obtain ⟨a, ha⟩ : ∃ a, a = ridgeWeights A h g := ⟨_, rfl⟩
  obtain ⟨b, hb⟩ : ∃ b, b = ⟪β, ∑ j, a j • h j - g⟫ := ⟨_, rfl⟩
  have hX2 : ∀ j, MemLp (fun ω => a j * ε j ω) 2 P := fun j => (hε j).const_mul (a j)
  have hS2 : MemLp (fun ω => ∑ j, a j * ε j ω) 2 P := memLp_noise ε hε a
  have hSint : Integrable (fun ω => ∑ j, a j * ε j ω) P := hS2.integrable one_le_two
  have hS0 : ∫ ω, ∑ j, a j * ε j ω ∂P = 0 := by
    rw [integral_finsetSum _ fun j _ => (hX2 j).integrable one_le_two]
    simp [integral_const_mul, hε0]
  have hSvar : ∫ ω, (∑ j, a j * ε j ω) ^ 2 ∂P = ∑ j, a j ^ 2 * Var[ε j; P] := by
    rw [← variance_of_integral_eq_zero hS2.aestronglyMeasurable.aemeasurable hS0]
    have hfun : (fun ω => ∑ j, a j * ε j ω) = ∑ j, fun ω => a j * ε j ω := by
      funext ω
      simp
    rw [hfun, IndepFun.variance_sum (fun j _ => hX2 j)]
    · exact Finset.sum_congr rfl fun j _ => variance_const_mul _ _ _
    · intro j _ l _ hjl
      exact (hindep.indepFun hjl).comp (measurable_const_mul (a j)) (measurable_const_mul (a l))
  have hint : ∫ ω, (b + ∑ j, a j * ε j ω) ^ 2 ∂P = b ^ 2 + ∑ j, a j ^ 2 * Var[ε j; P] := by
    have hexp : ∀ ω, (b + ∑ j, a j * ε j ω) ^ 2
        = b ^ 2 + (2 * b * (∑ j, a j * ε j ω) + (∑ j, a j * ε j ω) ^ 2) := fun ω => by ring
    simp_rw [hexp]
    have e1 : ∫ ω, (b ^ 2 + (2 * b * (∑ j, a j * ε j ω) + (∑ j, a j * ε j ω) ^ 2)) ∂P
        = ∫ _, b ^ 2 ∂P + ∫ ω, (2 * b * (∑ j, a j * ε j ω) + (∑ j, a j * ε j ω) ^ 2) ∂P :=
      integral_add (integrable_const _) ((hSint.const_mul _).add hS2.integrable_sq)
    have e2 : ∫ ω, (2 * b * (∑ j, a j * ε j ω) + (∑ j, a j * ε j ω) ^ 2) ∂P
        = ∫ ω, 2 * b * (∑ j, a j * ε j ω) ∂P + ∫ ω, (∑ j, a j * ε j ω) ^ 2 ∂P :=
      integral_add (hSint.const_mul _) hS2.integrable_sq
    rw [e1, e2, integral_const_mul, hS0, hSvar, integral_const]
    simp
  have hbias : b ^ 2 ≤ B ^ 2 * ‖g - ∑ j, a j • h j‖ ^ 2 := by
    rw [hb]
    exact sq_bias_le g β hβ a
  have hnoise : ∑ j, a j ^ 2 * Var[ε j; P] ≤ ∑ j, s j * a j ^ 2 :=
    Finset.sum_le_sum fun j _ => by
      rw [mul_comm]
      exact mul_le_mul_of_nonneg_right (hεvar j) (sq_nonneg _)
  have hmin : ridgeMin A h g = ‖g - ∑ j, a j • h j‖ ^ 2 + ∑ j, s j * a j ^ 2 := by
    rw [hA.ridgeMin_eq_ridgeObjective, ha]
    rfl
  have hV : 0 ≤ ∑ j, s j * a j ^ 2 :=
    Finset.sum_nonneg fun j _ => mul_nonneg (hA.pos j).le (sq_nonneg _)
  have hfun : (fun ω => ((fun j => ⟪g, h j⟫) ⬝ᵥ (A⁻¹ *ᵥ fun j => ⟪β, h j⟫ + ε j ω)
      - ⟪β, g⟫) ^ 2) = fun ω => (b + ∑ j, a j * ε j ω) ^ 2 :=
    funext fun ω => by rw [hb, ha]; exact congrArg (· ^ 2) (hA.error_eq g β fun j => ε j ω)
  rw [hfun, hint, hmin]
  have h1 := le_max_left 1 (B ^ 2)
  have h2 := le_max_right 1 (B ^ 2)
  nlinarith [sq_nonneg ‖g - ∑ j, a j • h j‖, mul_nonneg (sub_nonneg.2 h2) (sq_nonneg ‖g - ∑ j, a j • h j‖),
    mul_nonneg (sub_nonneg.2 h1) hV]

end Expectation

/-- If the squared noise term is at most `t²` times its variance proxy, the squared error is at
most `(B² + t²)` times the posterior variance. -/
theorem sq_error_le_of_sq_noise_le (hA : IsRidgeGram A h s) (g β : H) {B t : ℝ}
    (hβ : ‖β‖ ≤ B) (e : Fin n → ℝ)
    (he : (∑ j, ridgeWeights A h g j * e j) ^ 2
      ≤ t ^ 2 * ∑ j, s j * ridgeWeights A h g j ^ 2) :
    ((fun j => ⟪g, h j⟫) ⬝ᵥ (A⁻¹ *ᵥ fun j => ⟪β, h j⟫ + e j) - ⟪β, g⟫) ^ 2
      ≤ (B ^ 2 + t ^ 2) * ridgeMin A h g := by
  have hbias := sq_bias_le (h := h) g β hβ (ridgeWeights A h g)
  have hmin : ridgeMin A h g = ‖g - ∑ j, ridgeWeights A h g j • h j‖ ^ 2
      + ∑ j, s j * ridgeWeights A h g j ^ 2 := by
    rw [hA.ridgeMin_eq_ridgeObjective]
    rfl
  have hV : 0 ≤ ∑ j, s j * ridgeWeights A h g j ^ 2 :=
    Finset.sum_nonneg fun j _ => mul_nonneg (hA.pos j).le (sq_nonneg _)
  rw [hA.error_eq, hmin]
  generalize ⟪β, ∑ j, ridgeWeights A h g j • h j - g⟫ = b at hbias ⊢
  generalize ∑ j, ridgeWeights A h g j * e j = S at he ⊢
  generalize ∑ j, s j * ridgeWeights A h g j ^ 2 = V at he hV ⊢
  have hU : 0 ≤ ‖g - ∑ j, ridgeWeights A h g j • h j‖ ^ 2 := sq_nonneg _
  generalize ‖g - ∑ j, ridgeWeights A h g j • h j‖ ^ 2 = U at hbias hU ⊢
  have hB2 : 0 ≤ B ^ 2 := sq_nonneg _
  have ht2 : 0 ≤ t ^ 2 := sq_nonneg _
  have hXY : (2 * (b * S)) ^ 2 ≤ (B ^ 2 * V + t ^ 2 * U) ^ 2 := by
    have h1 : b ^ 2 * S ^ 2 ≤ (B ^ 2 * U) * (t ^ 2 * V) :=
      mul_le_mul hbias he (sq_nonneg _) (mul_nonneg hB2 hU)
    nlinarith [sq_nonneg (B ^ 2 * V - t ^ 2 * U)]
  have hcross := (abs_le_of_sq_le_sq' hXY
    (add_nonneg (mul_nonneg hB2 hV) (mul_nonneg ht2 hU))).2
  nlinarith

theorem hasSubgaussianMGF_mono {X : Ω → ℝ} {c c' : ℝ≥0} (hX : HasSubgaussianMGF X c P)
    (hc : c ≤ c') : HasSubgaussianMGF X c' P :=
  ⟨hX.integrable_exp_mul, fun t => (hX.mgf_le t).trans (Real.exp_le_exp.2
    (div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_right (by exact_mod_cast hc) (sq_nonneg t))
      (by norm_num)))⟩

/-- Scaling a sub-Gaussian variable, with an explicit bound on the new variance proxy. -/
theorem hasSubgaussianMGF_const_mul {X : Ω → ℝ} {c d : ℝ≥0} (hX : HasSubgaussianMGF X c P)
    (r : ℝ) (hd : r ^ 2 * (c : ℝ) ≤ d) : HasSubgaussianMGF (fun ω => r * X ω) d P where
  integrable_exp_mul t := by
    have := hX.integrable_exp_mul (t * r)
    simpa [mul_assoc] using this
  mgf_le t := by
    have h1 : mgf (fun ω => r * X ω) P t = mgf X P (t * r) := by
      simp [mgf, mul_assoc]
    rw [h1]
    refine (hX.mgf_le (t * r)).trans (Real.exp_le_exp.2 ?_)
    have : (c : ℝ) * (t * r) ^ 2 = r ^ 2 * c * t ^ 2 := by ring
    rw [this]
    exact div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_right hd (sq_nonneg t)) (by norm_num)

/-- Tail bound: with sub-Gaussian noise, the squared error exceeds `(B² + t²)` times the
posterior variance with probability at most `2 exp(-t²/2)`. -/
theorem measureReal_sq_error_gt_le [IsProbabilityMeasure P] (hA : IsRidgeGram A h s) (g β : H)
    {B : ℝ} (hβ : ‖β‖ ≤ B) (ε : Fin n → Ω → ℝ) (hindep : iIndepFun ε P) {c : Fin n → ℝ≥0}
    (hsub : ∀ j, HasSubgaussianMGF (ε j) (c j) P) (hc : ∀ j, (c j : ℝ) ≤ s j) {t : ℝ}
    (ht : 0 ≤ t) :
    P.real {ω | (B ^ 2 + t ^ 2) * ridgeMin A h g
        < ((fun j => ⟪g, h j⟫) ⬝ᵥ (A⁻¹ *ᵥ fun j => ⟪β, h j⟫ + ε j ω) - ⟪β, g⟫) ^ 2}
      ≤ 2 * Real.exp (-t ^ 2 / 2) := by
  obtain ⟨a, ha⟩ : ∃ a, a = ridgeWeights A h g := ⟨_, rfl⟩
  have hV0 : 0 ≤ ∑ j, s j * a j ^ 2 :=
    Finset.sum_nonneg fun j _ => mul_nonneg (hA.pos j).le (sq_nonneg _)
  have hsubset : {ω | (B ^ 2 + t ^ 2) * ridgeMin A h g
        < ((fun j => ⟪g, h j⟫) ⬝ᵥ (A⁻¹ *ᵥ fun j => ⟪β, h j⟫ + ε j ω) - ⟪β, g⟫) ^ 2}
      ⊆ {ω | t ^ 2 * ∑ j, s j * a j ^ 2 < (∑ j, a j * ε j ω) ^ 2} := by
    intro ω hω
    by_contra hcon
    have hcon' : (∑ j, a j * ε j ω) ^ 2 ≤ t ^ 2 * ∑ j, s j * a j ^ 2 := not_lt.1 hcon
    rw [ha] at hcon'
    exact absurd (hA.sq_error_le_of_sq_noise_le g β hβ (fun j => ε j ω) hcon') (not_le.2 hω)
  refine (measureReal_mono hsubset).trans ?_
  rcases hV0.eq_or_lt with hV | hV
  · -- all weights vanish, so the noise term is identically zero
    have ha0 : ∀ j, a j = 0 := by
      intro j
      have hj := (Finset.sum_eq_zero_iff_of_nonneg
        (fun j _ => mul_nonneg (hA.pos j).le (sq_nonneg (a j)))).1 hV.symm j (Finset.mem_univ j)
      rcases mul_eq_zero.1 hj with h0 | h0
      · exact absurd h0 (hA.pos j).ne'
      · exact pow_eq_zero_iff (two_ne_zero) |>.1 h0
    have hempty : {ω | t ^ 2 * ∑ j, s j * a j ^ 2 < (∑ j, a j * ε j ω) ^ 2} = ∅ := by
      ext ω
      simp [ha0]
    rw [hempty, measureReal_empty]
    positivity
  · obtain ⟨V, hVdef⟩ : ∃ V : ℝ≥0, (V : ℝ) = ∑ j, s j * a j ^ 2 := ⟨⟨_, hV0⟩, rfl⟩
    have hVpos : (0 : ℝ) < V := hVdef ▸ hV
    have hS : HasSubgaussianMGF (fun ω => ∑ j, a j * ε j ω) V P := by
      have hterm : ∀ j ∈ Finset.univ, HasSubgaussianMGF (fun ω => a j * ε j ω)
          (Real.toNNReal (s j * a j ^ 2)) P := fun j _ =>
        hasSubgaussianMGF_const_mul (hsub j) (a j) (by
          rw [Real.coe_toNNReal _ (mul_nonneg (hA.pos j).le (sq_nonneg _)), mul_comm]
          exact mul_le_mul_of_nonneg_right (hc j) (sq_nonneg _))
      have hsum := HasSubgaussianMGF.sum_of_iIndepFun (X := fun j ω => a j * ε j ω)
        (hindep.comp (fun j x => a j * x) fun j => measurable_const_mul (a j)) hterm
      refine hasSubgaussianMGF_mono hsum (le_of_eq ?_)
      rw [← NNReal.coe_inj, hVdef, NNReal.coe_sum]
      exact Finset.sum_congr rfl fun j _ =>
        Real.coe_toNNReal _ (mul_nonneg (hA.pos j).le (sq_nonneg _))
    have hthr : 0 ≤ t * Real.sqrt V := mul_nonneg ht (Real.sqrt_nonneg _)
    have hexp : Real.exp (-(t * Real.sqrt V) ^ 2 / (2 * V)) = Real.exp (-t ^ 2 / 2) := by
      congr 1
      rw [mul_pow, Real.sq_sqrt hVpos.le]
      field_simp
    have h1 := hS.measure_ge_le hthr
    have h2 := hS.neg.measure_ge_le hthr
    rw [hexp] at h1 h2
    have hcover : {ω | t ^ 2 * ∑ j, s j * a j ^ 2 < (∑ j, a j * ε j ω) ^ 2}
        ⊆ {ω | t * Real.sqrt V ≤ ∑ j, a j * ε j ω}
          ∪ {ω | t * Real.sqrt V ≤ (-fun ω => ∑ j, a j * ε j ω) ω} := by
      intro ω hω
      have hω' : t ^ 2 * ∑ j, s j * a j ^ 2 < (∑ j, a j * ε j ω) ^ 2 := hω
      rw [← hVdef] at hω'
      have hsq : (t * Real.sqrt V) ^ 2 < (∑ j, a j * ε j ω) ^ 2 := by
        rwa [mul_pow, Real.sq_sqrt hVpos.le]
      have habs := sq_lt_sq.1 hsq
      rw [abs_of_nonneg hthr] at habs
      rcases lt_abs.1 habs with h3 | h3
      · exact Or.inl h3.le
      · exact Or.inr h3.le
    calc P.real {ω | t ^ 2 * ∑ j, s j * a j ^ 2 < (∑ j, a j * ε j ω) ^ 2}
        ≤ P.real ({ω | t * Real.sqrt V ≤ ∑ j, a j * ε j ω}
            ∪ {ω | t * Real.sqrt V ≤ (-fun ω => ∑ j, a j * ε j ω) ω}) := measureReal_mono hcover
      _ ≤ _ := (measureReal_union_le _ _).trans (by linarith)

end IsRidgeGram

end CMGP
