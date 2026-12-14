module

public import CMGP.Defs

public section

/-!
# Theorem 2 at the level of the posterior law

The proof follows Appendix A of the paper: expand the square, integrate against the posterior
law of the counterfactual outcomes, and observe that the cross term vanishes because the
posterior mean of the counterfactual outcome equals the posterior mean of the latent value.
-/

namespace CMGP

open MeasureTheory ProbabilityTheory

variable {n : ℕ} {S : Type*} [MeasurableSpace S]

theorem treatmentIndicator_true : treatmentIndicator true = 1 := by simp [treatmentIndicator]

theorem treatmentIndicator_false : treatmentIndicator false = 0 := by simp [treatmentIndicator]

/-- Expanding a square around the mean: `E[(d - (c - E c))²] = d² + Var c`. This is the sum of the
terms `R₁`, `R₂`, `R₃` of equation (14) of the paper for a single subject. -/
theorem integral_sq_sub_centered (Q : Measure S) [IsProbabilityMeasure Q] (d : ℝ) (c : S → ℝ)
    (hc : MemLp c 2 Q) :
    ∫ s, (d - (c s - ∫ t, c t ∂Q)) ^ 2 ∂Q = d ^ 2 + Var[c; Q] := by
  have hint : Integrable c Q := hc.integrable one_le_two
  have hvar : Var[c; Q] = ∫ s, (c s - ∫ t, c t ∂Q) ^ 2 ∂Q :=
    variance_eq_integral hc.aestronglyMeasurable.aemeasurable
  generalize hm : ∫ t, c t ∂Q = m at hvar ⊢
  have hcm : MemLp (fun s => c s - m) 2 Q := hc.sub (memLp_const m)
  have hsq : Integrable (fun s => (c s - m) ^ 2) Q := hcm.integrable_sq
  have hcen : Integrable (fun s => c s - m) Q := hint.sub (integrable_const m)
  have h0 : ∫ s, (c s - m) ∂Q = 0 := by
    rw [integral_sub hint (integrable_const m), integral_const, hm]
    simp
  have hexp : ∀ s, (d - (c s - m)) ^ 2
      = d ^ 2 + ((-(2 * d)) * (c s - m) + (c s - m) ^ 2) := fun s => by ring
  simp_rw [hexp]
  have e1 : ∫ s, (d ^ 2 + ((-(2 * d)) * (c s - m) + (c s - m) ^ 2)) ∂Q
      = ∫ _, d ^ 2 ∂Q + ∫ s, ((-(2 * d)) * (c s - m) + (c s - m) ^ 2) ∂Q :=
    integral_add (integrable_const _) ((hcen.const_mul _).add hsq)
  have e2 : ∫ s, ((-(2 * d)) * (c s - m) + (c s - m) ^ 2) ∂Q
      = ∫ s, (-(2 * d)) * (c s - m) ∂Q + ∫ s, (c s - m) ^ 2 ∂Q :=
    integral_add (hcen.const_mul _) hsq
  rw [e1, e2, integral_const_mul, h0, integral_const, hvar]
  simp

/-- Pointwise rewriting of a summand of the oracle loss (4) evaluated at the posterior mean
estimator, as in the display preceding equation (14) of the paper. -/
theorem sq_term_eq (Q : Measure S) (W : Fin n → Bool) (yF : Fin n → ℝ)
    (f : Fin n → Bool → S → ℝ) (yC : Fin n → S → ℝ)
    (hmean : ∀ i, ∫ s, yC i s ∂Q = posteriorMean Q f i (!W i)) (i : Fin n) (s : S) :
    (posteriorMean Q f i true - posteriorMean Q f i false
        - (1 - 2 * treatmentIndicator (W i)) * (yC i s - yF i)) ^ 2
      = ((yF i - posteriorMean Q f i (W i)) - (yC i s - ∫ t, yC i t ∂Q)) ^ 2 := by
  rw [hmean i]
  cases W i
  · simp only [treatmentIndicator_false, Bool.not_false]
    ring
  · simp only [treatmentIndicator_true, Bool.not_true]
    ring

/-- **Theorem 2, risk identity.** The Bayesian PEHE risk of the posterior mean estimator equals
`1/n` times the empirical factual error plus the total posterior counterfactual variance. -/
theorem bayesianPEHERisk_posteriorMean_eq (Q : Measure S) [IsProbabilityMeasure Q]
    (W : Fin n → Bool) (yF : Fin n → ℝ) (f : Fin n → Bool → S → ℝ) (yC : Fin n → S → ℝ)
    (hyC : ∀ i, MemLp (yC i) 2 Q)
    (hmean : ∀ i, ∫ s, yC i s ∂Q = posteriorMean Q f i (!W i)) :
    bayesianPEHERisk W (posteriorMean Q f) yF Q yC
      = (1 / (n : ℝ)) * empiricalBayesObjective W yF Q f yC := by
  have hint : ∀ i ∈ Finset.univ, Integrable (fun s =>
      ((yF i - posteriorMean Q f i (W i)) - (yC i s - ∫ t, yC i t ∂Q)) ^ 2) Q := fun i _ =>
    ((memLp_const (yF i - posteriorMean Q f i (W i))).sub
      ((hyC i).sub (memLp_const (∫ t, yC i t ∂Q)))).integrable_sq
  unfold bayesianPEHERisk empiricalPEHE empiricalBayesObjective
  rw [integral_const_mul]
  congr 1
  simp_rw [sq_term_eq Q W yF f yC hmean]
  rw [integral_finsetSum _ hint, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [integral_sq_sub_centered Q _ _ (hyC i), abs_of_nonneg (variance_nonneg _ _)]

/-- **Theorem 2, minimizer.** A hyper-parameter minimizes the Bayesian PEHE risk of its own
posterior mean estimator if and only if it minimizes the objective of Theorem 2. -/
theorem isMinimizer_risk_iff_isMinimizer_objective {Θ : Type*}
    (Q : Θ → Measure S) [∀ θ, IsProbabilityMeasure (Q θ)]
    (W : Fin n → Bool) (yF : Fin n → ℝ) (f : Fin n → Bool → S → ℝ) (yC : Fin n → S → ℝ)
    (hyC : ∀ θ i, MemLp (yC i) 2 (Q θ))
    (hmean : ∀ θ i, ∫ s, yC i s ∂(Q θ) = posteriorMean (Q θ) f i (!W i)) (θstar : Θ) :
    (∀ θ, bayesianPEHERisk W (posteriorMean (Q θstar) f) yF (Q θstar) yC
        ≤ bayesianPEHERisk W (posteriorMean (Q θ) f) yF (Q θ) yC)
      ↔ ∀ θ, empiricalBayesObjective W yF (Q θstar) f yC
        ≤ empiricalBayesObjective W yF (Q θ) f yC := by
  simp_rw [fun θ => bayesianPEHERisk_posteriorMean_eq (Q θ) W yF f yC (hyC θ) (hmean θ)]
  rcases Nat.eq_zero_or_pos n with hn | hn
  · subst hn
    simp [empiricalBayesObjective]
  · have hpos : (0 : ℝ) < 1 / (n : ℝ) := by positivity
    exact forall_congr' fun θ => mul_le_mul_iff_right₀ hpos
