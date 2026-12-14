module

public import CMGP.PEHEBounds

public section

/-!
# Theorem 6: a guarantee for the selected hyper-parameter

A union bound over a finite set of hyper-parameters and the `n` subjects turns the tail bound
of `CMGP.Frequentist` into a bound on the in-sample PEHE that holds simultaneously for all
hyper-parameters, hence for any hyper-parameter chosen from the data.
-/

namespace CMGP

open MeasureTheory ProbabilityTheory Matrix
open scoped NNReal RealInnerProductSpace

variable {n : ℕ} {Ω : Type*} {mΩ : MeasurableSpace Ω} {P : Measure Ω}
  {Θ : Type*} [Fintype Θ] {H : Θ → Type*} [∀ θ, NormedAddCommGroup (H θ)]
  [∀ θ, InnerProductSpace ℝ (H θ)]

/-- **Theorem 6, variance form.** With probability at least `1 - δ` over sub-Gaussian noise,
simultaneously for all hyper-parameters, the in-sample PEHE is at most
`2 (B_θ² + 2 log(2 n |Θ| / δ)) / n` times the posterior counterfactual variance. -/
theorem measureReal_forall_inSamplePEHE_le_variance [IsProbabilityMeasure P]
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
          * ∑ i, |gpCounterfactualVariance W (Matrix.gram ℝ (Φ θ)) (σ θ) i|} := by
  classical
  -- rewrite the data in terms of the feature representation of each hyper-parameter
  have hy : ∀ θ ω, (fun j => fstar j (W j) + ε j ω)
      = fun j => ⟪β θ, Φ θ (j, W j)⟫ + ε j ω := fun θ ω => by
    funext j
    rw [hf]
  have hT : ∀ θ, (fun i => fstar i true - fstar i false)
      = fun i => ⟪β θ, Φ θ (i, true)⟫ - ⟪β θ, Φ θ (i, false)⟫ := fun θ => by
    funext i
    rw [hf, hf]
  rcases Nat.eq_zero_or_pos n with hn | hn
  · -- no subjects: both sides of the bound vanish
    subst hn
    have huniv : {ω | ∀ θ,
        inSamplePEHE W (Matrix.gram ℝ (Φ θ)) (σ θ) (fun j => fstar j (W j) + ε j ω)
            (fun i => fstar i true - fstar i false)
          ≤ 2 * (B θ ^ 2 + 2 * Real.log (2 * ((0 : ℕ) : ℝ) * Fintype.card Θ / δ)) / ((0 : ℕ) : ℝ)
            * ∑ i, |gpCounterfactualVariance W (Matrix.gram ℝ (Φ θ)) (σ θ) i|} = Set.univ := by
      ext ω
      simp [inSamplePEHE]
    rw [huniv, probReal_univ]
    linarith
  rcases isEmpty_or_nonempty Θ with hΘ | hΘ
  · have huniv : {ω | ∀ θ,
        inSamplePEHE W (Matrix.gram ℝ (Φ θ)) (σ θ) (fun j => fstar j (W j) + ε j ω)
            (fun i => fstar i true - fstar i false)
          ≤ 2 * (B θ ^ 2 + 2 * Real.log (2 * n * Fintype.card Θ / δ)) / n
            * ∑ i, |gpCounterfactualVariance W (Matrix.gram ℝ (Φ θ)) (σ θ) i|} = Set.univ := by
      ext ω
      simp
    rw [huniv, probReal_univ]
    linarith
  -- the threshold `t` with `t² = 2 log(2 n |Θ| / δ)`
  have hN : (0 : ℝ) < n * Fintype.card Θ := by
    have h1 : (0 : ℝ) < n := by exact_mod_cast hn
    have h2 : (0 : ℝ) < Fintype.card Θ := by exact_mod_cast Fintype.card_pos
    positivity
  have hN1 : (1 : ℝ) ≤ n * Fintype.card Θ := by
    have h1 : (1 : ℝ) ≤ n := by exact_mod_cast hn
    have h2 : (1 : ℝ) ≤ Fintype.card Θ := by exact_mod_cast Fintype.card_pos
    nlinarith
  have hL : (1 : ℝ) ≤ 2 * n * Fintype.card Θ / δ := by
    rw [le_div_iff₀ hδ]
    nlinarith
  have hτ : 0 ≤ 2 * Real.log (2 * n * Fintype.card Θ / δ) :=
    mul_nonneg zero_le_two (Real.log_nonneg hL)
  obtain ⟨t, ht0, ht⟩ : ∃ t : ℝ, 0 ≤ t ∧ t ^ 2 = 2 * Real.log (2 * n * Fintype.card Θ / δ) :=
    ⟨Real.sqrt _, Real.sqrt_nonneg _, Real.sq_sqrt hτ⟩
  have hexp : 2 * Real.exp (-t ^ 2 / 2) = δ / (n * Fintype.card Θ) := by
    have h1 : -t ^ 2 / 2 = -Real.log (2 * n * Fintype.card Θ / δ) := by
      rw [ht]
      ring
    rw [h1, Real.exp_neg, Real.exp_log (lt_of_lt_of_le zero_lt_one hL)]
    field_simp
  -- the bad events
  let bad : Θ × Fin n → Set Ω := fun p => {ω |
    (B p.1 ^ 2 + t ^ 2) * featurePosteriorVariance (Φ p.1) W (σ p.1)
        (Φ p.1 (p.2, true) - Φ p.1 (p.2, false))
      < (featurePosteriorMean (Φ p.1) W (σ p.1) (fun j => ⟪β p.1, Φ p.1 (j, W j)⟫ + ε j ω)
          (Φ p.1 (p.2, true) - Φ p.1 (p.2, false))
        - ⟪β p.1, Φ p.1 (p.2, true) - Φ p.1 (p.2, false)⟫) ^ 2}
  have hbad : ∀ p, P.real (bad p) ≤ δ / (n * Fintype.card Θ) := fun p => by
    rw [← hexp]
    exact (isRidgeGram (Φ p.1) W (σ p.1) (hσ p.1)).measureReal_sq_error_gt_le _ (β p.1)
      (hβ p.1) ε hindep hsub (hc p.1) ht0
  have hunion : P.real (⋃ p, bad p) ≤ δ := by
    refine (measureReal_iUnion_fintype_le bad).trans ?_
    refine (Finset.sum_le_sum fun p _ => hbad p).trans (le_of_eq ?_)
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_prod, Fintype.card_fin, nsmul_eq_mul]
    push_cast
    field_simp
  -- outside the bad events the bound holds for every hyper-parameter
  have hgood : (⋃ p, bad p)ᶜ ⊆ {ω | ∀ θ,
      inSamplePEHE W (Matrix.gram ℝ (Φ θ)) (σ θ) (fun j => fstar j (W j) + ε j ω)
          (fun i => fstar i true - fstar i false)
        ≤ 2 * (B θ ^ 2 + 2 * Real.log (2 * n * Fintype.card Θ / δ)) / n
          * ∑ i, |gpCounterfactualVariance W (Matrix.gram ℝ (Φ θ)) (σ θ) i|} := by
    intro ω hω θ
    rw [hy θ ω, hT θ, ← ht]
    refine inSamplePEHE_le_of_forall_sq_error_le (Φ θ) W (σ θ) (hσ θ) (hσeq θ) (β θ) _
      (add_nonneg (sq_nonneg _) (sq_nonneg _)) fun i => ?_
    by_contra hcon
    exact hω (Set.mem_iUnion.2 ⟨(θ, i), not_le.1 hcon⟩)
  have hcompl : 1 ≤ P.real (⋃ p, bad p)ᶜ + P.real (⋃ p, bad p) := by
    have h1 := measureReal_union_le (μ := P) (⋃ p, bad p)ᶜ (⋃ p, bad p)
    rwa [Set.compl_union_self, probReal_univ] at h1
  have hmono := measureReal_mono (μ := P) hgood
  linarith

/-- **Theorem 6.** With probability at least `1 - δ`, simultaneously for all hyper-parameters,
the in-sample PEHE is bounded by a multiple of the posterior counterfactual variance and hence
by the same multiple of the objective of Theorem 2. -/
theorem measureReal_forall_inSamplePEHE_le_objective [IsProbabilityMeasure P]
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
  refine (measureReal_forall_inSamplePEHE_le_variance Φ W σ hσ hσeq fstar β B hβ hf ε hindep c
    hsub hc hδ hδ1).trans (measureReal_mono fun ω hω θ => ⟨hω θ, ?_⟩)
  have hlog : 0 ≤ Real.log (2 * n * Fintype.card Θ / δ) := by
    rcases Nat.eq_zero_or_pos n with hn | hn
    · simp [hn]
    · have h1 : (1 : ℝ) ≤ n := by exact_mod_cast hn
      have h2 : (1 : ℝ) ≤ Fintype.card Θ := by
        have : 0 < Fintype.card Θ := Fintype.card_pos_iff.2 ⟨θ⟩
        exact_mod_cast this
      refine Real.log_nonneg ?_
      rw [le_div_iff₀ hδ]
      nlinarith
  exact mul_le_mul_of_nonneg_left
    (sum_abs_gpCounterfactualVariance_le_objective W (σ θ) _ _) (by positivity)

/-- **Theorem 6 at the risk-based empirical Bayes choice.** With a common norm bound `B`, with
probability at least `1 - δ` every minimizer `θ̂` of the objective of Theorem 2 has in-sample
PEHE at most `2 (B² + 2 log(2 n |Θ| / δ)) / n` times the minimum of the objective. -/
theorem measureReal_forall_minimizer_inSamplePEHE_le [IsProbabilityMeasure P]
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
  refine (measureReal_forall_inSamplePEHE_le_objective Φ W σ hσ hσeq fstar β (fun _ => B) hβ hf ε
    hindep c hsub hc hδ hδ1).trans (measureReal_mono fun ω hω θhat hmin θ => ?_)
  have hlog : 0 ≤ Real.log (2 * n * Fintype.card Θ / δ) := by
    rcases Nat.eq_zero_or_pos n with hn | hn
    · simp [hn]
    · have h1 : (1 : ℝ) ≤ n := by exact_mod_cast hn
      have h2 : (1 : ℝ) ≤ Fintype.card Θ := by
        have : 0 < Fintype.card Θ := Fintype.card_pos_iff.2 ⟨θ⟩
        exact_mod_cast this
      refine Real.log_nonneg ?_
      rw [le_div_iff₀ hδ]
      nlinarith
  exact ((hω θhat).1.trans (hω θhat).2).trans
    (mul_le_mul_of_nonneg_left (hmin θ) (by positivity))

end CMGP
