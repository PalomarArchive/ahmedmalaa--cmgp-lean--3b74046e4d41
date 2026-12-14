module

public import CMGP.Posterior
public import Mathlib.Probability.ConditionalExpectation

public section

/-!
# Theorem 2 inside a Bayesian model of the potential outcomes

Here the posterior is not an input: we work on a probability space carrying the latent values
`f_w(Xᵢ)` and the noise variables `εᵢ,w` of equation (2), condition on the σ-algebra generated
by the factual outcomes, and derive the risk identity almost surely. The only property of the
noise that is used is the one invoked in Appendix A: the counterfactual noise has mean zero and
is independent of the data.
-/

namespace CMGP

open MeasureTheory ProbabilityTheory

variable {n : ℕ} {Ω : Type*} {mΩ : MeasurableSpace Ω}

theorem dataSigmaAlgebra_le (W : Fin n → Bool) (Y : Fin n → Bool → Ω → ℝ)
    (hY : ∀ i w, Measurable (Y i w)) : dataSigmaAlgebra W Y ≤ mΩ :=
  (measurable_pi_iff.2 fun i => hY i (W i)).comap_le

theorem measurable_factual (W : Fin n → Bool) (Y : Fin n → Bool → Ω → ℝ) (i : Fin n) :
    Measurable[dataSigmaAlgebra W Y] (Y i (W i)) :=
  (measurable_pi_apply i).comp (comap_measurable fun ω (i : Fin n) => Y i (W i) ω)

/-- Conditional version of `integral_sq_sub_centered`: for `a` measurable with respect to the
conditioning σ-algebra, `E[(a - (c - E[c | m]))² | m] = a² + Var[c | m]` almost surely. -/
theorem condExp_sq_sub_centered_ae_eq (P : Measure Ω) [IsProbabilityMeasure P] (a c : Ω → ℝ)
    (ha2 : MemLp a 2 P) (hc2 : MemLp c 2 P) {m : MeasurableSpace Ω} (hm : m ≤ mΩ)
    (ha : StronglyMeasurable[m] a) :
    P[fun ω => (a ω - (c ω - (P[c | m]) ω)) ^ 2 | m]
      =ᵐ[P] fun ω => a ω ^ 2 + (Var[c; P | m]) ω := by
  have hcint : Integrable c P := hc2.integrable one_le_two
  have hb2 : MemLp (c - P[c | m]) 2 P := hc2.sub (hc2.condExp one_le_two)
  have hcond_b : P[c - P[c | m] | m] =ᵐ[P] 0 := by
    have h1 : P[c - P[c | m] | m] =ᵐ[P] P[c | m] - P[P[c | m] | m] :=
      condExp_sub hcint integrable_condExp m
    have h2 : P[P[c | m] | m] = P[c | m] :=
      condExp_of_stronglyMeasurable hm stronglyMeasurable_condExp integrable_condExp
    rw [h2] at h1
    filter_upwards [h1] with ω h
    simp [h]
  have hexp : (fun ω => (a ω - (c ω - (P[c | m]) ω)) ^ 2)
      = a ^ 2 + ((fun ω => -2 * a ω) * (c - P[c | m]) + (c - P[c | m]) ^ 2) := by
    funext ω
    simp only [Pi.add_apply, Pi.mul_apply, Pi.pow_apply, Pi.sub_apply]
    ring
  have ha_sq : Integrable (a ^ 2) P := ha2.integrable_sq
  have hb_sq : Integrable ((c - P[c | m]) ^ 2) P := hb2.integrable_sq
  have h2a : MemLp (fun ω => -2 * a ω) 2 P := ha2.const_mul (-2)
  have hab : Integrable ((fun ω => -2 * a ω) * (c - P[c | m])) P := h2a.integrable_mul hb2
  have h2a_sm : StronglyMeasurable[m] (fun ω => -2 * a ω) := ha.const_mul (-2)
  have e1 : P[a ^ 2 + ((fun ω => -2 * a ω) * (c - P[c | m]) + (c - P[c | m]) ^ 2) | m]
      =ᵐ[P] P[a ^ 2 | m] + P[(fun ω => -2 * a ω) * (c - P[c | m]) + (c - P[c | m]) ^ 2 | m] :=
    condExp_add ha_sq (hab.add hb_sq) m
  have e2 : P[(fun ω => -2 * a ω) * (c - P[c | m]) + (c - P[c | m]) ^ 2 | m]
      =ᵐ[P] P[(fun ω => -2 * a ω) * (c - P[c | m]) | m] + P[(c - P[c | m]) ^ 2 | m] :=
    condExp_add hab hb_sq m
  have e3 : P[(fun ω => -2 * a ω) * (c - P[c | m]) | m]
      =ᵐ[P] (fun ω => -2 * a ω) * P[c - P[c | m] | m] :=
    condExp_mul_of_stronglyMeasurable_left h2a_sm hab (hb2.integrable one_le_two)
  have e4 : P[a ^ 2 | m] = a ^ 2 := condExp_of_stronglyMeasurable hm (ha.pow 2) ha_sq
  rw [hexp]
  filter_upwards [e1, e2, e3, hcond_b] with ω h1 h2 h3 h4
  rw [h1, Pi.add_apply, h2, Pi.add_apply, h3, Pi.mul_apply, h4, e4]
  simp [condVar]

section Model

variable (P : Measure Ω) (W : Fin n → Bool) (f ε : Fin n → Bool → Ω → ℝ)

local notation "𝒟" => dataSigmaAlgebra W (potentialOutcome f ε)
local notation "Y" => potentialOutcome f ε

/-- Because the counterfactual noise has mean zero and is independent of the data, the
conditional mean of the counterfactual outcome is the conditional mean of the latent value:
`E[Yᵢ^(1-Wᵢ) | D] = E[f_{1-Wᵢ}(Xᵢ) | D]`. -/
theorem condExp_counterfactual_ae_eq [IsProbabilityMeasure P]
    (hf_meas : ∀ i w, Measurable (f i w)) (hε_meas : ∀ i w, Measurable (ε i w))
    (hf : ∀ i w, MemLp (f i w) 2 P) (hε : ∀ i w, MemLp (ε i w) 2 P)
    (hε_mean : ∀ i, ∫ ω, ε i (!W i) ω ∂P = 0)
    (hε_indep : ∀ i, Indep (MeasurableSpace.comap (ε i (!W i)) inferInstance) 𝒟 P) (i : Fin n) :
    P[Y i (!W i) | 𝒟] =ᵐ[P] P[f i (!W i) | 𝒟] := by
  have hYmeas : ∀ i w, Measurable (Y i w) := fun i w => (hf_meas i w).add (hε_meas i w)
  have hle : 𝒟 ≤ mΩ := dataSigmaAlgebra_le W Y hYmeas
  have h1 : P[Y i (!W i) | 𝒟] =ᵐ[P] P[f i (!W i) | 𝒟] + P[ε i (!W i) | 𝒟] :=
    condExp_add ((hf i _).integrable one_le_two) ((hε i _).integrable one_le_two) 𝒟
  have h2 : P[ε i (!W i) | 𝒟] =ᵐ[P] fun _ => ∫ ω, ε i (!W i) ω ∂P :=
    condExp_indep_eq (hε_meas i _).comap_le hle (comap_measurable _).stronglyMeasurable
      (hε_indep i)
  filter_upwards [h1, h2] with ω h1 h2
  rw [h1, Pi.add_apply, h2, hε_mean i, add_zero]

/-- **Theorem 2, conditional-expectation form.** In the model `Yᵢ^(w) = f_w(Xᵢ) + εᵢ,w`, the
conditional expectation given the data of the oracle loss of the posterior mean estimator is,
almost surely, `1/n` times the empirical factual error plus the total conditional variance of
the counterfactual outcomes. -/
theorem condExp_empiricalPEHE_ae_eq [IsProbabilityMeasure P]
    (hf_meas : ∀ i w, Measurable (f i w)) (hε_meas : ∀ i w, Measurable (ε i w))
    (hf : ∀ i w, MemLp (f i w) 2 P) (hε : ∀ i w, MemLp (ε i w) 2 P)
    (hε_mean : ∀ i, ∫ ω, ε i (!W i) ω ∂P = 0)
    (hε_indep : ∀ i, Indep (MeasurableSpace.comap (ε i (!W i)) inferInstance) 𝒟 P) :
    P[fun ω => empiricalPEHE W (fun i w => (P[f i w | 𝒟]) ω)
        (fun i => Y i (W i) ω) (fun i => Y i (!W i) ω) | 𝒟]
      =ᵐ[P] fun ω => (1 / (n : ℝ)) *
        (∑ i, (Y i (W i) ω - (P[f i (W i) | 𝒟]) ω) ^ 2
          + ∑ i, |(Var[Y i (!W i); P | 𝒟]) ω|) := by
  have hYmeas : ∀ i w, Measurable (Y i w) := fun i w => (hf_meas i w).add (hε_meas i w)
  have hYL2 : ∀ i w, MemLp (Y i w) 2 P := fun i w => (hf i w).add (hε i w)
  have hle : 𝒟 ≤ mΩ := dataSigmaAlgebra_le W Y hYmeas
  have hcondY := condExp_counterfactual_ae_eq P W f ε hf_meas hε_meas hf hε hε_mean hε_indep
  have ha_sm : ∀ i, StronglyMeasurable[𝒟] (fun ω => Y i (W i) ω - (P[f i (W i) | 𝒟]) ω) :=
    fun i => (measurable_factual W Y i).stronglyMeasurable.sub stronglyMeasurable_condExp
  have ha_L2 : ∀ i, MemLp (fun ω => Y i (W i) ω - (P[f i (W i) | 𝒟]) ω) 2 P := fun i =>
    (hYL2 i _).sub ((hf i _).condExp one_le_two)
  set g : Fin n → Ω → ℝ := fun i ω =>
    ((Y i (W i) ω - (P[f i (W i) | 𝒟]) ω) - (Y i (!W i) ω - (P[Y i (!W i) | 𝒟]) ω)) ^ 2 with hg
  have hterm : ∀ i, P[g i | 𝒟]
      =ᵐ[P] fun ω => (Y i (W i) ω - (P[f i (W i) | 𝒟]) ω) ^ 2 + (Var[Y i (!W i); P | 𝒟]) ω :=
    fun i => condExp_sq_sub_centered_ae_eq P _ _ (ha_L2 i) (hYL2 i _) hle (ha_sm i)
  have hF : (fun ω => empiricalPEHE W (fun i w => (P[f i w | 𝒟]) ω)
      (fun i => Y i (W i) ω) (fun i => Y i (!W i) ω)) =ᵐ[P] (1 / (n : ℝ)) • ∑ i, g i := by
    filter_upwards [ae_all_iff.2 hcondY] with ω hω
    simp only [empiricalPEHE, Pi.smul_apply, Finset.sum_apply, smul_eq_mul, hg]
    congr 1
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [hω i]
    cases W i
    · simp only [treatmentIndicator_false, Bool.not_false]
      ring
    · simp only [treatmentIndicator_true, Bool.not_true]
      ring
  have hint : ∀ i ∈ Finset.univ, Integrable (g i) P := fun i _ =>
    ((ha_L2 i).sub ((hYL2 i _).sub ((hYL2 i _).condExp one_le_two))).integrable_sq
  have hsum : P[∑ i, g i | 𝒟] =ᵐ[P] ∑ i, P[g i | 𝒟] := condExp_finsetSum hint 𝒟
  have hsmul : P[(1 / (n : ℝ)) • ∑ i, g i | 𝒟] =ᵐ[P] (1 / (n : ℝ)) • P[∑ i, g i | 𝒟] :=
    condExp_smul _ _ 𝒟
  have hvar_nonneg : ∀ i, 0 ≤ᵐ[P] Var[Y i (!W i); P | 𝒟] := fun i =>
    condExp_nonneg (ae_of_all _ fun ω => sq_nonneg _)
  refine (condExp_congr_ae hF).trans ?_
  filter_upwards [hsmul, hsum, ae_all_iff.2 hterm, ae_all_iff.2 hvar_nonneg] with ω h1 h2 h3 h4
  rw [h1, Pi.smul_apply, h2, Finset.sum_apply, smul_eq_mul]
  congr 1
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [h3 i, abs_of_nonneg (h4 i)]

end Model

end CMGP
