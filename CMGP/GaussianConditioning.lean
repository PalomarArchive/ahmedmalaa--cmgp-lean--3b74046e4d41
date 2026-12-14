module

public import Mathlib.Probability.CondVar
public import Mathlib.Probability.ConditionalExpectation
public import Mathlib.Probability.Distributions.Gaussian.HasGaussianLaw.Basic
public import Mathlib.Probability.Distributions.Gaussian.HasGaussianLaw.Independence

public section

/-!
# Conditioning a centred Gaussian variable on a centred Gaussian vector

If `(T, V₁, …, V_k)` is jointly Gaussian and centred and the coefficients `c` solve the normal
equations `cov(T, V_j) = ∑ₗ c_l cov(V_l, V_j)`, then

* `E[T | V] = ∑ⱼ c_j V_j`, and
* `Var[T | V] = Var T - ∑ⱼ c_j cov(T, V_j)`,

almost surely. The proof is the classical one: the residual `T - ∑ⱼ c_j V_j` is jointly Gaussian
with `V` and uncorrelated with every `V_j`, hence independent of `V`.
-/

namespace CMGP

open MeasureTheory ProbabilityTheory

variable {Ω : Type*} {mΩ : MeasurableSpace Ω} {κ : Type*} [Fintype κ]

/-- A real random variable that is jointly Gaussian with a finite random vector and uncorrelated
with each of its coordinates is independent of the vector. -/
theorem indepFun_of_hasGaussianLaw_of_covariance_eq_zero {P : Measure Ω} {T : Ω → ℝ}
    {V : κ → Ω → ℝ} (hG : HasGaussianLaw (fun ω => (T ω, fun j => V j ω)) P)
    (hcov : ∀ j, cov[T, V j; P] = 0) :
    IndepFun T (fun ω j => V j ω) P := by
  let L : (ℝ × (κ → ℝ)) →L[ℝ] ((Unit → ℝ) × (κ → ℝ)) :=
    (ContinuousLinearMap.pi fun _ : Unit => ContinuousLinearMap.fst ℝ ℝ (κ → ℝ)).prod
      (ContinuousLinearMap.snd ℝ ℝ (κ → ℝ))
  have hL : HasGaussianLaw (fun ω => (fun _ : Unit => T ω, fun j => V j ω)) P := hG.map_fun L
  have h := hL.indepFun_of_covariance_eval (X := fun _ : Unit => T) (Y := V) fun _ j => hcov j
  exact h.comp (φ := fun v : Unit → ℝ => v ()) (ψ := id) (measurable_pi_apply ()) measurable_id

section Conditioning

variable (P : Measure Ω) (T : Ω → ℝ) (V : κ → Ω → ℝ)

local notation "𝔪" => MeasurableSpace.comap (fun ω j => V j ω) inferInstance

/-- **Gaussian conditioning**, centred case, in regression form. -/
theorem gaussian_condExp_condVar [IsProbabilityMeasure P]
    (hT : Measurable T) (hV : ∀ j, Measurable (V j))
    (hG : HasGaussianLaw (fun ω => (T ω, fun j => V j ω)) P)
    (hT0 : ∫ ω, T ω ∂P = 0) (hV0 : ∀ j, ∫ ω, V j ω ∂P = 0)
    (c : κ → ℝ) (hc : ∀ j, cov[T, V j; P] = ∑ l, c l * cov[V l, V j; P]) :
    (P[T | 𝔪] =ᵐ[P] fun ω => ∑ j, c j * V j ω) ∧
      (Var[T; P | 𝔪] =ᵐ[P] fun _ => Var[T; P] - ∑ j, c j * cov[T, V j; P]) := by
  classical
  have hm : 𝔪 ≤ mΩ := (measurable_pi_iff.2 hV).comap_le
  have hVm : ∀ j, Measurable[𝔪] (V j) := fun j =>
    (measurable_pi_apply j).comp (comap_measurable fun ω j => V j ω)
  have hT2 : MemLp T 2 P := hG.fst.memLp_two
  have hV2 : ∀ j, MemLp (V j) 2 P := fun j => (hG.snd.eval j).memLp_two
  have hcV2 : ∀ j, MemLp (fun ω => c j * V j ω) 2 P := fun j => (hV2 j).const_mul (c j)
  -- the linear predictor `S` and the residual `Z`
  obtain ⟨S, hS⟩ : ∃ S : Ω → ℝ, S = fun ω => ∑ j, c j * V j ω := ⟨_, rfl⟩
  obtain ⟨Z, hZ⟩ : ∃ Z : Ω → ℝ, Z = fun ω => T ω - S ω := ⟨_, rfl⟩
  have hS2 : MemLp S 2 P := by
    have hfun : S = ∑ j, fun ω => c j * V j ω := by
      rw [hS]
      funext ω
      simp
    rw [hfun]
    exact memLp_finsetSum' Finset.univ fun j _ => hcV2 j
  have hZ2 : MemLp Z 2 P := by
    rw [hZ]
    exact hT2.sub hS2
  have hSmeas : Measurable[𝔪] S := by
    rw [hS]
    exact Finset.measurable_sum _ fun j _ => (hVm j).const_mul (c j)
  have hZmeas : Measurable Z := by
    rw [hZ]
    exact hT.sub (hSmeas.mono hm le_rfl)
  -- the residual is uncorrelated with every `V j`
  have hcovS : ∀ (X : Ω → ℝ), MemLp X 2 P → cov[S, X; P] = ∑ l, c l * cov[V l, X; P] := by
    intro X hX
    rw [hS, covariance_fun_sum_left hcV2 hX]
    simp_rw [covariance_const_mul_left]
  have hcovZ : ∀ j, cov[Z, V j; P] = 0 := by
    intro j
    rw [hZ, covariance_fun_sub_left hT2 hS2 (hV2 j), hcovS _ (hV2 j), hc j, sub_self]
  -- joint Gaussianity of the residual with the vector
  have hZG : HasGaussianLaw (fun ω => (Z ω, fun j => V j ω)) P := by
    let L : (ℝ × (κ → ℝ)) →L[ℝ] (ℝ × (κ → ℝ)) :=
      (ContinuousLinearMap.fst ℝ ℝ (κ → ℝ)
        - ∑ j, c j • ((ContinuousLinearMap.proj j).comp (ContinuousLinearMap.snd ℝ ℝ (κ → ℝ)))).prod
        (ContinuousLinearMap.snd ℝ ℝ (κ → ℝ))
    have h := hG.map_fun L
    have hfun : (fun ω => L (T ω, fun j => V j ω)) = fun ω => (Z ω, fun j => V j ω) := by
      funext ω
      simp [L, hZ, hS]
    rwa [hfun] at h
  have hindep : Indep (MeasurableSpace.comap Z inferInstance) 𝔪 P :=
    (IndepFun_iff_Indep _ _ _).1 (indepFun_of_hasGaussianLaw_of_covariance_eq_zero hZG hcovZ)
  -- moments of the residual
  have hZ0 : ∫ ω, Z ω ∂P = 0 := by
    have hS0 : ∫ ω, S ω ∂P = 0 := by
      rw [hS, integral_finsetSum _ fun j _ => (hcV2 j).integrable one_le_two]
      simp [integral_const_mul, hV0]
    rw [hZ, integral_sub (hT2.integrable one_le_two) (hS2.integrable one_le_two), hT0, hS0,
      sub_zero]
  have hcovZS : cov[Z, S; P] = 0 := by
    rw [covariance_comm, hcovS _ hZ2]
    simp [covariance_comm (V _) Z, hcovZ]
  have hvarZ : ∫ ω, Z ω ^ 2 ∂P = Var[T; P] - ∑ j, c j * cov[T, V j; P] := by
    rw [← variance_of_integral_eq_zero hZmeas.aemeasurable hZ0,
      ← covariance_self hZmeas.aemeasurable]
    have h1 : cov[Z, Z; P] = cov[Z, T; P] - cov[Z, S; P] := by
      have := covariance_fun_sub_right hZ2 hT2 hS2
      rwa [← hZ] at this
    have h2 : cov[Z, T; P] = cov[T, T; P] - cov[S, T; P] := by
      rw [hZ]
      exact covariance_fun_sub_left hT2 hS2 hT2
    rw [h1, hcovZS, sub_zero, h2, covariance_self hT.aemeasurable, hcovS _ hT2]
    simp_rw [covariance_comm (V _) T]
  -- conditional expectations of the residual and its square
  have hZcond : P[Z | 𝔪] =ᵐ[P] fun _ => ∫ ω, Z ω ∂P :=
    condExp_indep_eq hZmeas.comap_le hm (comap_measurable Z).stronglyMeasurable hindep
  have hZsqcond : P[fun ω => Z ω ^ 2 | 𝔪] =ᵐ[P] fun _ => ∫ ω, Z ω ^ 2 ∂P :=
    condExp_indep_eq hZmeas.comap_le hm
      ((comap_measurable Z).pow_const 2).stronglyMeasurable hindep
  have hScond : P[S | 𝔪] = S :=
    condExp_of_stronglyMeasurable hm hSmeas.stronglyMeasurable (hS2.integrable one_le_two)
  have hTcond : P[T | 𝔪] =ᵐ[P] S := by
    have hTZS : T = Z + S := by
      funext ω
      simp [hZ]
    have h1 : P[Z + S | 𝔪] =ᵐ[P] P[Z | 𝔪] + P[S | 𝔪] :=
      condExp_add (hZ2.integrable one_le_two) (hS2.integrable one_le_two) _
    rw [← hTZS] at h1
    filter_upwards [h1, hZcond] with ω h1 h2
    rw [h1, Pi.add_apply, h2, hZ0, hScond, zero_add]
  refine ⟨by rw [← hS]; exact hTcond, ?_⟩
  have hsq : (T - P[T | 𝔪]) ^ 2 =ᵐ[P] fun ω => Z ω ^ 2 := by
    filter_upwards [hTcond] with ω h
    simp [h, hZ]
  refine (condExp_congr_ae hsq).trans ?_
  filter_upwards [hZsqcond] with ω h
  rw [h, hvarZ]

end Conditioning

end CMGP
