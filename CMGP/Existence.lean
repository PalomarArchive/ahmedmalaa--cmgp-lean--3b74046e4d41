module

public import CMGP.GaussianDefs
public import Mathlib.Probability.Distributions.Gaussian.Multivariate
public import Mathlib.Probability.Distributions.Gaussian.HasGaussianLaw.Basic
public import Mathlib.Probability.Independence.Basic

public section

/-!
# The Gaussian process model exists

For every positive semidefinite kernel matrix and all noise standard deviations there is a
probability space carrying a model in the sense of `IsGaussianProcessModel`, so the hypotheses
of the Gaussian process theorems are satisfiable.
-/

namespace CMGP

open MeasureTheory ProbabilityTheory
open scoped NNReal

/-- **Non-vacuity.** Every positive semidefinite kernel matrix is realized by a model. -/
theorem exists_isGaussianProcessModel_of_posSemidef {n : ℕ}
    (K : Matrix (Fin n × Bool) (Fin n × Bool) ℝ) (hK : K.PosSemidef) (σ : Bool → ℝ≥0) :
    ∃ (Ω : Type) (_ : MeasurableSpace Ω) (P : Measure Ω) (f ε : Fin n → Bool → Ω → ℝ),
      IsGaussianProcessModel P f ε K σ := by
  classical
  let μf : Measure (EuclideanSpace ℝ (Fin n × Bool)) := multivariateGaussian 0 K
  let με : Measure (Fin n × Bool → ℝ) := Measure.pi fun p => gaussianReal 0 (σ p.2 ^ 2)
  have hfst : HasLaw (Prod.fst : EuclideanSpace ℝ (Fin n × Bool) × (Fin n × Bool → ℝ) → _)
      μf (μf.prod με) := (measurePreserving_fst (μ := μf) (ν := με)).hasLaw
  have hsnd : HasLaw (Prod.snd : EuclideanSpace ℝ (Fin n × Bool) × (Fin n × Bool → ℝ) → _)
      με (μf.prod με) := (measurePreserving_snd (μ := μf) (ν := με)).hasLaw
  have hfp : ∀ p : Fin n × Bool, HasLaw
      (fun ω : EuclideanSpace ℝ (Fin n × Bool) × (Fin n × Bool → ℝ) => ω.1 p)
      (gaussianReal 0 (K p p).toNNReal) (μf.prod με) := fun p => by
    have := (measurePreserving_eval_multivariateGaussian (μ := 0) hK (i := p)).fun_comp_hasLaw hfst
    simpa using this
  have hεp : ∀ p : Fin n × Bool, HasLaw
      (fun ω : EuclideanSpace ℝ (Fin n × Bool) × (Fin n × Bool → ℝ) => ω.2 p)
      (gaussianReal 0 (σ p.2 ^ 2)) (μf.prod με) := fun p =>
    (measurePreserving_eval (fun p : Fin n × Bool => gaussianReal 0 (σ p.2 ^ 2)) p).fun_comp_hasLaw hsnd
  refine ⟨EuclideanSpace ℝ (Fin n × Bool) × (Fin n × Bool → ℝ), inferInstance, μf.prod με,
    fun i w ω => ω.1 (i, w), fun i w ω => ω.2 (i, w), ?_⟩
  refine
    { measurable_f := fun i w => by fun_prop
      measurable_ε := fun i w => by fun_prop
      hasGaussianLaw_f := ?_
      integral_f := fun i w => (hfp (i, w)).integral_eq.trans integral_id_gaussianReal
      covariance_f := fun i w j v => ?_
      hasLaw_ε := fun i w => hεp (i, w)
      iIndepFun_ε := ?_
      indepFun_f_ε := ?_ }
  · exact hfst.hasGaussianLaw.map_equiv_fun (EuclideanSpace.equiv (Fin n × Bool) ℝ)
  · have := hfst.covariance_fun_comp (f := fun x => x (i, w)) (g := fun x => x (j, v))
      (by fun_prop) (by fun_prop)
    rw [this]
    exact covariance_eval_multivariateGaussian hK (i, w) (j, v)
  · exact (iIndepFun_iff_hasLaw_pi_pi hεp).2 hsnd
  · exact indepFun_prod (X := fun (x : EuclideanSpace ℝ (Fin n × Bool)) (p : Fin n × Bool) => x p)
      (Y := fun y : Fin n × Bool → ℝ => y) (by fun_prop) measurable_id

end CMGP
