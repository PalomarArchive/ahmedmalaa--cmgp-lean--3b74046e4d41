module

public import CMGP.FeatureDefs
public import CMGP.GaussianProcess
public import CMGP.Ridge

public section

/-!
# Theorem 4: counterfactual variance and kernel mean matching
-/

namespace CMGP

open MeasureTheory ProbabilityTheory Matrix
open scoped NNReal RealInnerProductSpace

variable {n : ℕ} {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
  (Φ : Fin n × Bool → H) (W : Fin n → Bool) (σ : Bool → ℝ≥0)

/-- The covariance matrix of the factual outcomes is a ridge Gram matrix of the factual
representers. -/
theorem isRidgeGram (hσ : ∀ w, 0 < σ w) :
    IsRidgeGram (factualCovariance W (Matrix.gram ℝ Φ) σ) (fun j => Φ (j, W j))
      (fun j => (σ (W j) : ℝ) ^ 2) where
  apply_eq j l := by simp [factualCovariance]
  pos j := by
    have : (0 : ℝ) < σ (W j) := by exact_mod_cast hσ (W j)
    positivity

theorem featurePosteriorVariance_eq_ridgeMin (g : H) :
    featurePosteriorVariance Φ W σ g
      = ridgeMin (factualCovariance W (Matrix.gram ℝ Φ) σ) (fun j => Φ (j, W j)) g := rfl

theorem gpPosteriorMean_gram (y : Fin n → ℝ) (p : Fin n × Bool) :
    gpPosteriorMean W (Matrix.gram ℝ Φ) σ y p = featurePosteriorMean Φ W σ y (Φ p) := rfl

theorem gpCounterfactualVariance_gram (i : Fin n) :
    gpCounterfactualVariance W (Matrix.gram ℝ Φ) σ i
      = featurePosteriorVariance Φ W σ (Φ (i, !W i)) + (σ (!W i) : ℝ) ^ 2 := by
  have hk : crossCovariance W (Matrix.gram ℝ Φ) (i, !W i)
      = fun j => ⟪Φ (i, !W i), Φ (j, W j)⟫ := rfl
  simp only [gpCounterfactualVariance, featurePosteriorVariance, Matrix.gram_apply,
    real_inner_self_eq_norm_sq, hk]
  ring

theorem featurePosteriorVariance_nonneg (hσ : ∀ w, 0 < σ w) (g : H) :
    0 ≤ featurePosteriorVariance Φ W σ g :=
  (isRidgeGram Φ W σ hσ).ridgeMin_nonneg g

theorem gpCounterfactualVariance_gram_nonneg (hσ : ∀ w, 0 < σ w) (i : Fin n) :
    0 ≤ gpCounterfactualVariance W (Matrix.gram ℝ Φ) σ i := by
  rw [gpCounterfactualVariance_gram]
  exact add_nonneg (featurePosteriorVariance_nonneg Φ W σ hσ _) (sq_nonneg _)

theorem kernelMeanMatching_eq_iInf (w : Bool) :
    kernelMeanMatching Φ W σ w = ⨅ a : Fin n → ℝ, ridgeObjective (fun j => Φ (j, W j))
      (fun j => (σ (W j) : ℝ) ^ 2) (armMeanEmbedding Φ W w) a := rfl

theorem bddBelow_ridgeObjective (g : H) :
    BddBelow (Set.range fun a : Fin n → ℝ => ridgeObjective (fun j => Φ (j, W j))
      (fun j => (σ (W j) : ℝ) ^ 2) g a) :=
  ⟨0, by
    rintro _ ⟨a, rfl⟩
    exact ridgeObjective_nonneg _ (fun j => sq_nonneg _) g a⟩

/-- The infimum defining the kernel mean matching discrepancy equals the posterior variance of the
functional represented by the arm's mean counterfactual representation. Attainment, at the
ridge weights, is `IsRidgeGram.ridgeMin_eq_ridgeObjective`, used in the proof. -/
theorem kernelMeanMatching_eq (hσ : ∀ w, 0 < σ w) (w : Bool) :
    kernelMeanMatching Φ W σ w = featurePosteriorVariance Φ W σ (armMeanEmbedding Φ W w) := by
  have hA := isRidgeGram Φ W σ hσ
  rw [kernelMeanMatching_eq_iInf, featurePosteriorVariance_eq_ridgeMin]
  refine le_antisymm ?_ (le_ciInf fun a => hA.ridgeMin_le_ridgeObjective _ a)
  rw [hA.ridgeMin_eq_ridgeObjective]
  exact ciInf_le (bddBelow_ridgeObjective Φ W σ _) _

/-- One arm of Theorem 4: `n_w` times the kernel mean matching discrepancy is at most the sum
of the posterior variances of the counterfactual latent values of that arm. -/
theorem armSize_mul_kernelMeanMatching_le (hσ : ∀ w, 0 < σ w) (w : Bool) :
    (armSize W w : ℝ) * kernelMeanMatching Φ W σ w
      ≤ ∑ i ∈ Finset.univ.filter (fun i => W i = w),
          featurePosteriorVariance Φ W σ (Φ (i, !w)) := by
  have hA := isRidgeGram Φ W σ hσ
  rcases (Finset.univ.filter fun i => W i = w).eq_empty_or_nonempty with hS | hS
  · simp [armSize, hS]
  · have hJ := card_mul_ridgeObjective_mean_le (fun j => Φ (j, W j))
      (s := fun j => (σ (W j) : ℝ) ^ 2) (fun j => sq_nonneg _) _ hS (fun i => Φ (i, !w))
      (fun i => ridgeWeights (factualCovariance W (Matrix.gram ℝ Φ) σ) (fun j => Φ (j, W j))
        (Φ (i, !w)))
    have hle : kernelMeanMatching Φ W σ w ≤ ridgeObjective (fun j => Φ (j, W j))
        (fun j => (σ (W j) : ℝ) ^ 2) (armMeanEmbedding Φ W w)
        (fun j => (1 / (armSize W w : ℝ)) * ∑ i ∈ Finset.univ.filter (fun i => W i = w),
          ridgeWeights (factualCovariance W (Matrix.gram ℝ Φ) σ) (fun j => Φ (j, W j))
            (Φ (i, !w)) j) := by
      rw [kernelMeanMatching_eq_iInf]
      exact ciInf_le (bddBelow_ridgeObjective Φ W σ _) _
    calc (armSize W w : ℝ) * kernelMeanMatching Φ W σ w
        ≤ (armSize W w : ℝ) * ridgeObjective (fun j => Φ (j, W j))
            (fun j => (σ (W j) : ℝ) ^ 2) (armMeanEmbedding Φ W w)
            (fun j => (1 / (armSize W w : ℝ)) * ∑ i ∈ Finset.univ.filter (fun i => W i = w),
              ridgeWeights (factualCovariance W (Matrix.gram ℝ Φ) σ) (fun j => Φ (j, W j))
                (Φ (i, !w)) j) :=
          mul_le_mul_of_nonneg_left hle (Nat.cast_nonneg _)
      _ ≤ _ := by
          refine hJ.trans (le_of_eq (Finset.sum_congr rfl fun i _ => ?_))
          rw [featurePosteriorVariance_eq_ridgeMin, hA.ridgeMin_eq_ridgeObjective]

/-- **Theorem 4**, for the closed-form posterior variances. -/
theorem kernelMeanMatching_le_sum_gpCounterfactualVariance (hσ : ∀ w, 0 < σ w) :
    (armSize W true : ℝ) * kernelMeanMatching Φ W σ true
        + (armSize W false : ℝ) * kernelMeanMatching Φ W σ false
        + (armSize W true : ℝ) * (σ false : ℝ) ^ 2 + (armSize W false : ℝ) * (σ true : ℝ) ^ 2
      ≤ ∑ i, |gpCounterfactualVariance W (Matrix.gram ℝ Φ) σ i| := by
  have habs : ∑ i, |gpCounterfactualVariance W (Matrix.gram ℝ Φ) σ i|
      = ∑ i, (featurePosteriorVariance Φ W σ (Φ (i, !W i)) + (σ (!W i) : ℝ) ^ 2) :=
    Finset.sum_congr rfl fun i _ => by
      rw [abs_of_nonneg (gpCounterfactualVariance_gram_nonneg Φ W σ hσ i),
        gpCounterfactualVariance_gram]
  have hsplit := Finset.sum_filter_add_sum_filter_not Finset.univ (fun i => W i = true)
    (fun i => featurePosteriorVariance Φ W σ (Φ (i, !W i)) + (σ (!W i) : ℝ) ^ 2)
  have hfilter : (Finset.univ.filter fun i => ¬ W i = true)
      = Finset.univ.filter fun i => W i = false := by
    ext i
    simp
  have htrue : ∑ i ∈ Finset.univ.filter (fun i => W i = true),
      (featurePosteriorVariance Φ W σ (Φ (i, !W i)) + (σ (!W i) : ℝ) ^ 2)
      = ∑ i ∈ Finset.univ.filter (fun i => W i = true),
          featurePosteriorVariance Φ W σ (Φ (i, !true)) + (armSize W true : ℝ) * (σ false : ℝ) ^ 2 := by
    rw [armSize, ← nsmul_eq_mul, ← Finset.sum_const, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i hi => ?_
    rw [(Finset.mem_filter.1 hi).2]
    rfl
  have hfalse : ∑ i ∈ Finset.univ.filter (fun i => W i = false),
      (featurePosteriorVariance Φ W σ (Φ (i, !W i)) + (σ (!W i) : ℝ) ^ 2)
      = ∑ i ∈ Finset.univ.filter (fun i => W i = false),
          featurePosteriorVariance Φ W σ (Φ (i, !false)) + (armSize W false : ℝ) * (σ true : ℝ) ^ 2 := by
    rw [armSize, ← nsmul_eq_mul, ← Finset.sum_const, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i hi => ?_
    rw [(Finset.mem_filter.1 hi).2]
    rfl
  rw [habs, ← hsplit, hfilter, htrue, hfalse]
  linarith [armSize_mul_kernelMeanMatching_le Φ W σ hσ true,
    armSize_mul_kernelMeanMatching_le Φ W σ hσ false]

/-- **Theorem 4**, for the conditional variances in the Gaussian process model. -/
theorem kernelMeanMatching_le_sum_condVar {Ω : Type*} {mΩ : MeasurableSpace Ω} {P : Measure Ω}
    {f ε : Fin n → Bool → Ω → ℝ} (h : IsGaussianProcessModel P f ε (Matrix.gram ℝ Φ) σ)
    (hσ : ∀ w, 0 < σ w) :
    ∀ᵐ ω ∂P, (armSize W true : ℝ) * kernelMeanMatching Φ W σ true
        + (armSize W false : ℝ) * kernelMeanMatching Φ W σ false
        + (armSize W true : ℝ) * (σ false : ℝ) ^ 2 + (armSize W false : ℝ) * (σ true : ℝ) ^ 2
      ≤ ∑ i, |(Var[potentialOutcome f ε i (!W i); P |
          dataSigmaAlgebra W (potentialOutcome f ε)]) ω| := by
  filter_upwards [ae_all_iff.2 (condVar_counterfactual_ae_eq W h hσ)] with ω hω
  simp only [hω]
  exact kernelMeanMatching_le_sum_gpCounterfactualVariance Φ W σ hσ

end CMGP
