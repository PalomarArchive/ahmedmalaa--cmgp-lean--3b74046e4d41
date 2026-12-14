module

public import Mathlib.Algebra.Order.Chebyshev
public import Mathlib.Algebra.Order.Star.Real
public import Mathlib.Analysis.InnerProductSpace.GramMatrix
public import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
public import Mathlib.LinearAlgebra.Matrix.PosDef

@[expose] public section

/-!
# Ridge-penalized approximation in an inner product space

For vectors `h₁, …, hₙ` of a real inner product space and positive penalties `s₁, …, sₙ`, the
quadratic `b ↦ ‖g - ∑ⱼ bⱼ hⱼ‖² + ∑ⱼ sⱼ bⱼ²` is minimized at `b = A⁻¹ k_g`, where
`A = (⟪hⱼ, hₗ⟫ + δⱼₗ sⱼ)` and `k_g = (⟪g, hⱼ⟫)ⱼ`, with minimum `‖g‖² - k_gᵀ A⁻¹ k_g`.

In the Gaussian process model the `hⱼ` are the factual representers, the `sⱼ` the noise
variances, and the minimum is the posterior variance of the linear functional represented by
`g`. This file contains the deterministic facts about this minimum that are used in the proofs
of Theorems 4, 5 and 6.
-/

namespace CMGP

open Matrix
open scoped RealInnerProductSpace

variable {n : ℕ} {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]

/-- The ridge objective `‖g - ∑ⱼ bⱼ hⱼ‖² + ∑ⱼ sⱼ bⱼ²`. -/
noncomputable def ridgeObjective (h : Fin n → H) (s : Fin n → ℝ) (g : H) (b : Fin n → ℝ) : ℝ :=
  ‖g - ∑ j, b j • h j‖ ^ 2 + ∑ j, s j * b j ^ 2

/-- The minimizing weights `A⁻¹ k_g`. -/
noncomputable def ridgeWeights (A : Matrix (Fin n) (Fin n) ℝ) (h : Fin n → H) (g : H) :
    Fin n → ℝ :=
  A⁻¹ *ᵥ fun j => ⟪g, h j⟫

/-- The minimum `‖g‖² - k_gᵀ A⁻¹ k_g` of the ridge objective. -/
noncomputable def ridgeMin (A : Matrix (Fin n) (Fin n) ℝ) (h : Fin n → H) (g : H) : ℝ :=
  ‖g‖ ^ 2 - (fun j => ⟪g, h j⟫) ⬝ᵥ (A⁻¹ *ᵥ fun j => ⟪g, h j⟫)

/-- `A` is the Gram matrix of `h` plus the diagonal matrix of positive penalties `s`. -/
structure IsRidgeGram (A : Matrix (Fin n) (Fin n) ℝ) (h : Fin n → H) (s : Fin n → ℝ) :
    Prop where
  apply_eq : ∀ j l, A j l = ⟪h j, h l⟫ + if j = l then s j else 0
  pos : ∀ j, 0 < s j

theorem ridgeObjective_nonneg (h : Fin n → H) {s : Fin n → ℝ} (hs : ∀ j, 0 ≤ s j) (g : H)
    (b : Fin n → ℝ) : 0 ≤ ridgeObjective h s g b :=
  add_nonneg (sq_nonneg _) (Finset.sum_nonneg fun j _ => mul_nonneg (hs j) (sq_nonneg _))

/-- For a symmetric matrix, `x ⬝ᵥ A *ᵥ y = y ⬝ᵥ A *ᵥ x`. -/
theorem dotProduct_mulVec_symm {A : Matrix (Fin n) (Fin n) ℝ} (hA : Aᵀ = A) (x y : Fin n → ℝ) :
    x ⬝ᵥ (A *ᵥ y) = y ⬝ᵥ (A *ᵥ x) := by
  rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose, hA, dotProduct_comm]

namespace IsRidgeGram

variable {A : Matrix (Fin n) (Fin n) ℝ} {h : Fin n → H} {s : Fin n → ℝ}

theorem posDef (hA : IsRidgeGram A h s) : A.PosDef := by
  have hsum : A = Matrix.gram ℝ h + Matrix.diagonal s := by
    ext j l
    simp [hA.apply_eq, Matrix.diagonal_apply]
  rw [hsum]
  exact Matrix.PosDef.posSemidef_add (Matrix.posSemidef_gram ℝ h) (Matrix.PosDef.diagonal hA.pos)

theorem isUnit_det (hA : IsRidgeGram A h s) : IsUnit A.det :=
  (Matrix.isUnit_iff_isUnit_det _).1 hA.posDef.isUnit

theorem apply_symm (hA : IsRidgeGram A h s) (j l : Fin n) : A j l = A l j := by
  rw [hA.apply_eq, hA.apply_eq, real_inner_comm]
  by_cases hjl : j = l
  · subst hjl
    rfl
  · simp [hjl, Ne.symm hjl]

theorem transpose_eq (hA : IsRidgeGram A h s) : Aᵀ = A := by
  ext j l
  exact hA.apply_symm l j

theorem mulVec_ridgeWeights (hA : IsRidgeGram A h s) (g : H) :
    A *ᵥ ridgeWeights A h g = fun j => ⟪g, h j⟫ := by
  rw [ridgeWeights, Matrix.mulVec_mulVec, Matrix.mul_nonsing_inv _ hA.isUnit_det,
    Matrix.one_mulVec]

/-- The posterior-mean pairing `k_g ⬝ᵥ A⁻¹ *ᵥ y` is the weighted sum `∑ⱼ aⱼ yⱼ`. -/
theorem dotProduct_inv_mulVec (hA : IsRidgeGram A h s) (g : H) (y : Fin n → ℝ) :
    (fun j => ⟪g, h j⟫) ⬝ᵥ (A⁻¹ *ᵥ y) = ∑ j, ridgeWeights A h g j * y j := by
  rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose, Matrix.transpose_nonsing_inv,
    hA.transpose_eq]
  rfl

/-- Expansion of the ridge objective in terms of `A`. -/
theorem ridgeObjective_eq (hA : IsRidgeGram A h s) (g : H) (b : Fin n → ℝ) :
    ridgeObjective h s g b
      = ‖g‖ ^ 2 - 2 * (b ⬝ᵥ fun j => ⟪g, h j⟫) + b ⬝ᵥ (A *ᵥ b) := by
  have hquad : b ⬝ᵥ (A *ᵥ b) = ‖∑ j, b j • h j‖ ^ 2 + ∑ j, s j * b j ^ 2 := by
    rw [← real_inner_self_eq_norm_sq, sum_inner]
    simp_rw [inner_sum, real_inner_smul_left, real_inner_smul_right]
    simp only [dotProduct, Matrix.mulVec, hA.apply_eq, add_mul, Finset.sum_add_distrib,
      Finset.mul_sum, mul_add, ite_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, ite_true]
    congr 1
    · refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun l _ => by ring
    · refine Finset.sum_congr rfl fun j _ => by ring
  have hcross : ⟪g, ∑ j, b j • h j⟫ = b ⬝ᵥ fun j => ⟪g, h j⟫ := by
    rw [inner_sum]
    simp [dotProduct, real_inner_smul_right]
  rw [ridgeObjective, norm_sub_sq_real, hcross, hquad]
  ring

/-- The ridge minimum is the value of the objective at the ridge weights. -/
theorem ridgeMin_eq_ridgeObjective (hA : IsRidgeGram A h s) (g : H) :
    ridgeMin A h g = ridgeObjective h s g (ridgeWeights A h g) := by
  rw [hA.ridgeObjective_eq, hA.mulVec_ridgeWeights, ridgeMin]
  have : (fun j => ⟪g, h j⟫) ⬝ᵥ (A⁻¹ *ᵥ fun j => ⟪g, h j⟫)
      = ridgeWeights A h g ⬝ᵥ fun j => ⟪g, h j⟫ := by
    rw [dotProduct_comm]
    rfl
  rw [this]
  ring

/-- The ridge weights minimize the ridge objective. -/
theorem ridgeMin_le_ridgeObjective (hA : IsRidgeGram A h s) (g : H) (b : Fin n → ℝ) :
    ridgeMin A h g ≤ ridgeObjective h s g b := by
  have hk := hA.mulVec_ridgeWeights g
  have hpsd := hA.posDef.posSemidef.dotProduct_mulVec_nonneg (b - ridgeWeights A h g)
  rw [star_trivial, Matrix.mulVec_sub, dotProduct_sub, sub_dotProduct, sub_dotProduct,
    dotProduct_mulVec_symm hA.transpose_eq (ridgeWeights A h g) b] at hpsd
  rw [hA.ridgeMin_eq_ridgeObjective, hA.ridgeObjective_eq, hA.ridgeObjective_eq, hk]
  rw [hk] at hpsd
  linarith

theorem ridgeMin_nonneg (hA : IsRidgeGram A h s) (g : H) : 0 ≤ ridgeMin A h g := by
  rw [hA.ridgeMin_eq_ridgeObjective]
  exact ridgeObjective_nonneg h (fun j => (hA.pos j).le) g _

/-- The ridge minimum at one of the vectors `h i` is at most its penalty. -/
theorem ridgeMin_self_le (hA : IsRidgeGram A h s) (i : Fin n) : ridgeMin A h (h i) ≤ s i := by
  classical
  refine (hA.ridgeMin_le_ridgeObjective (h i) (Pi.single i 1)).trans (le_of_eq ?_)
  have h1 : ∑ j, (Pi.single i (1 : ℝ) : Fin n → ℝ) j • h j = h i := by
    simp [Pi.single_apply, ite_smul]
  have h2 : ∑ j, s j * (Pi.single i (1 : ℝ) : Fin n → ℝ) j ^ 2 = s i := by
    simp [Pi.single_apply, ite_pow]
  rw [ridgeObjective, h1, h2]
  simp

/-- `q(x - y) ≤ 2 q(x) + 2 q(y)` for the ridge minimum `q`. -/
theorem ridgeMin_sub_le (hA : IsRidgeGram A h s) (x y : H) :
    ridgeMin A h (x - y) ≤ 2 * ridgeMin A h x + 2 * ridgeMin A h y := by
  refine (hA.ridgeMin_le_ridgeObjective (x - y)
    (fun j => ridgeWeights A h x j - ridgeWeights A h y j)).trans ?_
  rw [hA.ridgeMin_eq_ridgeObjective x, hA.ridgeMin_eq_ridgeObjective y]
  unfold ridgeObjective
  have hres : x - y - ∑ j, (ridgeWeights A h x j - ridgeWeights A h y j) • h j
      = (x - ∑ j, ridgeWeights A h x j • h j) - (y - ∑ j, ridgeWeights A h y j • h j) := by
    simp only [sub_smul, Finset.sum_sub_distrib]
    abel
  have hnorm : ∀ u v : H, ‖u - v‖ ^ 2 ≤ 2 * ‖u‖ ^ 2 + 2 * ‖v‖ ^ 2 := by
    intro u v
    have h1 := norm_sub_le u v
    have h2 : ‖u - v‖ ^ 2 ≤ (‖u‖ + ‖v‖) ^ 2 := by gcongr
    nlinarith [sq_nonneg (‖u‖ - ‖v‖)]
  have hsq : ∑ j, s j * (ridgeWeights A h x j - ridgeWeights A h y j) ^ 2
      ≤ 2 * ∑ j, s j * ridgeWeights A h x j ^ 2 + 2 * ∑ j, s j * ridgeWeights A h y j ^ 2 := by
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun j _ => ?_
    have := (hA.pos j).le
    nlinarith [sq_nonneg (ridgeWeights A h x j + ridgeWeights A h y j),
      mul_nonneg this (sq_nonneg (ridgeWeights A h x j + ridgeWeights A h y j))]
  rw [hres]
  linarith [hnorm (x - ∑ j, ridgeWeights A h x j • h j) (y - ∑ j, ridgeWeights A h y j • h j)]

end IsRidgeGram

/-- Jensen's inequality for the ridge objective: the objective at the mean of finitely many
pairs `(gᵢ, bᵢ)` is at most the mean of the objectives. -/
theorem card_mul_ridgeObjective_mean_le {ι : Type*} (h : Fin n → H) {s : Fin n → ℝ}
    (hs : ∀ j, 0 ≤ s j) (S : Finset ι) (hS : S.Nonempty) (g : ι → H) (b : ι → Fin n → ℝ) :
    (S.card : ℝ) * ridgeObjective h s ((1 / (S.card : ℝ)) • ∑ i ∈ S, g i)
        (fun j => (1 / (S.card : ℝ)) * ∑ i ∈ S, b i j)
      ≤ ∑ i ∈ S, ridgeObjective h s (g i) (b i) := by
  have hm : (0 : ℝ) < S.card := by exact_mod_cast hS.card_pos
  have hres : (1 / (S.card : ℝ)) • ∑ i ∈ S, g i
        - ∑ j, ((1 / (S.card : ℝ)) * ∑ i ∈ S, b i j) • h j
      = (1 / (S.card : ℝ)) • ∑ i ∈ S, (g i - ∑ j, b i j • h j) := by
    rw [Finset.sum_sub_distrib, smul_sub, Finset.sum_comm]
    simp only [mul_smul, Finset.sum_smul, Finset.smul_sum]
  have hnorm : ‖∑ i ∈ S, (g i - ∑ j, b i j • h j)‖ ^ 2
      ≤ S.card * ∑ i ∈ S, ‖g i - ∑ j, b i j • h j‖ ^ 2 := by
    have h1 : ‖∑ i ∈ S, (g i - ∑ j, b i j • h j)‖ ^ 2
        ≤ (∑ i ∈ S, ‖g i - ∑ j, b i j • h j‖) ^ 2 := by
      gcongr
      exact norm_sum_le _ _
    exact h1.trans sq_sum_le_card_mul_sum_sq
  have hsq : ∑ j, s j * (∑ i ∈ S, b i j) ^ 2 ≤ S.card * ∑ i ∈ S, ∑ j, s j * b i j ^ 2 := by
    rw [Finset.sum_comm, Finset.mul_sum]
    refine Finset.sum_le_sum fun j _ => ?_
    rw [← Finset.mul_sum, mul_left_comm]
    exact mul_le_mul_of_nonneg_left sq_sum_le_card_mul_sum_sq (hs j)
  have hobj : ridgeObjective h s ((1 / (S.card : ℝ)) • ∑ i ∈ S, g i)
        (fun j => (1 / (S.card : ℝ)) * ∑ i ∈ S, b i j)
      = (1 / (S.card : ℝ)) ^ 2 * (‖∑ i ∈ S, (g i - ∑ j, b i j • h j)‖ ^ 2
          + ∑ j, s j * (∑ i ∈ S, b i j) ^ 2) := by
    rw [ridgeObjective, hres, norm_smul, mul_pow, Real.norm_eq_abs, sq_abs, mul_add,
      Finset.mul_sum]
    congr 1
    refine Finset.sum_congr rfl fun j _ => by ring
  have hsum : ∑ i ∈ S, ridgeObjective h s (g i) (b i)
      = ∑ i ∈ S, ‖g i - ∑ j, b i j • h j‖ ^ 2 + ∑ i ∈ S, ∑ j, s j * b i j ^ 2 := by
    simp only [ridgeObjective, Finset.sum_add_distrib]
  rw [hobj, hsum]
  have hc : (S.card : ℝ) * ((1 / (S.card : ℝ)) ^ 2 * (S.card : ℝ)) = 1 := by
    field_simp
  calc (S.card : ℝ) * ((1 / (S.card : ℝ)) ^ 2 * (‖∑ i ∈ S, (g i - ∑ j, b i j • h j)‖ ^ 2
          + ∑ j, s j * (∑ i ∈ S, b i j) ^ 2))
      ≤ (S.card : ℝ) * ((1 / (S.card : ℝ)) ^ 2 * (S.card * ∑ i ∈ S, ‖g i - ∑ j, b i j • h j‖ ^ 2
          + S.card * ∑ i ∈ S, ∑ j, s j * b i j ^ 2)) := by
        gcongr
    _ = (S.card : ℝ) * ((1 / (S.card : ℝ)) ^ 2 * (S.card : ℝ))
          * (∑ i ∈ S, ‖g i - ∑ j, b i j • h j‖ ^ 2 + ∑ i ∈ S, ∑ j, s j * b i j ^ 2) := by ring
    _ = _ := by rw [hc, one_mul]

end CMGP
