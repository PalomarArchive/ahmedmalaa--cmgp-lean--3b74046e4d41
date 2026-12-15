# Lean 4 formalization of Theorems 2 to 5 of "Bayesian Inference of Individualized Treatment Effects using Multi-task Gaussian Processes"

Source: Ahmed M. Alaa and Mihaela van der Schaar, [Bayesian Inference of Individualized Treatment Effects using Multi-task Gaussian Processes](https://arxiv.org/abs/1704.02801v2), NIPS 2017. The formalization follows the new results in Section 4 which adds Theorems 3 to 5. Theorem 6 below is not in that manuscript. It was developed during this formalization; no literature search was made for it, and its novelty is unknown.

## Setting

Each of `n` subjects has features `X_i`, a treatment assignment `W_i ∈ {0, 1}` and potential outcomes `Y_i^(w) = f_w(X_i) + ε_{i,w}`. The factual outcome `Y_i^(W_i)` is observed; the counterfactual outcome `Y_i^(1-W_i)` is not. The individualized treatment effect is the latent difference `T = f_1 - f_0`. The paper places a multi-task Gaussian process prior `f ∼ GP(0, K_θ)` on `f = (f_0, f_1)`.

Two error measures appear below, and they are different quantities.

- **Latent-effect PEHE** (Theorems 5 and 6). The squared error of an estimate `T̂` against the latent effect: `(T̂(x) - T(x))²` at a point, its integral over `x` for the PEHE, and `(1/n) Σ_i (T̂(X_i) - T(X_i))²` for the in-sample PEHE.
- **Oracle loss** (Theorem 2). Equation (4) of the paper compares the estimated effect with the difference of the two noisy potential outcomes:

      L̂(f̂) = (1/n) Σ_i ( f̂_1(X_i) - f̂_0(X_i) - (Y_i^(1) - Y_i^(0)) )² .

  The paper calls its posterior expectation given the data, `R(θ, f̂; D) = E_θ[L̂(f̂) | D]`, the Bayesian PEHE risk. Because the target contains the noise of both outcomes, this risk includes the counterfactual noise variance. It can be positive when the latent-effect error is zero: if both latent outcomes are known to be zero and the estimate is zero, the latent-effect error is zero, while the oracle risk is `(1/n) Σ_i ((Y_i^(W_i))² + Var[ε_{i,1-W_i}])`, which contains the counterfactual noise variance.

Theorem 2 gives a theoretical criterion for the hyper-parameter `θ`,

    Q(θ) = ‖Y^(W) - E_θ[f | D]‖₂² + ‖Var_θ[Y^(1-W) | D]‖₁ ,

the squared error on the factual outcomes plus the total posterior variance of the counterfactual outcomes ("risk-based empirical Bayes"). The paper's Algorithm 1 minimizes a leave-one-out objective instead. The results below concern `Q`; the leave-one-out objective is not formalized.

Theorems 3 to 6 are formalized in a feature space of the kernel, where a function is represented by a feature vector. The RKHS norm of a function is the minimum of the norms of the vectors that represent it. The Lean penalties (Theorem 3) and norm bounds (Theorems 5 and 6) use the norm of the particular vector supplied. That norm equals the RKHS norm for the canonical feature map into the kernel's RKHS, or for a minimum-norm representing vector, and can be larger otherwise: adding a component orthogonal to all feature vectors keeps the function and increases the norm, which changes a penalty and can make a chosen vector exceed a stated bound.

In Theorems 3 to 6 the model's noise standard deviations are strictly positive in both arms. This makes the factual covariance invertible, so the closed-form posterior quantities are the ones intended. The one statement without this hypothesis is `theorem3_posteriorMean`, an algebraic identity between two closed forms.

## Results

**Theorem 2 (risk-based empirical Bayes).** For the posterior mean estimator `f̂_θ = E_θ[f | D]`, the posterior expectation of the oracle loss (the Bayesian PEHE risk) is `R(θ, f̂_θ; D) = Q(θ) / n`, so the minimizers of that risk are the minimizers of `Q`. This is a statement about the oracle loss against the noisy potential outcomes, not about the latent-effect PEHE. In the two statements for an arbitrary posterior law, means are Mathlib integrals, which are zero for a latent value that is not integrable; they are ordinary posterior means when the latent values are integrable, as they are in the model-level statements.

**Theorem 3 (multi-task priors as regularizers).** For a separable kernel `K_θ = B k` with `B ≻ 0` and strictly positive noise standard deviations, let `v_T = eᵀBe`, `γ = (b₀₁ - b₀₀) / v_T` and `v_m = det B / v_T`. Let `f̂₀, f̂₁` be the posterior means of the two potential-outcome functions and `T̂ = f̂₁ - f̂₀`. In the coordinates `(f₀, T)` (baseline, treatment effect), the pair `(f̂₀, T̂)` is the unique minimizer over pairs of feature vectors of

    Σ_i σ_{W_i}⁻² (Y_i - f₀(X_i) - W_i T(X_i))² + ‖T‖² / v_T + ‖f₀ - γT‖² / v_m .

The corresponding fitted potential-outcome functions are `(f̂₀, f̂₁) = (f̂₀, f̂₀ + T̂)`. The two penalties are squared feature-vector norms, equal to `‖·‖²_{H_k}` for the canonical feature map of `k`.

**Theorem 4 (counterfactual variance as a balancing criterion).** For strictly positive noise standard deviations, with `n_w` the size of arm `w`,

    ‖Var_θ[Y^(1-W) | D]‖₁ ≥ n₁ KMM_θ(P̂₁, P̂₀) + n₀ KMM_θ(P̂₀, P̂₁) + n₁σ₀² + n₀σ₁² ,

where `KMM_θ(P̂_w, P̂_{1-w})` is the infimum of `‖μ_w - Σ_j a_j Φ_θ(X_j) u_{W_j}‖² + Σ_j σ²_{W_j} a_j²` over weights `a` on all units, and `μ_w` is the mean counterfactual representation of arm `w`.

**Theorem 5 (frequentist bounds on the latent-effect PEHE).** Fix `θ`, the features and the assignments, with model noise standard deviations `σ₀, σ₁ > 0`. Suppose the true function is represented by a feature vector `β` with `‖β‖ ≤ B` (the bound is on the supplied vector; for the canonical feature map it is `‖f‖_{H_{K_θ}} ≤ B`), and the factual noise variables are independent and centred with variances at most the model's `σ²_{W_j}`. Then `E_ε (T̂_θ(x) - T(x))² ≤ max(1, B²) Var_θ[T(x) | D]` for every `x`, hence `E_ε[PEHE] ≤ max(1, B²) ∫ Var_θ[T(x) | D] dP(x)` for a test-feature distribution under which the kernel evaluations are measurable and the posterior variance is integrable. If in addition the model's noise standard deviations are equal in the two arms, `σ₀ = σ₁`, the expected in-sample PEHE is at most `(2 max(1, B²) / n) ‖Var_θ[Y^(1-W) | D]‖₁`. The in-sample bound can fail without `σ₀ = σ₁`.

**Theorem 6 (guarantee for minimizers of the criterion of Theorem 2; developed during this formalization, novelty unknown).** Let `Θ` be finite. Suppose that:

- every candidate `θ ∈ Θ` represents the same truth: the true latent values `f_w(X_i)` are represented in the feature space of every `θ` by a feature vector `β_θ` with `‖β_θ‖ ≤ B_θ`;
- every candidate has model noise standard deviations that are strictly positive in both arms and equal in the two arms, `σ_{θ,0} = σ_{θ,1} > 0`;
- the factual noise variables are independent and sub-Gaussian, and the model noise variance `σ²_{θ,W_i}` of every candidate is at least the variance proxy of `ε_i`.

Then with probability at least `1 - δ` over the noise, simultaneously for all `θ ∈ Θ`, the in-sample latent-effect PEHE satisfies

    (1/n) Σ_i (T̂_θ(X_i) - T(X_i))² ≤ (2 c_θ / n) ‖Var_θ[Y^(1-W) | D]‖₁ ≤ (2 c_θ / n) Q(θ),   c_θ = B_θ² + 2 log(2n|Θ|/δ).

Because the event does not depend on `θ`, the bound holds at any data-dependent choice of `θ`. With a common bound `B`, every minimizer `θ̂` of `Q`, the theoretical criterion of Theorem 2, has in-sample PEHE at most `(2c/n) min_θ Q(θ)`: up to the factor `2c/n`, that criterion is a certificate for the error of the estimate its minimizer selects. The guarantee is for minimizers of `Q`. It does not cover the leave-one-out objective that the paper's Algorithm 1 minimizes.

Theorem 6 is a union bound over the `n|Θ|` pairs `(θ, i)` applied to the bias and noise decomposition behind Theorem 5. Its constant is loose: in simulations the in-sample PEHE was a few per cent of the bound. Its assumptions are strong, as listed above. Whether a result of this kind already appears in the literature has not been checked.

## Advertised statements

`Challenge.lean` states twenty theorems in namespace `CMGP`, and `comparator.json` compares all of them with their proofs in `Solution.lean`. Theorems 3 to 6 are stated in a feature space of the kernel: a real inner product space `H`, with a function represented by a vector `v` and its value at a point by the inner product of `v` with the feature vector of the point. Norm bounds and penalties are on feature vectors, as explained under Setting. The kernel matrix at the data is the Gram matrix of the feature vectors. The closed-form expressions use Mathlib's matrix inverse, which is zero for a singular matrix.

Theorem 2:

- `theorem2_bayesianPEHERisk_posteriorMean`: the identity for the posterior expectation of the oracle loss, for an arbitrary posterior law of the latent values and counterfactual outcomes whose counterfactual-outcome means equal the latent means.
- `theorem2_riskBasedEmpiricalBayes`: a hyper-parameter minimizes the risk of its own posterior mean estimator if and only if it minimizes the objective.
- `theorem2_condExp`: the identity inside the Bayesian model, almost surely, for conditional expectation and conditional variance given the factual outcomes. The prior on `f` is arbitrary.
- `gaussianProcess_posteriorMean`, `gaussianProcess_counterfactualVariance`: in the multi-task Gaussian process model, the conditional mean of each latent value and the conditional variance of each counterfactual outcome are given by the Gaussian process regression formulas, almost surely.
- `theorem2_gaussianProcess`: the closed form of the risk in that model.
- `exists_isGaussianProcessModel`: the model exists for every positive semidefinite kernel matrix.

Theorem 3:

- `theorem3_posteriorMean`: an algebraic identity between two formulas, with no condition on `B` or the noise: the vector `f̂_w = Σ_j b_{w,W_j} c_j ψ_j`, with `c = (K_θ(X, X) + Σ)⁻¹ Y`, takes at each `X_i` the value of the closed-form expression `gpPosteriorMean`. Both are the posterior mean of `f_w(X_i)` when the factual covariance `K_θ(X, X) + Σ` is invertible and the data follow the Gaussian process model, which is what `gaussianProcess_posteriorMean` proves under positive noise standard deviations. For a singular factual covariance both sides are zero by convention and need not be a posterior mean.
- `theorem3_multiTaskRegularizer`: for `B ≻ 0` and positive noise standard deviations, the pair `(f̂₀, f̂₁ - f̂₀)` minimizes the objective above, in its coordinates `(f₀, T)`, over all pairs of vectors of the feature space.
- `theorem3_unique`: it is the only minimizer.

Theorem 4:

- `theorem4_kernelMeanMatching`: the inequality, with the posterior counterfactual variances in closed form.
- `theorem4_condVar`: the inequality for the conditional variances in the Gaussian process model, almost surely.
- `kernelMeanMatching_eq_posteriorVariance`: the infimum defining `KMM` equals the posterior variance of the linear functional represented by `μ_w`. This statement gives the value of the infimum. That it is attained, at the Gaussian process regression weights, is proved by the supporting lemma `CMGP.IsRidgeGram.ridgeMin_eq_ridgeObjective` in `CMGP/Ridge.lean`, which is not among the compared statements.

Theorem 5:

- `theorem5_pointwise`: for the linear functional represented by any vector `g`, the mean squared error of its posterior mean is at most `max(1, B²)` times its posterior variance, when the truth is represented by a feature vector of norm at most `B` and the noise is independent and centred with variances at most the model's.
- `theorem5_population`: the bound on `E_ε[PEHE]` for a test-feature measure, together with integrability of the squared error.
- `theorem5_inSample`: the in-sample bound on the latent-effect PEHE, under the additional hypothesis `σ₀ = σ₁`.
- `gaussianProcess_effectVariance`: in the Gaussian process model, the feature-space posterior variance at `Φ_θ(X_i) e` is the conditional variance of `T(X_i)`.

Theorem 6:

- `theorem6_selectionGuarantee`: the simultaneous bound, with both inequalities, under the three hypotheses listed above, including strictly positive model noise standard deviations in both arms.
- `theorem6_minimizer`: the consequence for every minimizer of `Q` in its closed form `gpEmpiricalBayesObjective`, with a common norm bound.
- `gaussianNoise_hasSubgaussianMGF`: centred Gaussian noise satisfies the noise hypothesis.

## How the proofs go

The Lean proofs follow these routes; `docs/` has paper-style versions for Theorems 3 to 6.

- Theorem 2: centre each counterfactual outcome at its posterior mean and expand the square. In the Gaussian case the conditional mean and variance are computed from the independence of the regression residual and the data.
- Theorems 4 to 6 rest on one fact (`CMGP/Ridge.lean`): the posterior variance of a linear functional represented by `g` is the minimum over weights `a` of `‖g - Σ_j a_j h_j‖² + Σ_j σ²_{W_j} a_j²`, with `h_j` the factual representations, attained at the Gaussian process weights.
- Theorem 3: the difference between the objective at an arbitrary pair and at the posterior mean is an explicit sum of squares (`multiTaskObjective_eq_add`), obtained from the normal equations after the change of variables `(m, T) = (f₀ - γT, f₁ - f₀)`.
- Theorem 4: the ridge objective is convex in `g`, so its minimum at the arm mean is at most the mean of the minima (Jensen).
- Theorem 5: the error is a bias term, bounded by Cauchy–Schwarz, plus a noise term with variance at most the ridge penalty; `(Bu + v)² ≤ max(1, B²)(u² + v²)` in expectation because the cross term has mean zero. The population bound uses Fubini.
- Theorem 6: the noise term is sub-Gaussian, a tail bound and a union bound over `(θ, i)` control all of them at once, and `(Bu + tv)² ≤ (B² + t²)(u² + v²)`.

## Repository map

- `Challenge.lean`: definitions and statements, with one `sorry` per advertised theorem.
- `Solution.lean`: the same statements, proved from the library.
- `CMGP/Defs.lean`, `CMGP/GaussianDefs.lean`, `CMGP/FeatureDefs.lean`: the definitions, identical to those in `Challenge.lean`.
- `CMGP/Posterior.lean`, `CMGP/Model.lean`: Theorem 2 for an arbitrary posterior law and in the model.
- `CMGP/GaussianConditioning.lean`, `CMGP/GaussianProcess.lean`, `CMGP/LinearFunctional.lean`, `CMGP/Existence.lean`: Gaussian conditioning, the regression equations, posteriors of linear functionals, and existence of the model.
- `CMGP/Ridge.lean`: the ridge characterization of the posterior variance.
- `CMGP/Separable.lean`: Theorem 3.
- `CMGP/KernelMeanMatching.lean`: Theorem 4.
- `CMGP/Frequentist.lean`, `CMGP/PEHEBounds.lean`: Theorem 5.
- `CMGP/Selection.lean`: Theorem 6.
- `docs/appendix_proofs_thm3-5.tex`, `docs/selection_guarantee.tex`: LaTeX fragments with paper-style proofs of Theorems 3 to 5 and the statement and proof of Theorem 6. They are informal companions; where they differ from the Lean statements, the Lean statements are what is checked.
- `SCOPE-AUDIT.md`: what is and is not formalized, and how each statement differs from the paper.

## Known limitations

See [SCOPE-AUDIT.md](SCOPE-AUDIT.md). The statements are adapted, not literal. No RKHS of functions is constructed: the feature-space formulation is the standard way to write these results, but the identification of a kernel's RKHS with a feature space is not formalized, and the formal norm bounds are on feature vectors, which coincide with RKHS norms only for the canonical feature map or a minimum-norm representing vector. The two arbitrary-posterior statements of Theorem 2 do not assume integrable latent values and use Mathlib's integral, which is zero for a non-integrable function. Closed forms use Mathlib's matrix inverse, so `theorem3_posteriorMean` is an identity between formulas and is a statement about posterior means only when the factual covariance is invertible. The selection guarantee is for the criterion `Q` of Theorem 2, not for the leave-one-out objective of the paper's algorithm. Theorem 2 concerns the oracle loss against the noisy potential outcomes, while Theorems 5 and 6 concern the latent-effect PEHE; Theorem 6 links the two only through the inequality between the counterfactual variance term and `Q`. The discrepancy `KMM` of Theorem 4 is defined here, with weights over both arms; the manuscript leaves its definition to an appendix, and with weights restricted to the opposite arm the inequality fails. Theorem 5 is proved without Gaussianity of the noise. Theorem 2's model-level statements and Theorem 4's model form hold almost surely. The remarks that follow Theorems 3 to 5 in the manuscript, Theorem 1, Algorithm 1 with its leave-one-out objective, the linear-coregionalization kernel and the experiments are outside this formalization.

## Reproduction

The project pins Lean `v4.35.0-rc2` and Mathlib `v4.35.0-rc2` through `lean-toolchain`, `lakefile.toml` and `lake-manifest.json`.

```sh
python3 scripts/check-lean-sources.py
lake exe cache get
lake build
ruby scripts/validate-formalization.rb
./scripts/verify-comparator.sh
```

`verify-comparator.sh` needs Linux with `bwrap`. `Challenge.lean` is above the registry's advisory size of 300 lines and 32 KiB and below its limits. Local checks on 14 December 2026 are recorded in SCOPE-AUDIT.md, with the SHA256 of `Challenge.lean` and `Solution.lean`. A local check is not Palomar acceptance.

To submit, push the final commit and [open the submission form](https://submit.palomar-registry.org/) with its full 40-character SHA.

## Provenance and review

The manuscript states that Theorems 3 to 5 were derived using Claude Opus 5.5 (Anthropic) and revised by the authors. Theorem 6 was developed during this formalization by an AI agent (Claude Fable 5.2, Anthropic), which also wrote the Lean statements, the definitions and the proofs; Lean checked them. No literature search was made for Theorem 6 and no claim of novelty is made. No human review of the Lean statements had been carried out when this snapshot was prepared; `formalization.yaml` records this and should be updated when the maintainer has read them. An earlier snapshot with the Theorem 2 statements alone was declined by Palomar on research interest; the package with Theorems 3 to 6 passed Palomar's mechanical verification twice, and this snapshot revises its documentation in response to the second editorial review. The Lean definitions, statements and proofs are unchanged from the verified snapshots; only comments and prose differ.

## Licence

The Lean formalization and its documentation are licensed under the Apache License, Version 2.0, as stated in `LICENSE` and `formalization.yaml`. The paper is a separately licensed source.
