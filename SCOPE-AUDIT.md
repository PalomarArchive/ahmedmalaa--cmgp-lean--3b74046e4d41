# Mathematical scope audit

Source: Ahmed M. Alaa and Mihaela van der Schaar, *Bayesian Inference of Individualized Treatment Effects using Multi-task Gaussian Processes*, NIPS 2017, arXiv:1704.02801v2, in the authors' revision of December 2026 (Theorem 2 and Appendix A revised; Theorems 3 to 5 added in Section 4). Theorem 6 is not in the manuscript. This is a statement inventory written with the formalization. It is not an independent fidelity review.

## Statement inventory

| Paper | Declaration in namespace `CMGP` | Scope and qualifications |
|---|---|---|
| Equation (2) | `potentialOutcome` | `Y_i^(w) = f_w(X_i) + ε_{i,w}` on a sample space; `f i w` stands for `f_w(X_i)`. |
| Equation (4) | `empiricalPEHE` | The oracle loss, with `f̂ᵀ(X_i) e` written `fhat i true - fhat i false` and `1 - 2 W_i` written with `treatmentIndicator`. |
| Equations (7), (13) | `bayesianPEHERisk` | The oracle loss integrated against a posterior law, which is an arbitrary measure. |
| Theorem 2, objective | `empiricalBayesObjective` | Squared 2-norm as a sum of squares; 1-norm as a sum of absolute values of variances. |
| Theorem 2, identity | `theorem2_bayesianPEHERisk_posteriorMean` | Any posterior law with square-integrable counterfactual outcomes and `E[Y_i^(1-W_i) | D] = E[f_{1-W_i}(X_i) | D]`. The factor `1/n` is explicit. |
| Theorem 2, minimizer | `theorem2_riskBasedEmpiricalBayes` | Equivalence of the two minimization conditions over an arbitrary hyper-parameter type. No existence claim. |
| Theorem 2 in the model (2) | `theorem2_condExp` | Almost sure identity between a conditional expectation and conditional variances given the σ-algebra of the factual outcomes. Any square-integrable `f` and noise; each counterfactual noise variable has mean zero and is independent of the factual outcomes. |
| Sections 3 and 5, model | `IsGaussianProcessModel` | Finite-dimensional marginal at the data of `f ∼ GP(0, K_θ)`, with independent `N(0, σ_w²)` noise independent of `f`. |
| Algorithm 1, line 13 | `factualCovariance` | `K_θ(X, X) + Σ`, indexed by subjects. |
| Algorithm 1, line 14 | `gaussianProcess_posteriorMean` | Almost sure identity for each latent value `f_w(X_i)`, both arms. Needs positive noise standard deviations. |
| Algorithm 1, line 15 | `gaussianProcess_counterfactualVariance` | Almost sure identity for the counterfactual outcome, so the counterfactual noise variance is included. |
| Theorem 2 for CMGPs | `theorem2_gaussianProcess` | Almost sure closed form of the risk, `1/n` times `gpEmpiricalBayesObjective`. |
| Not in the paper | `exists_isGaussianProcessModel` | The model exists for every positive semidefinite kernel matrix. |
| Theorem 3, kernel | `separableKernel` | `K_θ = B k` at the data: `B p.2 q.2 * ⟪ψ p.1, ψ q.1⟫`, with `ψ i` the feature vector of `X_i` for `k` and `B` indexed by `Bool`. |
| Theorem 3, `v_T`, `γ`, `v_m` | `effectVariance`, `sharedCoefficient`, `sharedVariance` | Formulas in the entries `b₀₀`, `b₀₁`, `b₁₁`; `v_T` is written `b₀₀ + b₁₁ - b₀₁ - b₀₁`, and `det B` as `b₀₀ b₁₁ - b₀₁²`. They agree with `eᵀBe` and `det B` for symmetric `B`. |
| Equation (8) | `multiTaskObjective` | `f₀, T` are vectors of the feature space; `f(X_i)` is `⟪f, ψ i⟫`; `W_i` is `treatmentIndicator (W i)`. |
| Theorem 3, posterior mean | `separablePosteriorMean`, `theorem3_posteriorMean` | The vector `Σ_j b_{w,W_j} c_j ψ_j`; its values at the data are the Gaussian process posterior means. Its values off the data are not discussed. |
| Theorem 3 | `theorem3_multiTaskRegularizer` | Minimality over all pairs of vectors, for `B` positive definite and `σ_w > 0`. |
| Not in the paper | `theorem3_unique` | Uniqueness of the minimizer. |
| Theorem 4, `n_w` | `armSize` | Number of units in arm `w`. |
| Theorem 4, `KMM` | `armMeanEmbedding`, `kernelMeanMatching` | Defined here; see difference 11. An infimum over all weight vectors in `ℝⁿ`. |
| Theorem 4 | `theorem4_kernelMeanMatching` | Deterministic inequality for `gpCounterfactualVariance` with kernel matrix `Matrix.gram ℝ Φ`. |
| Theorem 4 in the model | `theorem4_condVar` | Almost sure inequality for conditional variances in `IsGaussianProcessModel`. |
| Not in the paper | `kernelMeanMatching_eq_posteriorVariance` | The infimum is attained and equals `featurePosteriorVariance` at the arm mean. |
| Theorem 5, `T̂_θ(x)`, `Var_θ[T(x) | D]` | `featurePosteriorMean`, `featurePosteriorVariance` | Closed forms for the linear functional represented by a vector `g`; `g = Φ_θ(x) e` gives the treatment effect at `x`. |
| Theorem 5, meaning of the variance | `gaussianProcess_effectVariance` | In the model, `featurePosteriorVariance` at `Φ (i, true) - Φ (i, false)` is the conditional variance of `f_1(X_i) - f_0(X_i)`, almost surely. Stated at the features of the dataset only. |
| Theorem 5, pointwise | `theorem5_pointwise` | Any `g`; noise independent, centred, in `L²`, variances at most `σ²_{W_j}`; truth `β` with `‖β‖ ≤ B`. |
| Theorem 5, first bound | `theorem5_population` | Feature map `φ` with measurable evaluations, s-finite `μX`, integrable posterior variance. Conclusion: integrability for the product measure and the bound with the expectation over the noise outside. |
| Theorem 5, second bound | `inSamplePEHE`, `theorem5_inSample` | Needs `σ₀ = σ₁`. Right-hand side in closed form. |
| Not in the paper | `theorem6_selectionGuarantee` | Finite `Θ` with one feature space per hyper-parameter; sub-Gaussian noise; probability at least `1 - δ` for `0 < δ ≤ 1`; both inequalities inside one event. |
| Not in the paper | `theorem6_minimizer` | Common bound `B`; every minimizer of `gpEmpiricalBayesObjective` over `Θ`, compared with the objective at every `θ`. |
| Equation (2), noise | `gaussianNoise_hasSubgaussianMGF` | `N(0, v)` is sub-Gaussian with proxy `v`. |

## Differences from the paper

1. **Function values, not functions.** Features and treatment assignments are fixed, as the paper conditions on them. The potential-outcomes function enters Theorem 2 only through `f_w(X_i)`, so the formalization carries these `2n` values and no feature space or vvRKHS. Two subjects with equal features are not forced to share latent values; this is more general.
2. **Posterior as an input.** The first two statements take the posterior law given the data as an arbitrary probability measure. The identity between the posterior means of the counterfactual outcome and of the latent value, which Appendix A obtains from zero-mean noise independent of the data and of `f`, is a hypothesis there. `theorem2_condExp` proves that identity inside the model.
3. **No disintegration.** No regular conditional distribution is constructed, so there is no formal theorem saying that the conditional law in the model satisfies the hypotheses of the first two statements. The model-level statements use conditional expectation and conditional variance instead.
4. **Almost sure statements.** `theorem2_condExp` and the three Gaussian process statements hold almost surely with respect to the model. They do not assert the identity for one fixed dataset. In the Gaussian process case the right-hand sides are explicit functions of the data, which is the form used to select hyper-parameters.
5. **Minimizer.** The paper speaks of the minimizer `θ*`. The formal statement says that the set of minimizers of the risk equals the set of minimizers of the objective, and is silent on existence and uniqueness.
6. **Generality.** Gaussianity plays no role in the first three statements. In the Gaussian process statements the kernel matrix is any covariance matrix of the latent values; the linear-coregionalization form (9) is not used.
7. **Positive noise.** The Gaussian process statements assume `σ_w > 0` for both arms, which makes `K_θ(X, X) + Σ` invertible.
8. **Degenerate cases.** For `n = 0` both sides of every identity are `0`. Mathlib's integral, conditional expectation, variance and matrix inverse are total functions; the hypotheses of each statement make the quantities in it meaningful.

9. **Feature spaces, not RKHSs.** Theorems 3 to 6 are stated for a real inner product space `H` and feature vectors. A function of the RKHS is a vector `v`, its value at a point is the inner product of `v` with the point's feature vector, and its RKHS norm is `‖v‖`. For the canonical feature map of a kernel into its RKHS this is the paper's setting, but the construction of the RKHS and this identification are not formalized, and Mathlib's `RKHS` class is not used. `H` is not assumed complete. In Theorems 4 to 6 the representation `Φ (i, w)` of `f_w(X_i)` is an arbitrary family of vectors, so nothing forces the two arms to share a scalar kernel.
10. **Theorem 3.** The minimum is over all of `H`, which for the canonical feature map is `H_k`. The paper's "solves" is rendered as minimality; uniqueness is added. The statement does not say that the minimizing vectors are the posterior mean functions off the data; `theorem3_posteriorMean` identifies their values at the data, and their form `Σ_j b_{w,W_j} c_j k(·, X_j)` is the usual posterior mean function.
11. **Definition of KMM.** The manuscript defers the definition of the ridge-penalized kernel mean matching discrepancy to an appendix that the supplied manuscript does not contain. The definition used here takes weights on the units of both arms, matching the factual representations of all units to the mean counterfactual representation of one arm. With weights restricted to the opposite arm the inequality of Theorem 4 fails on random instances (18 of 500 in the numerical check below); this is not formalized. An empty arm contributes zero through Lean's division convention.
12. **Theorem 5.** The noise is not assumed Gaussian. Only the factual noise variables appear, and they are independent, centred and square-integrable with `Var[ε_j] ≤ σ²_{W_j}`. `B` is any real number bounding `‖β‖`. In `theorem5_population` the density `P(X = x) dx` is an arbitrary s-finite measure, measurability of the kernel evaluations and integrability of the posterior variance are hypotheses, and integrability of the squared error is a conclusion. The paper's bound is conditional on `(X, W)`; here they are fixed.
13. **Theorem 6.** New. The union bound needs a finite `Θ`. The truth must be represented, with the same latent values `fstar`, in the feature space of every `θ ∈ Θ`. The noise proxies must be at most `σ²_{θ, W_j}` for every `θ`, and `σ_{θ,0} = σ_{θ,1}`. The bound is for the in-sample PEHE. It involves the objective of Theorem 2, not the leave-one-out objective (11) that Algorithm 1 minimizes. For `n = 0` both sides are zero.
14. **Closed forms on the right.** In `theorem4_kernelMeanMatching`, `theorem5_inSample` and Theorem 6 the posterior counterfactual variances are the closed forms `gpCounterfactualVariance`; `gaussianProcess_counterfactualVariance` identifies them with the conditional variances in the model.

## Not formalized

Theorem 1 (representer theorem for the oracle); the construction of the vvRKHS of `K_θ`; the remarks following Theorems 2 to 5, including the discussion of regularization-induced confounding and the result the manuscript cites as "Theorem B.4", which the supplied manuscript does not contain; the variant of the in-sample bound of Theorem 5 for unequal noise variances (a remark in `docs/`, not in the manuscript); the leave-one-out objective (11); Algorithm 1 beyond its lines 13 to 15; the linear-coregionalization kernel (9); credible intervals; all experiments.

## Verification record

On 13 December 2026, with Lean `v4.35.0-rc2` and Mathlib at the revision pinned in `lake-manifest.json` (compiled from source):

- `lake build` succeeded for `Challenge`, `Solution` and `CMGP`.
- `#print axioms` for each of the twenty advertised theorems in `Solution` lists only `propext`, `Classical.choice` and `Quot.sound`. The library and `Solution.lean` contain no `sorry`.
- `lake comparator`, in its bubblewrap sandbox with the con-ron and nanoda kernels and Lean's kernel, accepted the solution for all twenty theorems. It was run directly with the toolchain's bundled kernels registered as `scripts/verify-comparator.sh` does; the script itself was not used because its `lake exe cache get` step had no network access.
- `python3 scripts/check-lean-sources.py` and `ruby scripts/validate-formalization.rb` passed.
- Challenge SHA256: `31b91ce5ec77fb2467b3380bea819645ec45b20e3db012c208c6ab712cff13a9`. Solution SHA256: `0b27bed4b0395564c2378b8675be7299df5bd40573f52a1151a54e7a17075914`.

Numerical sanity checks made before formalization, on random instances (not proofs, and not part of the repository): for Theorem 3, the largest relative gap between the two sides was `3.4e-13` over 200 instances; for Theorem 4, the inequality held in 500 of 500 instances with the definition above and failed in 18 of 500 with weights restricted to the opposite arm; for Theorem 5, the ratio of the left side to the right side was at most `0.80` (first bound) and `0.31` (second bound) over 500 instances; for Theorem 6, the event held in 10,000 of 10,000 noise draws over five settings, with the in-sample PEHE at most about 3% of the bound.

Not run on this snapshot: the documentation build, GitHub CI, and Palomar's verification and editorial review. No registration is claimed. No human has reviewed the Lean statements.

## Submission boundary

Do not describe this as a formalization of the paper. It covers Theorems 2 to 5 in the adapted forms above and a new Theorem 6. Whether the package meets Palomar's research-interest floor is for the registry's editorial review to decide. A Theorem 2 snapshot was declined on that ground; the reviewer's comment asked for conditions under which minimizing the objective yields a statistical guarantee, and Theorem 6 is offered as such a result. Its proof is short once Theorem 5 is in place, its constant is loose, and its assumptions are listed in difference 13.

Registry instructions: https://palomar-registry.org/how-to-submit ; https://github.com/PalomarRegistry/PalomarTemplate ; https://github.com/PalomarRegistry/PalomarPolicy/blob/main/CONTRIBUTING.md .
