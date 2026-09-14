# CROSS method and implementation

CROSS learns when to prefer one of two demonstration selectors for a query.
The hyperbolic branch emphasizes query-local proximity. The volume branch
selects relevant sets with less redundant semantic content. A prediction-aware
router retains the volume prediction by default and uses calibration evidence
to decide when to switch.

## Inputs and prediction pathways

Let `D_pool = {(x_i, y_i)}` be the labeled demonstration pool, `D_cal` a disjoint
calibration set drawn from training data, and `K` the demonstration budget.
The target language model `M` and prompt function `Phi` remain fixed. The two
selectors produce `S_H(q)` and `S_V(q)`, each containing `K` pool examples:

```text
pool text -- frozen target encoder -- learned projection -- Hyperbolic Top-K -- M(Phi) -- y_H
pool text -- frozen semantic encoder ---------------------- volume selection -- M(Phi) -- y_V
                                                                                         |
query + pool labels + label names ------------------ prediction-relative features --------|
                                                                                         v
                                                       calibration-trained conservative router
```

The subscripts `H` and `V` denote the hyperbolic and volume branches. Both
predictions exist before the router computes its decision. Test labels never
enter representation fitting, demonstration selection, feature extraction, or
the prediction API.

## 3.3 Target-aligned hyperbolic neighborhood distillation

### Frozen target embeddings define the teacher

For raw input text, extract the target model's final-layer token states `h_t`
and binary attention mask `m_t`. Equation (7) averages valid token states:

$$
e_i = \frac{\sum_t m_t h_t}{\sum_t m_t}.
$$

`masked_mean_pool` implements this operation and rejects fully masked sequences.
`encode_raw_texts` batches raw strings through a caller-supplied model and
tokenizer. It freezes the model and adds no class label, rationale, or chat
template. Its output consists of CPU float32 vectors.

### A bounded projection maps text into a Poincare ball

`HyperbolicRepresentation` implements the learnable projection `p_phi` from
Eq. (8). Input LayerNorm, a linear layer, GELU, and hidden LayerNorm produce a
hidden vector. Separate heads produce a unit direction and sigmoid-controlled
radius bounded by `r_max=1.5`. Their product is the tangent vector `u_i`.
The origin exponential map, Eq. (3), gives

$$
z_i = \exp_0^c(u_i)
    = \tanh(\sqrt{c}\lVert u_i\rVert)
      \frac{u_i}{\sqrt{c}\lVert u_i\rVert}.
$$

The curvature parameter is `c=1`, corresponding to sectional curvature `-1`.
The documented hidden width is 256 and the output dimension is 64.
`geometry.py` clips coordinates inside the ball and computes the Mobius-addition
distance from Eq. (4).

### Neighborhood KL trains only the projection

For each anchor in a training minibatch, choose its eight highest-cosine
neighbors in the frozen target embedding space, excluding the anchor. Write
this set as `N_i`. The teacher and student distributions share the same `N_i`:

$$
p_{ij} = \frac{\exp(\cos(e_i,e_j)/\tau_1)}
                    {\sum_{\ell\in N_i}\exp(\cos(e_i,e_\ell)/\tau_1)},
\qquad
p^c_{ij} = \frac{\exp(-d_c(z_i,z_j)/\tau_2)}
                      {\sum_{\ell\in N_i}\exp(-d_c(z_i,z_\ell)/\tau_2)}.
$$

`neighborhood_loss` minimizes the minibatch mean of `KL(p_i || p_i^c)` from
Eqs. (9)-(11). Both temperatures equal 0.1. The loss detaches teacher embeddings
and accepts no class labels. The neighborhood size shrinks for short final
batches, and a singleton batch contributes zero loss.

`fit_representation` uses AdamW with learning rate `1e-3`, weight decay `1e-2`,
betas `(0.9, 0.999)`, epsilon `1e-8`, and gradient clipping at 5.0. It shuffles
the pool each epoch and retains the final incomplete batch. It uses no scheduler
or early stopping. Set the PyTorch seed before constructing the projection;
the training seed controls the data-loader permutation.

### Geodesic proximity selects the hyperbolic set

Freeze the learned projection and encode the query through the same target
encoder. Equation (12) reduces to choosing the `K` smallest values of
`d_c(z(q), z_i)`. `hyperbolic_topk` returns the corresponding pool indices in
ascending distance order. It searches the whole pool by default, matching
Eq. (12). An optional candidate-index argument supports an external restriction.

## 3.4 Complementary diversity-oriented selection

### Query-conditioned quality weights the similarity kernel

Use normalized frozen semantic vectors for the kernel. Appendix A.5 identifies
the semantic encoder as `all-mpnet-base-v2`; it differs from the target-model
encoder used for hyperbolic learning. The caller supplies these vectors.

The default shortlist contains the 50 highest-cosine candidates. For candidate
`i`, `relevance_kernel` implements the main-text Eq. (13):

$$
r_i(q) = \exp\!\left(
 \frac{\cos(e(q),e_i)-\max_{j\in C(q)}\cos(e(q),e_j)}{2\tau}
\right),\qquad
G_{ij}=\frac{\cos(e_i,e_j)+1}{2}.
$$

It forms `L(q) = diag(r(q)) G diag(r(q))` with `tau=0.1`. Here `e` denotes
semantic-encoder vectors for this branch. The shifted cosine Gram matrix `G`
is positive semidefinite; diagonal quality weighting preserves that property.
The quality factor promotes query relevance, while the determinant favors
sets that span more semantic directions.

### Greedy volume growth approximates the subset objective

Equation (14) chooses a size-`K` principal submatrix with maximal determinant:

$$
S_V(q) \in \arg\max_{S\subseteq C(q),\ |S|=K} \det(L(q)_S).
$$

`volume_select` approximates this objective with greedy Cholesky residual
updates. At each step, it chooses the candidate with the largest residual
diagonal, then removes the selected direction's contribution from every
remaining residual. It returns the chosen examples in descending cosine
relevance order. Numerical rank exhaustion triggers a relevance-ordered fill
of remaining slots without repeated indices. This fallback is an explicit
implementation guard; greedy selection does not guarantee the global maximum.

## 3.5 Conservative routing over complementary selectors

### One inference interface produces both predictions

Equation (15) runs the same fixed target model and prompt function with each set:

$$
\hat y_H(q)=M(\Phi(S_H(q),q)),\qquad
\hat y_V(q)=M(\Phi(S_V(q),q)).
$$

`CROSS.branch_evidence` invokes one predictor callback with each ordered set.
The callback owns prompt construction, generation settings, and output parsing.
It returns a legal class identifier or `None`. The implementation maps unknown
class identifiers to `None` and skips routing on invalid predictions or agreement.
Both selectors still incur their prediction calls before this check.

### Five semantic differences and seven support features encode evidence

`RoutingFeatures` implements Eq. (16) and Appendix A.8. For each competing
predicted class, sort query similarities to that class's pool examples.
The first four statistics are the maximum and means over the top 3, 5, and 10
examples. The fifth is query similarity to the encoded class name. Subtract
the volume-class statistic from the hyperbolic-class statistic in all five cases.
If a class has fewer than the requested number of examples, use its available
examples; every predicted class must have at least one pool example.

Let `n(c)` count class `c` within the hyperbolic set, and let `M1` and `M2` be
the largest and second-largest counts, with `M2=0` for a single-class set.
The final seven features are

$$
\left[
\frac{n(\hat y_H)}K,\frac{n(\hat y_V)}K,
\frac{n(\hat y_H)-n(\hat y_V)}K,
\frac{M_1}K,\frac{M_1-M_2}K,
\mathbf{1}[n(\hat y_H)=M_1],\mathbf{1}[n(\hat y_V)=M_1]
\right].
$$

The default `K=10` recovers Eq. (27). All five semantic comparisons use the same
frozen semantic encoder for pool text, queries, and label names. These features
use neither test outcomes nor language-model confidence scores.

### Calibration maximizes rescued cases minus damaged cases

Keep calibration rows where the two valid predictions disagree and precisely
one branch is correct. A binary target is one for a hyperbolic-only win and zero
for a volume-only win. `ConservativeRouter` fits StandardScaler followed by
L2-regularized logistic regression with balanced classes, `C=0.1`, `lbfgs`,
and 2,000 maximum iterations.

Appendix A.9 supplies the calibration procedure. Collect out-of-fold scores
using `min(5, smaller_class_count)` stratified folds, fitting the scaler inside
each fold. Stop if fewer than two folds are possible. Search 100 thresholds
evenly spaced from 0.5 to 0.99 together with all observed out-of-fold scores.
For each threshold, compute

$$
R(t)=\sum_j\mathbf{1}[s_j\ge t]\mathbf{1}[\hat y_{H,j}=y_j]
                            \mathbf{1}[\hat y_{V,j}\ne y_j],
\qquad
D(t)=\sum_j\mathbf{1}[s_j\ge t]\mathbf{1}[\hat y_{H,j}\ne y_j]
                            \mathbf{1}[\hat y_{V,j}=y_j].
$$

Choose the threshold that maximizes `R(t)-D(t)`, then minimizes `D(t)`, then
maximizes the threshold itself. This implements Eqs. (18)-(20) with Appendix A.9's
candidate set and tie-breaking rule. Refit the scaler and classifier on all
actionable calibration rows, then freeze them and the selected threshold.

At inference, Eq. (17) returns the hyperbolic prediction only for a valid
disagreement with router score at least the threshold. Otherwise it returns
the volume prediction, including `None` when that default prediction is invalid.
The classifier's score and threshold do not imply a guaranteed population-level
accuracy improvement. `calibration_summary` records out-of-fold rescued, damaged,
and net-gain counts for inspection.

## Algorithm 1 as callable stages

1. Obtain raw-text target embeddings with `encode_raw_texts`, or supply a cached matrix.
2. Initialize `HyperbolicRepresentation` and train it with `fit_representation` on the pool.
3. Construct `CROSS` with aligned pool data, semantic vectors, and one fixed predictor.
4. Call `calibrate` on the disjoint train-derived calibration set.
5. Call `predict` with test texts and embeddings; this API accepts no test labels.

Algorithm 1 sketches router optimization inside its per-query loop. This package
first gathers the calibration evidence, then performs the batch fitting and
out-of-fold threshold selection detailed in Appendix A.9.
