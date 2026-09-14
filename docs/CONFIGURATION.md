# Configuration

`configs/method.json` contains the projection, training, selection, and router
settings. The example loads the selection and router settings from this file;
it uses a smaller projection and two training epochs for a short CPU run.

## Projection and training

| Parameter | Default | Purpose |
| --- | --- | --- |
| `hidden_dim` | 256 | Projection hidden width |
| `output_dim` | 64 | Poincare-ball dimension |
| `curvature` | 1.0 | Positive magnitude of the negative sectional curvature |
| `max_tangent_norm` | 1.5 | Upper bound on the tangent-vector radius |
| `epochs` | 30 | Training passes over the pool |
| `batch_size` | 256 | Minibatch size for neighborhood learning |
| `learning_rate` | 0.001 | AdamW learning rate |
| `neighbors` | 8 | Teacher neighbors per anchor within a minibatch |
| `teacher_temperature` | 0.1 | Temperature of the cosine-neighbor distribution |
| `student_temperature` | 0.1 | Temperature of the hyperbolic-neighbor distribution |
| `seed` | 42 | Data-loader shuffling seed |

Set `torch.manual_seed(seed)` before constructing the projection to control its
initialization. `fit_representation` optimizes the projection using only pool
embeddings. `CROSS` freezes the trained projection and caches pool coordinates.

## Frozen text encoding

Pass a model and tokenizer to `encode_raw_texts`. The adapter uses raw text,
final-layer token states, and masked mean pooling. Its default encoding batch
size is 32 and maximum input length is 256 tokens. Set `max_length` to control
truncation. Model loading, dtype, and device placement belong to the caller.

Supply semantic-encoder vectors separately for volume selection and routing.
Use the same semantic encoder for pool text, queries, and label names. Replace
underscores with spaces before encoding label names. Preserve pool-row ordering
across text, labels, target-model embeddings, and semantic embeddings.

## Selection

| Parameter | Default | Purpose |
| --- | --- | --- |
| `budget` | 10 | Demonstrations selected by each branch |
| `candidate_count` | 50 | Candidates considered by volume selection |
| `scale` | 0.1 | Temperature controlling relevance quality |
| `quality_transform` | `cosine` | Similarity transformation before quality weighting |
| `shortlist_metric` | `cosine` | Ranking used to form the candidate shortlist |

`quality_transform="shifted_cosine"` uses `(cosine + 1)/2` before exponentiation.
For the same candidate set, shifted-cosine quality at scale `t` equals cosine
quality at scale `2*t`.

`shortlist_metric="inner_product"` ranks the raw semantic vectors before kernel
construction. Pass unnormalized vectors to preserve this metric's dependence
on vector norms. Both shortlist modes normalize candidate vectors when building
the similarity kernel. The selected set is returned in descending cosine
relevance order.

```python
indices = volume_select(query, pool, budget=10, candidate_count=50, scale=0.1)
```

The budget must fit both the pool and the candidate count. For a numerically
rank-deficient kernel, the selector fills remaining slots by relevance without
repeating an index.

## Router

| Parameter | Default | Purpose |
| --- | --- | --- |
| `regularization` | 0.1 | Logistic regression's inverse regularization strength, `C` |
| `folds` | 5 | Maximum stratified calibration folds |
| `seed` | 42 | Calibration-fold shuffle seed |
| `allow_no_switch` | `false` | Whether to include an infinite switching threshold |

The router needs at least two calibration wins for each branch. It reduces the
fold count to the smaller class size when necessary. The threshold search uses
100 values from 0.5 to 0.99 together with the observed out-of-fold probabilities.
Setting `allow_no_switch=True` adds a candidate that retains the volume branch
for every query.

Prototype statistics average the available pool examples when a class has fewer
than 3, 5, or 10 members. Support features divide by the selected set size. Every
class used for feature extraction must have a pool example and a label-name
embedding.

## Predictor and data splits

Use disjoint demonstration-pool, calibration, and test inputs. The predictor
callback receives query text and an ordered list of `Demonstration` objects.
It must use the same frozen model, prompt template, decoding policy, and parser
for both branches, returning a legal scalar class identifier or `None`.

Unknown identifiers become invalid predictions. Agreement and invalid-prediction
rows retain the volume default. A change to the model, prompt, parser, or
decoding policy requires router recalibration.
