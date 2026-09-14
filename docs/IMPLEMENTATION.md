# Implementation conventions

The core package follows the main-text formulas in Sections 3.3-3.5 and the
router protocol in Appendix A.9. The manuscript and archived code use different
numerical conventions in a few places. This document makes those choices explicit;
the package does not claim bitwise reproduction of the archived experiments.

## Selection quality and candidate ordering

| Convention | Package default | Archived alternative |
| --- | --- | --- |
| Quality score before exponentiation | Cosine similarity, Eq. (13) | Shifted cosine `(cosine + 1)/2` |
| Exponent denominator in raw cosine units | `2 * scale` | `4 * scale` |
| Candidate shortlist | Cosine ranking | Raw inner-product ranking, Appendix A.5 |
| Returned set order | Descending cosine relevance | Descending relevance quality, with equivalent ordering |

With `scale=0.1`, the two quality conventions yield different kernels.
The archived shifted-cosine quality at scale 0.1 equals the main-text cosine
quality at scale 0.2 for the same candidate set. The source code exposes this
distinction directly:

```python
# Main-text formula, the default.
indices = volume_select(query, pool, scale=0.1)

# Archived numerical conventions.
indices = volume_select(
    query, pool, scale=0.1,
    quality_transform="shifted_cosine",
    shortlist_metric="inner_product",
)
```

Raw inner-product shortlisting requires the original unnormalized semantic
vectors. Normalizing them before this call removes their norm information.
Both conventions normalize the selected candidate vectors before constructing
the kernel. Tie handling and the numerical-rank fallback can still differ from
the archived retrieval implementation.

## Projection settings

`configs/method.json` records the documented projection architecture, selection
budget, and router settings. Its training schedule uses 30 epochs and batch size
256, matching the documented CLINC150 and HWU64 schedules in Appendix A.3.
BANKING77 uses 50 epochs and batch size 64. The supplied appendix does not specify
the MTOP-English or MASSIVE-en-US projection schedules; no preset invents them.

The target encoder defaults documented in Appendix A.2 use raw text, a frozen
final layer, masked mean pooling, and encoding batches of 32. Maximum input
length is 192 for BANKING77 and 256 for CLINC150 and HWU64. Pass these settings
to `encode_raw_texts`; model loading and device placement belong to the caller.
The generic adapter does not download models or reproduce backbone-specific
loading settings automatically.

The original projection has a strict text-only active path. The extracted core
contains that path and omits inactive extra-view heads. Initialization order and
random-number consumption can therefore differ even with the same seed.

## Router thresholds and sparse classes

The default threshold candidates follow Appendix A.9: its 100-point grid and
observed out-of-fold scores. `allow_no_switch=True` additionally considers
an infinite threshold. This optional extension can choose never to switch;
the default disables it to retain the appendix's candidate set.

Appendix A.8 writes prototype means for 3, 5, and 10 class examples. The core
averages the available examples when a class is smaller, matching the archived
feature routine. Support features divide by the supplied selection size;
the default size 10 recovers the appendix's expressions.

## Caller-owned inference and split setup

The core accepts already separated pool, calibration, and test inputs. The
caller must enforce disjointness and preserve row alignment. It does not create
dataset-specific splits or reproduce the round-robin split procedure from A.1.

The shared predictor callback implements Eq. (15). To reproduce the documented
experiments, it must also implement Appendix A.6-A.7: the recorded prompt,
including its duplicated opening instruction; left padding and left truncation;
the generation settings and sampling seed; and the output-cleaning rules.
The core delegates these behaviors explicitly. A changed prompt, parser, model,
or decoding policy can change branch outcomes and requires router recalibration.

The offline example uses toy predictions to exercise both calibration classes.
It verifies API composition and carries no experimental evidence. The tests
check numerical formulas, gradient flow, selection behavior, feature ordering,
and the calibration/inference boundary.
