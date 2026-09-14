# CROSS

**Conservative Routing over Complementary Demonstration Selectors for In-Context Learning**

CROSS runs two demonstration-selection pathways through the same frozen language
model. Hyperbolic Top-K selects nearby demonstrations in a learned Poincare ball;
relevance-weighted volume selection balances query relevance and set diversity.
A calibration-trained router compares their predictions and switches from the
volume branch when its estimated switching utility supports the hyperbolic branch.

This anonymous core implementation follows Sections 3.3-3.5 and Algorithm 1 of
the manuscript. [Method details](docs/METHOD.md) connect each equation to its
implementation. [Implementation conventions](docs/IMPLEMENTATION.md) distinguish
the main-text formulas from the archived numerical conventions.

## Quick start

Use Python 3.10 or newer. From the repository root:

```bash
python -m pip install -e ".[test]"
python examples/minimal.py
python -m pytest -q
```

The example uses synthetic embeddings and explicitly constructed toy branch
predictions. It runs offline on CPU and checks the data flow; it produces no
benchmark accuracy claims.

## Method-to-code map

| Paper component | Equations | Implementation |
| --- | --- | --- |
| Frozen target-model encoding | (7) | `encoding.py`: `masked_mean_pool`, `encode_raw_texts` |
| Bounded tangent projection and exponential map | (3), (8) | `representation.py`, `geometry.py` |
| Local neighborhood distillation | (9)-(11) | `representation.py`: `neighborhood_loss` |
| Hyperbolic Top-K | (4), (12) | `selection.py`: `hyperbolic_topk` |
| Query-conditioned kernel and greedy volume growth | (5), (13)-(14) | `selection.py`: `relevance_kernel`, `volume_select` |
| Shared prediction pathways | (15) | `pipeline.py`: `CROSS.branch_evidence` |
| Prediction-relative evidence | (16), (23)-(27) | `features.py`: `RoutingFeatures` |
| Utility-calibrated conservative routing | (17)-(20), (28) | `router.py`: `ConservativeRouter` |

Module paths in this table are relative to `src/cross/`.

## Repository layout

```text
CROSS/
├── src/cross/
│   ├── encoding.py
│   ├── geometry.py
│   ├── representation.py
│   ├── selection.py
│   ├── features.py
│   ├── router.py
│   ├── pipeline.py
│   ├── _arrays.py
│   └── __init__.py
├── configs/method.json
├── examples/minimal.py
├── tests/
├── docs/
│   ├── METHOD.md
│   └── IMPLEMENTATION.md
├── pyproject.toml
└── README.md
```

## Use with your predictor

Prepare two aligned pool matrices: final-layer target-model embeddings for
hyperbolic projection, and semantic-encoder embeddings for volume selection and
routing evidence. Keep their row order identical to `pool_texts` and `pool_labels`.
Encode each label name with the semantic encoder after replacing underscores
with spaces.

```python
import json
import torch
from cross import CROSS, ConservativeRouter, HyperbolicRepresentation, fit_representation

with open("configs/method.json", encoding="utf-8") as stream:
    config = json.load(stream)

torch.manual_seed(config["training"]["seed"])
projection = HyperbolicRepresentation(target_pool.shape[1], **config["projection"])
fit_representation(projection, target_pool, **config["training"])

# fixed_predictor(query_text, demonstrations) returns a legal label ID or None.
# Use one fixed model, prompt template, generation setup, and parser for both branches.
system = CROSS(
    projection, pool_texts, pool_labels, target_pool, semantic_pool,
    label_vectors, predictor=fixed_predictor,
    router=ConservativeRouter(**config["router"]), **config["selection"],
)
system.calibrate(cal_texts, target_cal, semantic_cal, cal_labels)
predictions = system.predict(test_texts, target_test, semantic_test)
```

This integration snippet assumes caller-provided data and a predictor; the
offline example supplies all its own inputs. `Demonstration` exposes `.text` and
`.label`. The predictor receives the selected demonstrations in retrieval order.
`CROSS` calls the same predictor twice per query before routing. The router does
not avoid the second language-model call.

Use disjoint pool, calibration, and test splits. Train the projection on pool text,
fit the router on calibration outcomes, then freeze both for test inference.
The package contains no dataset, model weight, experiment log, or benchmark
reproduction scripts. Model loading, semantic encoding, prompt generation, and
output parsing remain explicit caller responsibilities.
