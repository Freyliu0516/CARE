# CROSS

**Conservative Routing over Complementary Demonstration Selectors for In-Context Learning**

CROSS runs two demonstration-selection pathways through the same frozen language
model. Hyperbolic Top-K selects nearby demonstrations in a learned Poincare ball;
relevance-weighted volume selection balances query relevance and set diversity.
A calibration-trained router compares their predictions and switches from the
volume branch when its estimated switching utility supports the hyperbolic branch.

See [Method](docs/METHOD.md) for the algorithm and
[Configuration](docs/CONFIGURATION.md) for parameters and input requirements.

## Quick start

Use Python 3.10 or newer. From the repository root:

```bash
python -m pip install -e ".[test]"
python examples/minimal.py
python -m pytest -q
```

The example runs offline on CPU with synthetic embeddings and toy branch
predictions.

## Core modules

| Component | Implementation |
| --- | --- |
| Frozen target-model encoding | `encoding.py`: `masked_mean_pool`, `encode_raw_texts` |
| Hyperbolic projection and neighborhood learning | `representation.py`, `geometry.py` |
| Hyperbolic Top-K | `selection.py`: `hyperbolic_topk` |
| Relevance-weighted volume selection | `selection.py`: `relevance_kernel`, `volume_select` |
| Shared prediction pathways | `pipeline.py`: `CROSS.branch_evidence` |
| Prediction-relative evidence | `features.py`: `RoutingFeatures` |
| Conservative routing | `router.py`: `ConservativeRouter` |

Modules live in `src/cross/`.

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
│   └── CONFIGURATION.md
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
`CROSS` calls the same predictor twice per query before routing.

Use disjoint pool, calibration, and test splits. Train the projection on pool text,
fit the router on calibration outcomes, then freeze both for test inference.
Supply your model, semantic encoder, prompt builder, and output parser through
the interfaces above.
