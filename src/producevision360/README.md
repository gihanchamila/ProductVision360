# ProduceVision360 Package

Reusable configuration, data access, feature engineering, training, evaluation,
comparison, inference, and grouped-protocol modules.

New code should use package imports, for example:

```python
from producevision360 import config
from producevision360 import data
```

Notebook-specific orchestration and generated outputs do not belong in this package.

Grouped-v3 preparation modules:

- `training_readiness.py` validates immutable pre-training gates without decoding Test.
- `grouped_index.py` builds canonical Training and Validation indexes with augmentation
  lineage.
- `grouped_features.py` selects group-diverse classical budgets and writes resumable
  HOG/HSV feature shards.
