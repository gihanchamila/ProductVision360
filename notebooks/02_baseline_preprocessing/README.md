# Baseline Preprocessing

Run these notebooks in filename order. The numbering follows the actual artifact
dependency chain:

1. dataset cleaning;
2. label encoding and the legacy split;
3. resizing and standardization;
4. Training augmentation;
5. image preprocessing;
6. HOG feature engineering.

Each stage reads the previous stage's ZIP from `data/processed/` and writes its own ZIP,
EDA figures, compact outputs, and logs under the matching `results/` namespace. For the
new grouped-v3 workflow, augmentation lineage must additionally force every generated
image to inherit its source parent's grouped split and fold.
