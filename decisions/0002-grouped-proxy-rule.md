# Decision Record: Grouped Proxy Rule

## Context
To resolve partition leaks caused by near-identical frames across train/validation splits, we require proxy groups.

## Decision
We approve a grouping policy of Cosine Similarity >= 0.980 and dHash Hamming Distance <= 2 ('both' rule).

## Status
Approved.
