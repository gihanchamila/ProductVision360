# Threshold decision criteria

No automatic threshold decision is implemented. A team decision is permitted only after all of the following are true:

- both independent forms are complete and schema-valid;
- every sampled pair is present exactly once per reviewer;
- agreement, confusion, hidden-stratum metrics, and the dependency-cluster bootstrap interval are reported;
- disagreements and all label-quality concerns are adjudicated with written reasons;
- bridge and endpoint-census evidence is reviewed separately from direct-edge evidence;
- both cosine-boundary bands and both dHash-radius contrasts are considered;
- the zero cross-label eligible count is disclosed rather than interpreted as proof of safety;
- historical provenance limitations remain attached to the decision;
- the team records an explicit approve, revise, or reject decision.

A decision must not infer physical specimen identity from visual similarity, treat inter-rater agreement as correctness, use official Test evidence, or authorize a full graph/model training implicitly. If evidence is inadequate or materially discordant, the result is `REVISE_OR_REJECT`, not approval by default.

| Decision dimension | Required review | Revision signal |
|---|---|---|
| Direct dependency plausibility | Adjudicated direct-edge ratings | Many weak/distinct ratings suggest over-grouping. |
| Missed dependency risk | Rejected 0.975–0.980 and radius 3–4 cases | Many plausible/strong ratings suggest under-grouping. |
| Bridge/chaining plausibility | Bridge sample plus all >50-component endpoints | Implausible bridges or distinct endpoints require graph-rule revision. |
| Threshold sensitivity | Compare both cosine and both radius contrasts | Abrupt qualitative changes require caution or more evidence. |
| Sparse-class feasibility | Report group feasibility after scientific assessment | Feasibility cannot override evidence about dependence. |
| Residual sequence dependence | Adjacent Training/Validation sequence cases | Plausible dependency indicates residual leakage risk. |

The bounded sample deliberately targets known failure mechanisms. It is not a representative random sample of the complete development population, so absence of a sampled failure is not proof of population-wide independence.
