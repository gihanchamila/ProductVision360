# Manual review coordinator guide

1. Run the Colab verification and package-generation cells. Require `VERIFIED` and `REVIEW_PACKAGE_READY_HUMAN_REVIEW_PENDING`.
2. Retain the package root and `COORDINATOR_KEY.csv`; never send them to reviewers.
3. Send `reviewer_1/` and `reviewer_2/` separately. Reviewers open `index.html` locally and export a completed CSV.
4. Confirm that reviewers worked independently and did not receive threshold, label, grouping, similarity, or stratum information.
5. Run the analysis command only after both complete forms are returned. Do not edit ratings into the source package.
6. Inspect `REVIEWER_AGREEMENT.json` and `ADJUDICATION_QUEUE.csv`. The queue is intentionally blank for adjudicator fields.
7. Conduct adjudication independently, recording a reason for every resolved discrepancy.
8. Apply the threshold criteria in `THRESHOLD_DECISION_CRITERIA.md`. Agreement alone is not approval.

Never substitute synthetic ratings, infer missing answers, expose the coordinator key, or add official Test images. Preserve each package and response digest in the audit record.
