# Model Artifacts

Serialized trained models are organized by workflow ID, such as
`final_evaluation_v2/`. New grouped models must use `final_evaluation_v3_grouped/`.

Do not add unversioned model copies at the root. Prefer an external artifact store or
Git LFS for production-sized binaries, and keep a checksum plus model summary in Git.
