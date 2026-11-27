## Skill extraction

`dev` was written alongside the taxonomy (optimistic). `holdout` was written after the taxonomy was
frozen and is never used for tuning.

| Split | Docs | Extractor | Precision | Recall | F1 | False positives on negative docs | Mean latency (ms) | Hallucination rate |
|---|---|---|---|---|---|---|---|---|
| dev | 48 | dictionary | 0.976 | 0.691 | 0.809 | 3 | 0.31 | n/a |
| dev | 48 | lexical | 0.989 | 0.989 | 0.989 | 0 | 0.57 | n/a |
| holdout | 30 | dictionary | 0.914 | 0.464 | 0.615 | 3 | 0.17 | n/a |
| holdout | 30 | lexical | 0.964 | 0.783 | 0.864 | 1 | 0.64 | n/a |

## Resume ranking (4 jobs x 8 resumes, graded relevance)

| Method | NDCG@3 | MRR |
|---|---|---|
| Text similarity only (keyword-ATS style) | 0.909 | 1.000 |
| JobFit skill matcher | 1.000 | 1.000 |
