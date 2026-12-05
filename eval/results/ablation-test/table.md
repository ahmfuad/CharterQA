
## name_given test (n=500; ranker trained on 1311 dev questions; pool recall 1.000)

| row | all hit@1 | register:banglish hit@1 | register:casual hit@1 | register:colloquial hit@1 | latin_script hit@1 |
|---|---|---|---|---|---|
| ladder: Bangla lexical (name, service, full text) | 0.916 | 0.736 | 0.980 | 0.960 | 0.736 |
| ladder: + romanized views | 0.964 | 0.928 | 0.980 | 0.960 | 0.928 |
| ladder: + office linking | 0.966 | 0.944 | 0.973 | 0.973 | 0.944 |
| ladder: + BGE-M3 dense | 0.972 | 0.960 | 0.980 | 0.960 | 0.960 |
| ladder: + bge-reranker cross-encoder | 0.980 | 0.984 | 0.983 | 0.960 | 0.984 |
| leave_one_out: full system | 0.980 | 0.984 | 0.983 | 0.960 | 0.984 |
| leave_one_out: - rewrite (raw text for Latin-script questions) | 0.974 | 0.968 | 0.980 | 0.960 | 0.968 |
| leave_one_out: - romanized | 0.966 | 0.928 | 0.983 | 0.960 | 0.928 |
| leave_one_out: - office | 0.974 | 0.968 | 0.980 | 0.960 | 0.968 |
| leave_one_out: - dense | 0.976 | 0.976 | 0.980 | 0.960 | 0.976 |
| leave_one_out: - cross_encoder | 0.972 | 0.960 | 0.980 | 0.960 | 0.960 |
| leave_one_out: - name | 0.980 | 0.976 | 0.987 | 0.960 | 0.976 |
| leave_one_out: - svc | 0.976 | 0.968 | 0.983 | 0.960 | 0.968 |
| leave_one_out: - full | 0.974 | 0.968 | 0.980 | 0.960 | 0.968 |

## name_free test (n=485; ranker trained on 894 dev questions; pool recall 0.874)

| row | all hit@1 | name_free hit@1 | name_mentioned hit@1 | location_missing hit@1 | register:banglish hit@1 | register:casual hit@1 | register:colloquial hit@1 | register:english hit@1 | latin_script hit@1 |
|---|---|---|---|---|---|---|---|---|---|
| ladder: Bangla lexical (name, service, full text) | 0.206 | 0.176 | 0.235 | 0.014 | 0.538 | 0.167 | 0.165 | 0.217 | 0.232 |
| ladder: + romanized views | 0.252 | 0.218 | 0.283 | 0.042 | 0.538 | 0.141 | 0.174 | 0.298 | 0.309 |
| ladder: + office linking | 0.249 | 0.210 | 0.287 | 0.014 | 0.538 | 0.154 | 0.174 | 0.291 | 0.302 |
| ladder: + BGE-M3 dense | 0.487 | 0.387 | 0.583 | 0.056 | 0.615 | 0.551 | 0.440 | 0.481 | 0.487 |
| ladder: + bge-reranker cross-encoder | 0.565 | 0.471 | 0.656 | 0.083 | 0.615 | 0.628 | 0.596 | 0.533 | 0.537 |
| leave_one_out: full system | 0.565 | 0.471 | 0.656 | 0.083 | 0.615 | 0.628 | 0.596 | 0.533 | 0.537 |
| leave_one_out: - rewrite (raw text for Latin-script questions) | 0.563 | 0.466 | 0.656 | 0.083 | 0.462 | 0.577 | 0.596 | 0.551 | 0.547 |
| leave_one_out: - romanized | 0.561 | 0.441 | 0.676 | 0.056 | 0.615 | 0.603 | 0.587 | 0.537 | 0.540 |
| leave_one_out: - office | 0.565 | 0.462 | 0.664 | 0.083 | 0.615 | 0.603 | 0.578 | 0.547 | 0.550 |
| leave_one_out: - dense | 0.534 | 0.433 | 0.632 | 0.042 | 0.615 | 0.538 | 0.505 | 0.540 | 0.544 |
| leave_one_out: - cross_encoder | 0.487 | 0.387 | 0.583 | 0.056 | 0.615 | 0.551 | 0.440 | 0.481 | 0.487 |
| leave_one_out: - name | 0.553 | 0.445 | 0.656 | 0.069 | 0.615 | 0.628 | 0.569 | 0.523 | 0.527 |
| leave_one_out: - svc | 0.567 | 0.462 | 0.668 | 0.097 | 0.692 | 0.628 | 0.569 | 0.544 | 0.550 |
| leave_one_out: - full | 0.571 | 0.454 | 0.684 | 0.069 | 0.692 | 0.628 | 0.578 | 0.547 | 0.554 |