# Reproducing the paper's tables

All commands run from the repository root after `pip install -r live/requirements.txt` and
`python3 -m scripts.fetch_data`. Model outputs and the precomputed cross-encoder features (a GPU step) are included,
so every table can be re-scored on a CPU. Steps that call a hosted model need `OPENROUTER_API_KEY`; set
`CCQA_API_CACHE=eval/cache/api_cache.sqlite` to cache identical calls.

| Paper | What | Command | Output (included) |
|---|---|---|---|
| Table 1 (retrieval)* | retrievers on the sealed test sets | `python3 -m eval.run_retrieval_baselines` | `eval/results/retrieval-baselines-test/summary.json` |
| Table 1, Cor. column | fill from each retriever's top record | `python3 -m eval.run_extract_baselines` | `eval/results/extract-baselines-test/summary.json` |
| Table 1, "LLM picks" row | Qwen3.5-9B picks from the ranker's top 10, then the same filling | `python3 -m eval.run_select_copy` | `eval/results/select-copy-test/summary.json` |
| Table 2, generated sets | RAG generation (4 models, rows E1, E2, E4, E5, E6) | `python3 -m eval.run_rag_api --models qwen/qwen3.5-9b google/gemma-3-12b-it meta-llama/llama-3.1-8b-instruct openai/gpt-6-luna --rows E1 E2 E4 E5 E6` | `eval/results/rag-test/<model>__<row>.json` |
| Table 2, generated sets | scoring (RAG and CharterQA) | `python3 -m eval.score_rag_test` | `eval/results/rag-test/table.json` |
| Table 2, human set | baselines (closed-book, passage RAG, records RAG) | `python3 -m eval.run_human_baselines --models qwen/qwen3.5-9b openai/gpt-6-luna` | `eval/results/human-baselines/` |
| Table 2, human set | deployed CharterQA (live code, simulated user) | `python3 -m eval.score_citizen50 --state after --set citizen_50b` | `eval/results/citizen_50b-after/` |
| Table 2, human set | one scoring rule for all systems | `python3 -m eval.score_human_set` | `eval/results/human-set/table.json`, `per_question.json` |
| Section 4, no added sources | deployed CharterQA without the four post-freeze sources | `python3 -m eval.score_citizen50 --state noextra --set citizen_50b` | `eval/results/citizen_50b-noextra/` |
| Table 3 (ablation)* | ranker feature groups, retrained on dev | `python3 -m eval.run_ablation` | `eval/results/ablation-test/summary.json` |
| Appendix D (per generator) | same as Table 2 | `python3 -m eval.score_rag_test` | `eval/results/rag-test/table.json` |

Inputs: the sealed generated test sets (`questions/test.jsonl`, `questions/test_namefree_final.jsonl`, checksums in
`questions/SEALED*.sha256`), the human-written set with gold labels (`questions/human/citizen_50b*.json*`, sealed in
`questions/human/SEALED_citizen_50b.sha256`), the frozen test rankings (`eval/results/ranker_final*`), and the
cross-encoder features (`eval/kaggle_out/rerank_test/neural_test*.json`). Prompts are in the scripts
(`eval/run_rag_api.py`: closed-book and RAG prompts; `eval/run_select_copy.py`; `live/services.py`: router).

* These steps rebuild candidate pools (`python3 -m eval.run_retrieval`, CPU) and, for the ablation, need dev-set
cross-encoder features computed on a GPU; those features are not included, but the outputs are.
