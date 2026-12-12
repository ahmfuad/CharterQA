# CharterQA live portal

The live portal runs the **evaluated pipeline unchanged** (`system/`, `models/`, `config/`, all frozen).
Only the neural models are called over the network instead of running on a GPU:

| Step | Model | Served by | When |
|---|---|---|---|
| Rewrite to formal Bangla | `qwen/qwen3.5-9b`, same prompt as in evaluation, temperature 0, thinking off | OpenRouter | Latin-script questions only (gate) |
| Query embedding | `baai/bge-m3` (card embeddings precomputed: `eval/kaggle_out/cpu_dense/cards_bgem3_fp16.npy`) | OpenRouter | every question |
| Learned ranker | LambdaRank over lexical + office + dense features (`live/models/ranker_lexical_dense_live.txt`) | local CPU | every question |
| Answer | template filled from record fields, each with its source (Pillar A) | local CPU | every answer |
| Plain-language rephrase | `qwen/qwen3.5-9b`, shown only if the fact guard passes (every number must occur in the record) | OpenRouter | every answer |

No hosted API serves `bge-reranker-v2-m3`, so the live portal runs without the cross-encoder (trace: `lexical + BGE-M3`).
If `CCQA_RERANK_API_KEY` is set, the full ranker is used instead. If an API call fails, the question is ranked by the
lexical ranker and the trace says `lexical (fallback)`.
If the rephrase fails or the guard rejects it, only the sourced template answer is shown.

**Live ranker.** It is one model trained on both dev sets (name-given + name-free), because a live system cannot
know which kind of question it gets. Dev out-of-fold hit@1 is 0.906 (name-given) and 0.367 (name-free) without the cross-encoder, 0.915 and 0.426 with
it, against 0.923 and 0.453 for the split-specific models used in the paper's test tables.

**Fidelity.** `python3 -m live.selfcheck` replays 200 dev questions through the live code with the evaluated
neural scores: same top-1 in 200/200. `python3 -m live.selfcheck --live 100` (keys needed) compares the real API
outputs with the evaluated ones on 100 dev questions and writes `eval/results/live_fidelity-dev/summary.json`.

## Live-only additions (not part of the evaluated system)

- **Abbreviations** (`live/abbrev.py`): "nid", "voter id", "brta", "e-tin", … are expanded before matching.
- **Match check** (`live/matchcheck.py`): Qwen3.5-9B confirms the matched service fits the question; on dev it
  rejected 0/92 correct and 9/28 wrong name-given answers, 4/84 correct and 34/76 wrong name-free answers.
- **Re-selection** (`live/app.py`): when the check rejects, Qwen3.5-35B-A3B picks from a wider list (ranker top 10 +
  the extra records), else the portal says the question is not covered.
- **Extra records** (`live/extra/`, built by `python3 -m live.build_extra`): charters added after evaluation. Now: the
  Election Commission citizen charter (scanned PDF; 42 citizen-service rows transcribed from the page images).

## Environment variables

| Variable | Required | Meaning |
|---|---|---|
| `OPENROUTER_API_KEY` | yes | rewrite, embeddings, rephrase |
| `CCQA_RERANK_API_KEY`, `CCQA_RERANK_BASE` | no | a hosted `bge-reranker-v2-m3` endpoint, if one becomes available |
| `CCQA_REVIEWERS` | for the maintainer view | `u01:longrandomkey1,u02:longrandomkey2`; individual accounts, no signup. Without it, approve/reject is refused. |
| `CCQA_PER_IP_PER_MIN` | no | default 20 questions per minute per IP |
| `CCQA_DAILY_CAP` | no | default 3000 questions per UTC day for all users (protects the API budget) |
| `CCQA_REPHRASE` | no | `0` turns the LLM rephrase off |
| `CCQA_MODE` | no | `lexical` = no API calls at all (CPU lexical ranker) |
| `CCQA_PUBLIC_URL` | no | sent to OpenRouter as the app URL |
| `CCQA_DEMO_REVIEWER` | no | `id:key` of the public sandbox reviewer account shown on the console sign-in page |
| `CCQA_SELECT_MODEL` | no | model for the re-selection step (default `qwen/qwen3.5-35b-a3b`) |

Also set a **spending limit on the OpenRouter key** in the OpenRouter dashboard.

## Cost (list prices, 3 Dec 2026)

Each question costs about 1–2k LLM tokens (rewrite for Latin-script questions, plus the rephrase) and one BGE-M3
embedding.
- Qwen3.5-9B costs about $0.085 / $0.125 per million input / output tokens, so 1,000 questions cost about **$0.2**.
- Embeddings cost about $0.01 per million tokens, so they are negligible.

## Deploy

### Option A: Hugging Face Space (Docker, free CPU tier: 2 vCPU, 16 GB RAM)
```bash
python3 -m scripts.fetch_data             # records + dense index (about 0.3 GB)
# create a Space (SDK: Docker), then upload this folder:
python3 -c "from huggingface_hub import HfApi; HfApi().upload_folder(folder_path='.', repo_id='<user>/CharterQA', repo_type='space')"
```
In the Space settings, add `OPENROUTER_API_KEY` and `CCQA_REVIEWERS` as **Secrets**.

Limits of this option:
- The free tier sleeps after 48 h without visits; the first request after that waits for the start-up (about 1 minute).
- Its disk is not persistent, so maintainer decisions (`drift/decisions.jsonl`) are lost on restart. For the
  demo they are only an illustration; mount persistent storage if they must be kept.

### Option B: any VM / server with Docker
```bash
python3 -m scripts.fetch_data
docker build -t charterqa .
docker run -d --restart unless-stopped -p 80:7860 --env-file /path/to/keys.env charterqa
```
Put HTTPS in front of it (e.g. Caddy or Cloudflare).

### Local, without Docker
```bash
pip install -r live/requirements.txt
set -a; . ./.env; set +a          # OPENROUTER_API_KEY=..., or CCQA_MODE=lexical for no API calls
gunicorn -w 1 --threads 8 -b 127.0.0.1:8050 --timeout 180 ui.server:app
```
Use one worker: the index (about 1 GB of RAM) is loaded once per worker, and the threads share it.
Start-up takes about 50 s. `GET /healthz` reports the mode, whether the keys are present, and today's question count.

## What the page shows

Citizen view (`/`):
- the question;
- the trace: rewrite, ranker, top candidates, intent, abstention, clarification;
- the answer: the plain-language rephrase (if it passed the guard) above the sourced facts;
- on the right, the original charter page with the source row highlighted.

Language: the chat portal is **Bangla-first for citizens**. For the NAACL review period it opens in **English**
(`ui/index.html`, default of `L`; set it back to `"bn"` after reviews). A visitor's own choice is remembered in
localStorage.

Reviewer questions: a small collapsible "For reviewers" button in the bottom-left corner (opened directly by
`/#reviewers`) lists six test questions where a general chatbot gave a value that contradicts the charter; tapping
one asks it, and the answer is marked "Reviewer example". All six are answered correctly by
the deployed configuration; the chatbot answers are described in the paper's appendix.

Office console (`/console`): sign in with a reviewer ID and key, upload a new charter version (HTML/PDF) for an office,
review field-level changes, approve/reject each, publish approved changes to live answers, and see the audit log.

The banner says *research prototype*. Records are machine-extracted from the official charters and are not
individually verified (only the evaluation gold records were human-reviewed).

## Reviewer accounts (office console)

Accounts are individual; there is no sign-up page. Set them as `CCQA_REVIEWERS=id:key,...` in the environment
(e.g. a mode-600 `.env` file read by `docker compose`). Restart the app after a change; earlier decisions stay in
the audit log.
