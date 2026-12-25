<div align="center">

# CharterQA: Answering Everyday Citizen Questions from Source-Linked Government Service Records

**AHM Fuad**<sup>1,2*</sup> &nbsp;&nbsp; **Risalat Labib**<sup>1,2*</sup> &nbsp;&nbsp; **Tahmid Razit**<sup>3</sup> &nbsp;&nbsp; **Iffat Bin Hossain**<sup>2</sup><br>
**Shubhashis Roy Dipta**<sup>4</sup> &nbsp;&nbsp; **Azmine Toushik Wasi**<sup>5,6</sup>

<sup>1</sup>Factorite &nbsp; <sup>2</sup>Bangladesh University of Engineering & Technology &nbsp; <sup>3</sup>Ahsanullah University of Science & Technology<br>
<sup>4</sup>University of Maryland, Baltimore County &nbsp; <sup>5</sup>University of Surrey &nbsp; <sup>6</sup>Computational Intelligence and Operations Laboratory

<sup>*</sup>Equal contribution

`{ahmfuad9, risalatlabib, tahmidrazit, iffatbinhossain}@gmail.com` · `sroydip1@umbc.edu` · `a.wasi@surrey.ac.uk`

[![Live Demo](https://img.shields.io/badge/Live_Demo-charterqa.factorite.com-2b4c7e?style=for-the-badge&logo=googlechrome&logoColor=white)](https://charterqa.factorite.com)
[![Project Page](https://img.shields.io/badge/Project_Page-About-5a3fa6?style=for-the-badge)](https://charterqa.factorite.com/about)
[![Data](https://img.shields.io/badge/Data-CharterBase-ffd21e?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/datasets/ahmfuad01/CharterBase)
[![Code](https://img.shields.io/badge/Code-GitHub-2e6b3f?style=for-the-badge&logo=github&logoColor=white)](https://github.com/ahmfuad/CharterQA)
[![Demo Video](https://img.shields.io/badge/Demo_Video-YouTube-c4302b?style=for-the-badge&logo=youtube&logoColor=white)](https://youtu.be/9nUJ5yC3CZE)

</div>

---

CharterQA answers everyday questions about Bangladeshi government services (fees, required documents,
processing time, responsible office) from **verified, source-linked citizen-charter records**. Citizens can ask in
casual or colloquial Bangla, romanized Bangla (Banglish) or English. CharterQA matches the question to one service
record and copies the answer from that record's cells, and each fact links to its row in the original charter.
Office staff upload new charter versions and approve field-level changes before citizens see them.

This repository contains the application code and the trained models of the live portal, as described in the
paper *CharterQA: Answering Everyday Citizen Questions from Source-Linked Government Service Records*
(NAACL 2027 System Demonstrations submission).

## How it works

1. **Offline: record indexing** (`ingest/`): charter tables (HTML, Unicode or Bijoy-encoded PDF, OCR) become
   records. Each record is one row of one charter table at one office, its columns are mapped to ten standard fields,
   and it keeps a `source_ref` to its file, table and row.
2. **Online: question answering** (`system/`, `matcher/`, `live/`): Latin-script questions are rewritten into
   formal Bangla by Qwen3.5-9B. BM25 views, office linking and BGE-M3 dense retrieval collect candidates, and a
   LightGBM LambdaRank model ranks them. The system asks which office or service is meant when that is unclear.
   The answer copies the requested cells. An optional plain-language version is shown only if every number in it
   occurs in the record.
3. **When unsure: route to a service, then an office** (`live/services.py`, `live/services_catalog.json`): if the
   ranker would decline or ask, or its answer came from a fallback, one LLM call maps the question to one of 25
   everyday services (or none). The portal then answers only from that service's rows: the office the citizen named
   or typed, a mapped area (`live/places.json`, e.g. Mirpur's Dhaka WASA zones), or it shows the likely offices and
   lets the citizen pick before stating any fact.
4. **Maintenance: reviewed updates** (`drift/`, `ui/console.py`): an uploaded charter version is extracted with
   the same pipeline and compared field by field with the stored records. Only approved and published changes
   reach live answers, and every decision is logged.

## Repository layout

| Path | Contents |
|---|---|
| `ingest/` | charter parsing, Bijoy-to-Unicode conversion (vendored, MIT), field mapping |
| `matcher/`, `system/` | BM25 indexes, romanization, ranker, reader, answer composition, highlighting |
| `live/` | live-portal additions: API clients, scope check, match check, extra records, live ranker models ([live/README.md](live/README.md)) |
| `ui/` | Flask app: citizen chat (`/`) and office console (`/console`) |
| `drift/` | field-level change detection, conflicts, reviewer decisions |
| `models/` | frozen LightGBM ranker/reader models and abstention classifiers (trained on dev data only) |
| `config/` | source list and system settings |
| `scripts/fetch_data.py` | downloads the runtime data that is too large for git |
| `Dockerfile`, `docker-compose.yml`, `Caddyfile`, `nginx.conf` | deployment |

## Quick start

Requires Python 3.12 and about 1.5 GB of RAM.

```bash
git clone https://github.com/ahmfuad/CharterQA.git && cd CharterQA
pip install -r live/requirements.txt
python3 -m scripts.fetch_data          # records/ from CharterBase + BGE-M3 card embeddings, checked by SHA-256

# with hosted models (rewrite, embeddings, rephrase) via OpenRouter:
export OPENROUTER_API_KEY=...
# or without any API calls (lexical ranker on CPU):
# export CCQA_MODE=lexical

gunicorn -w 1 --threads 8 -b 127.0.0.1:8050 --timeout 180 ui.server:app
```

Open http://127.0.0.1:8050. Start-up takes about a minute while the index loads. The JSON API (`/api/ask`)
accepts only requests from the web page (session cookie and header); set `CCQA_REQUIRE_SESSION=0` to script it
locally. For the office console, set
`CCQA_REVIEWERS=id:key,...`. All environment variables, the deployment options and the cost per question are in
[live/README.md](live/README.md). With Docker: `python3 -m scripts.fetch_data && docker compose up -d --build`.

**Original charter files.** The source view highlights the answer row in the original HTML or PDF charter. Those
files were published by the government offices and are not redistributed here or in CharterBase. Without them, the
source view shows the record's fields and its source URL. To get the highlighted view, download a charter from its
`source_url` and place it at the path in the record's `source_ref.file`.

## Reproducing the paper

`REPRODUCE.md` gives one command per table, with the model outputs and result files included.

## Human-written test questions

`docs/QUESTION_WRITING_GUIDE.html` is the guide given to the volunteers who wrote the held-out human test questions:
the covered services, which facts may be asked about each, writing styles, and the rules (no AI tools, no charter
text while writing, no personal data).

## User survey

`docs/USER_SURVEY.md` is the full survey form (Bangla and English) for a comparison of CharterQA, ChatGPT and Google search.
Participants ask the same five questions on all three, in Bangla, Banglish and English, then answer:

1. consent;
2. background: age, gender, education, place of residence, occupation, recent use of a government service, chatbot use, usual typing style and device;
3. the five questions to ask on all three;
4. which of the three gave the most exact facts, was easiest to understand, showed the official source, would be trusted most and would be used next time (multiple choice);
5. six 1–5 ratings of CharterQA: helpfulness, ease of use, intention to use, layout, quality of the core features and the overall idea, plus an optional comment.

The survey is anonymous and voluntary and takes 10–15 minutes; no name, email or phone number is collected.

## Logging

The server logs each question with its decision and answer, and the "was this useful?" feedback, to `logs/`
(`CCQA_LOG_DIR`), without IP addresses. The page tells users that questions are stored.

## Cite as
```
@misc{fuad2026charterqaansweringeverydaycitizen,
      title={CharterQA: Answering Everyday Citizen Questions from Source-Linked Government Service Records}, 
      author={AHM Fuad and Risalat Labib and Tahmid Razit and Iffat Bin Hossain and Shubhashis Roy Dipta and Azmine Toushik Wasi},
      year={2026},
      eprint={2612.32664},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2612.32664}, 
}
```

## Licensing

| Component | License |
|---|---|
| **CharterQA application code and the trained models in this repository** | [Apache License 2.0](LICENSE) |
| CharterBase (charter texts, service records, questions, annotations) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Qwen3.5-9B (rewrite, rephrase, checks) and Qwen3.5-35B-A3B (service routing, selection); called through an API, not included | Apache 2.0 |
| BGE-M3 (dense retrieval; called through an API, not included) | MIT |
| bge-reranker-v2-m3 (cross-encoder in the evaluated system; not included) | Apache 2.0 |
| LightGBM (ranker and reader library; installed from PyPI) | MIT |
| Bijoy-to-Unicode converter (`ingest/third_party/bijoy2unicode/`, vendored) | MIT, see [NOTICE](NOTICE) |
| Baseline LLMs in the paper (Gemma-3-12B, Llama-3.1-8B, GPT-6 Luna) | their providers' terms; not used by the application |

Python dependencies (`live/requirements.txt`) keep their own licenses.

## Disclaimer

CharterQA is a research prototype. The official charter of each office remains the binding source, and charters
change over time. Every answer shows its source and charter date, so check the official charter or the office
before acting on an answer. Records are machine-extracted and not individually verified.
