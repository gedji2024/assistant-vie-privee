# Assistant vie privée

A bilingual (French first) web assistant that answers questions on two privacy laws, the European **GDPR (RGPD)** and
Canada's federal **PIPEDA (LPRPDE)**, and shows the exact cited article beside each answer. When no citation can be
verified, it abstains.

Personal project, built with AI assistance. **It is not legal advice**, and the texts shown are not official versions.

![The answer on the left, the cited article with the highlighted passage on the right](docs/desktop.png)

[Mobile view](docs/mobile.png)

## Problem

A language model can answer a legal question fluently and cite an article that does not say so. Here every answer has
to come with a quote that is found word for word in the cited article, by code and not by another model.

## Method

```
question ─ scope check ─ retrieve 4 articles ─ local model: decide, quote, answer ─ check the quotes ─ answer
                │                                                                         │
                └── Quebec's Law 25: link to the official text                            └── abstain
```

- **Corpus**: 306 articles (153 in each language) parsed from the official files: the GDPR, sections 2 to 30 of PIPEDA
  and the ten principles of its Schedule 1. Fingerprints are in `corpus_manifest.json`.
- **Retrieval** (`assistant/retrieval.py`): BM25, multilingual embeddings with FAISS, and their rank fusion. A question
  that names one law is searched in that law only.
- **Flow** (`assistant/flow.py`): a LangGraph graph with one conditional exit after the scope check and one after the
  verification.
- **Model** (`assistant/llm.py`): Qwen3-1.7B (8-bit), run locally by llama.cpp behind its OpenAI-compatible API, with a JSON schema.
- **Verification** (`assistant/verify.py`): the cited article must be among the retrieved ones and must contain the
  quote, ignoring case, accents and punctuation.
- **Uploaded text** (`assistant/safety.py`): treated as untrusted. Sentences that look like instructions are removed and
  shown to the user, the rest is placed between random markers, and it can never be cited as law.
- **Page** (`web/`): React and TypeScript, served by FastAPI.

### Why Quebec's Law 25 is not in the corpus

The project was meant to cover Quebec's private-sector act (P-39.1, amended by Law 25). Its publisher requires
[an authorization before its texts are downloaded to be processed with an AI tool](https://www.legisquebec.gouv.qc.ca/en/content/droit_auteur).
I do not have one, so this repository contains neither the text nor a script to fetch it. For these questions the
assistant abstains and links to the official page.

## Results

The questions, the systems and the measures were fixed in [`evaluation/PROTOCOL.md`](evaluation/PROTOCOL.md) and
committed before the single run on the test set. The 60 test questions (48 answerable, 12 not) and their expected
articles were **written by an AI and not reviewed by a lawyer**. Brackets are 95% bootstrap intervals.

<!-- results:start -->
<!-- results:end -->

@READING@

## Limits

- The verification proves that the quote exists in the article. It does not prove that the article is the right one or
  that the reasoning is sound. The wording of the answers was not graded.
- The test is small, so the intervals are wide. Its author had read the articles, which can make questions easier than
  those of real users.
- The Quebec questions of the test set (2 of 12 unanswerable ones) are handled by a fixed rule, not by the model.
- The injection filter is a list of patterns written by the author of the attacks. A new wording can pass.
- PIPEDA's regulations, the GDPR's recitals, case law and guidance from regulators are absent.
- The model runs on a processor: @SPEED@ per answer at the median on the 4-core machine used here.
- The CI workflow has not run on GitHub. @DOCKER@

## Run it

You need Python 3.12, Node 22 and [`llama-server`](https://github.com/ggml-org/llama.cpp/releases) (release b13741 was
used).

```bash
make reproduce        # tests, then every number above from the saved model outputs (no language model needed)

make model            # download the model (1.8 GB)
make server           # terminal 1: the model
make app              # terminal 2: http://localhost:8000
make reproduce-full   # also generate the answers again
```

With Docker: `make model`, then `docker compose up --build`.

## Sources and licences

| Resource | Source | Terms |
| --- | --- | --- |
| GDPR | [EUR-Lex, 32016R0679](https://eur-lex.europa.eu/eli/reg/2016/679/oj) | © European Union, [reuse allowed](https://eur-lex.europa.eu/content/legal-notice/legal-notice.html) (Decision 2011/833/EU) |
| PIPEDA | [Justice Canada XML](https://github.com/justicecanada/laws-lois-xml) | [Reproduction of Federal Law Order](https://laws-lois.justice.gc.ca/eng/regulations/SI-97-5/FullText.html) |
| Embeddings | [intfloat/multilingual-e5-base](https://huggingface.co/intfloat/multilingual-e5-base) | MIT |
| Language model | [Qwen/Qwen3-1.7B-GGUF](https://huggingface.co/Qwen/Qwen3-1.7B-GGUF), file Q8_0 | Apache 2.0 |
| Code | this repository | MIT |

The texts and the models are downloaded by the code and are not stored in this repository. The saved model outputs in
`results/` contain short quotes from the two laws.
