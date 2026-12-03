# Agentic Python Repair Lab

A ten-agent GenAI debugging pipeline for reproducing software failures, retrieving relevant Python code, proposing narrowly scoped patches, executing regression tests, and reviewing repairs. The project runs a local language model and evaluates the chosen patches against withheld test inputs from a published program-repair benchmark.

## Architecture

```mermaid
flowchart TD
 A[Buggy program and visible tests] --> B[Reproduce failures]
 B --> I[1 Issue triage]
 I --> F[2 Failure investigator]
 F --> R[Hybrid code retrieval]
 R --> L[3 Code locator]
 L --> H[4 Root cause analyst]
 H --> P[5 Patch proposer]
 B --> G[AST candidate generator and public test runner]
 G --> P
 P --> C[6 Independent alternative proposer]
 C --> T[7 Test engineer]
 T --> V[8 Patch risk reviewer]
 V --> J[9 Patch adjudicator]
 J --> E[10 Release reviewer]
 E --> O[Verified public-test patch and trace]
 O --> Q[Independent held-out evaluation]
```

| Agent | Responsibility |
|---|---|
| Issue triage | Summarizes the intended behavior and defect |
| Failure investigator | Explains the visible failing input and error |
| Code locator | Reviews retrieved source and contract passages for the likely fault |
| Root cause analyst | Identifies the broken invariant |
| Patch proposer | Chooses a mutation from a structured candidate list |
| Independent alternative proposer | Proposes an alternative without seeing the first recommendation |
| Test engineer | Selects a visible regression case and re-executes both proposals |
| Patch risk reviewer | Reviews semantic regressions and overfitting risks |
| Patch adjudicator | Selects among candidates that pass all visible tests |
| Release reviewer | Summarizes the selected diff and remaining limitations |

All ten roles make real calls to Qwen2.5-Coder via llama.cpp. LangGraph coordinates the workflow and LangChain Core builds prompts and parses schema-constrained responses. A deterministic AST mutation engine creates the only executable candidate patches. The LLM selects candidate IDs rather than emitting arbitrary executable source.

## Tech stack

| Layer | Tools |
|---|---|
| LLM and local inference | Qwen2.5-Coder-1.5B-Instruct Q4_K_M, llama.cpp |
| Multi-agent orchestration | LangGraph StateGraph, LangChain Core, Pydantic, JSON Schema |
| Retrieval-augmented generation | BM25, reciprocal rank fusion, all-MiniLM-L6-v2 embeddings |
| Vector retrieval | ChromaDB persistent cosine store, FAISS exact inner-product comparison |
| Deep learning runtime | ONNX Runtime, tokenizers, normalized mean-pooled embeddings |
| Program repair | Python AST, constrained mutation operators, unified diffs |
| Verification | Regression test execution, recursion/loop budget, held-out test evaluation |
| Application | FastAPI, Uvicorn, Streamlit |

## Benchmark and limitations

Eight programs come from the MIT-licensed [QuixBugs benchmark](https://github.com/jkoppel/QuixBugs), pinned to revision 4257f44b0ff1181dedaedee6a447e133219fcebf. The original benchmark paper describes 40 single-line algorithm defects. This project focuses on eight supported programs and their official tests; it is not a score across all 40 or a SWE-bench score. Source and tests are redistributed under their [original MIT notice](QUIXBUGS_LICENSE.txt). The original QuixBugs project and contributors retain credit.

The first locally reproduced failing test and first other official test are visible. Remaining test-case records are held out of model prompts and are not used to select candidate patches. Original source docstrings may contain examples that overlap these tests. Two very long Levenshtein cases are excluded because naive recursion is prohibitively expensive. Results are test-suite correctness, not proof of semantic equivalence; model pretraining contamination is unknown.

The engine handles trusted benchmark programs. It limits mutations to one existing AST expression or statement, limits loop and recursion steps, and exposes no arbitrary code upload or arbitrary command execution. This is a controlled test harness, not a security sandbox for untrusted Python or a general repository editing tool.

Three selection methods receive the same visible-test-ranked candidate shortlist: deterministic first pass, one LLM selection, and ten-agent selection. Compare held-out repairs, public adequacy, abstentions, model call count, token usage and selection latency. Candidate generation and testing time is reported separately because all methods share it.

## Reproduce

Use Python 3.14, the version used for evaluation. Download [llama.cpp](https://github.com/ggml-org/llama.cpp/releases) build 12756 (commit 94a1e4b72) and the official [Qwen2.5-Coder-1.5B-Instruct Q4_K_M GGUF](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF). Tested model SHA-256: cc324af070c2ecbfd324a30884d2f951a7ff756aba85cb811a6ec436933bb046.

Download tokenizer.json and onnx/model.onnx from [all-MiniLM-L6-v2 revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) into one folder, retaining file names. ONNX SHA-256: 6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452. No API key is needed.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -v
python evaluate.py --exe PATH_TO_LLAMA_SERVER --model PATH_TO_GGUF --embeddings miniLM --index repair_index
```

The pinned fixtures can be regenerated with python prepare_fixtures.py.

### Interactive demo

In terminal one:

```sh
python server.py --exe PATH_TO_LLAMA_SERVER --model PATH_TO_GGUF --embeddings miniLM --index repair_index
```

In terminal two:

```sh
python -m streamlit run app.py
```

Select a benchmark program, start a repair, and inspect the candidate counts, exact diff, visible test results, retrieval rankings and ten-agent trace. The API endpoint is restricted to fixture names.

## Results

The completed live run generated and evaluated **364 candidate patches**, of which **19 passed both visible tests for their respective programs**. The eight programs had 16 visible tests and **47 additional held-out tests** in total.

| Selection workflow | Programs passing visible tests | Programs passing all tests | Held-out tests passed | Median selection latency | Model calls |
|---|---:|---:|---:|---:|---:|
| Deterministic first passing candidate | 8/8 | 5/8 (62.5%) | 40/47 | 0 s | 0 |
| Single LLM agent | 6/8 | 4/8 (50.0%) | 29/47 | 5.08 s | 8 |
| Ten LLM agents | 8/8 | **6/8 (75.0%)** | **43/47** | 43.08 s | 80 |

The ten-agent system improved the fully passing program rate by 25 percentage points versus single-agent selection and 12.5 points versus deterministic first-pass selection. The trade-off was roughly 8.5 times the median selection latency of the single agent. The team consumed 41,556 prompt and completion tokens; all 80 team model calls returned schema-valid outputs.

| Program | Test-first | Single agent | Ten agents |
|---|---|---|---|
| Bit count | Pass | Fail | Pass |
| Greatest common divisor | Fail | Pass | Pass |
| Levenshtein distance | Pass | Pass | Pass |
| Next permutation | Pass | Pass | Pass |
| Pascal's triangle | Fail | Fail | Fail |
| Integer base conversion | Pass | Fail | Pass |
| Binary search | Fail | Fail | Fail |
| Quicksort | Pass | Pass | Pass |

The semantic and lexical retrievers each returned the target source-code chunk in the top four for 8/8 cases. Because the retrieval query includes the program identifier and a source prefix, that number is a controlled lookup check, not evidence of repository-scale semantic retrieval performance.

<details>
<summary>Inspect the overfitting failures</summary>

For Pascal's triangle, the team selected a change from range(0, r) to range(-1, r). It passed the two visible tests but failed all three withheld cases. For binary search, the team replaced a directional comparison with inequality. It passed the visible cases and four of five withheld cases. These examples show why public-test success is insufficient and why broader regression coverage matters.

</details>

Seven project unit/integration tests passed, including the graph routing, bounded execution, agent prompt isolation, API and Streamlit rendering tests. The interactive UI test uses a simulated API response; the benchmark itself uses the live local LLM and actual Python test executions.

See [the reproducible benchmark report](results.json) for per-case candidate counts, diffs, test outcomes, agent outputs and timing.
