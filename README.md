# BFCL Jetson Test

Benchmarking LLM function-calling capability on a Jetson Orin Nano 8GB using BFCL-style tests over llama.cpp with MTP (Multi-Token Prediction) speculative decoding.

## Overview

This project evaluates 23 small language models (1.5B–9B parameters) for function-calling accuracy using a test harness modeled on the Berkeley Function Calling Leaderboard (BFCL) v4 methodology.[1][2][3] Tests run one model at a time on llama.cpp's OpenAI-compatible `/v1/chat/completions` endpoint with the `tools` parameter and `--jinja` flag enabled.[26]

The BFCL benchmark is the de facto standard for evaluating LLM function-calling, using Abstract Syntax Tree (AST) evaluation to validate that models produce correct function names and arguments across serial and parallel call patterns.[2][3] Our harness implements three BFCL test categories:

- **Simple** (16 tests): One function available, one call expected
- **Multiple** (8 tests): 2+ functions available, model selects the correct one
- **Irrelevance** (6 tests): No function should be called (hallucination detection)

The Parallel category was excluded per project scope. All tests use temperature 0.0 (greedy decoding) for deterministic results.

## Hardware & Environment

- **Platform:** NVIDIA Jetson Orin Nano 8GB (ARM64, CUDA)
- **RAM:** 8GB shared CPU/GPU (GDM disabled for ~6GB free)
- **llama.cpp:** v0.5.0-dev, built with CUDA support
- **Inference:** `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1`, flash attention on, KV cache q8_0
- **MTP:** `--spec-type draft-mtp` enabled when a draft model is available

## Results

### Leaderboard (all 22 models tested, sorted by overall accuracy)

Models marked "custom" were tested with a Qwen2.5 tool-use Jinja template override. Models at 20% with "needs fix" have template issues that can be resolved with the custom template (see Template Fix section below).

| Rank | Model | Overall | Simple | Multiple | Irrelevance | Template |
|------|-------|---------|--------|----------|-------------|----------|
| 1 | Granite 4.0-3B | 96.7% | 16/16 (100%) | 7/8 (87.5%) | 6/6 (100%) | built-in |
| 2 | Granite 4.1-3B | 93.3% | 15/16 (93.8%) | 7/8 (87.5%) | 6/6 (100%) | built-in |
| 3 | Granite 4.2-3B | 93.3% | 15/16 (93.8%) | 7/8 (87.5%) | 6/6 (100%) | built-in |
| 4 | Nanbeige4-3B-Thinking | 93.3% | 15/16 (93.8%) | 7/8 (87.5%) | 6/6 (100%) | built-in |
| 5 | Ternary-Bonsai-8B Q4 | 93.3% | 15/16 (93.8%) | 7/8 (87.5%) | 6/6 (100%) | built-in |
| 6 | Ternary-Bonsai-8B TQ2 | 93.3% | 15/16 (93.8%) | 7/8 (87.5%) | 6/6 (100%) | built-in |
| 7 | xLAM-2-1B-fc-r (retest) | 93.3% | 14/16 (87.5%) | 8/8 (100%) | 6/6 (100%) | custom |
| 8 | Granite 3.2-2B | 90.0% | 15/16 (93.8%) | 6/8 (75.0%) | 6/6 (100%) | built-in |
| 9 | Qwen2.5-3B | 90.0% | 15/16 (93.8%) | 6/8 (75.0%) | 6/6 (100%) | built-in |
| 10 | xLAM-2-8B-fc-r | 90.0% | 15/16 (93.8%) | 6/8 (75.0%) | 6/6 (100%) | built-in |
| 11 | Arch-Agent-1.5B (retest) | 90.0% | 15/16 (93.8%) | 6/8 (75.0%) | 6/6 (100%) | custom |
| 12 | xLAM-2-3B-fc-r (retest) | 83.3% | 14/16 (87.5%) | 5/8 (62.5%) | 6/6 (100%) | custom |
| 13 | Llama 3.2-3B | 56.7% | 11/16 (68.8%) | 5/8 (62.5%) | 1/6 (16.7%) | built-in |
| 14 | Qwen3.5-9B | 50.0% | 9/16 (56.2%) | 0/8 (0.0%) | 6/6 (100%) | built-in |
| 15 | DeepSeek-R1-1.5B | 20.0% | 0/16 (0.0%) | 0/8 (0.0%) | 6/6 (100%) | built-in |
| 16 | DeepSeek-R1-7B | 20.0% | 0/16 (0.0%) | 0/8 (0.0%) | 6/6 (100%) | built-in |
| 17 | Hammer2.1-3B | 20.0% | 0/16 (0.0%) | 0/8 (0.0%) | 6/6 (100%) | needs fix |
| 18 | Hermes3-3B Q4 | 20.0% | 0/16 (0.0%) | 0/8 (0.0%) | 6/6 (100%) | needs fix |
| 19 | Hermes3-3B Q5 | 20.0% | 0/16 (0.0%) | 0/8 (0.0%) | 6/6 (100%) | needs fix |
| 20 | Ministral-3B | 20.0% | 0/16 (0.0%) | 0/8 (0.0%) | 6/6 (100%) | needs fix |
| 21 | Qwen2.5-Coder-7B | 20.0% | 0/16 (0.0%) | 0/8 (0.0%) | 6/6 (100%) | needs fix |
| 22 | SmallThinker-3B | 20.0% | 0/16 (0.0%) | 0/8 (0.0%) | 6/6 (100%) | needs fix |

### Template Fix Impact

Eight models initially scored 20% (passing only irrelevance) because their GGUF chat templates lacked the XML markers that llama.cpp's autoparser requires to detect and extract function calls.[26][27] The autoparser builds a grammar by rendering the template twice (with and without a dummy tool call) and diffing the output — if the template doesn't include tool-call markers, the grammar can't detect them.[26]

Three template types were created for different model families:

- **`xlam2-qwen25-tool-use.jinja`**: Uses `  tool_call ... ` markers (Qwen2.5 format)
- **`hermes3-tool-use.jinja`**: Uses `  tool_call ... ` markers (Hermes format)
- **`hammer-tool-use.jinja`**: Uses code-fenced JSON format (Hammer's native output)

| Model | Before | After | Template | Delta |
|-------|--------|-------|----------|-------|
| xLAM-2-1B-fc-r | 20% | 93.3% | Qwen2.5 | +73.3% |
| Arch-Agent-1.5B | 20% | 90.0% | Qwen2.5 | +70.0% |
| xLAM-2-3B-fc-r | 20% | 83.3% | Qwen2.5 | +63.3% |
| Hermes3-3B Q5 | 20% | 70.0% | Hermes3 | +50.0% |
| Hermes3-3B Q4 | 20% | 66.7% | Hermes3 | +46.7% |
| Hammer2.1-3B | 20% | 53.3% | Hermes3 | +33.3% |
| Qwen2.5-Coder-7B | 20% | 20% | — | 0% (not tool-trained)[15] |
| Ministral-3B | 20% | 20% | — | 0% (format mismatch)[23] |
| DeepSeek-R1-1.5B | 20% | 20% | — | 0% (reasoning model, no tool training)[20] |
| DeepSeek-R1-7B | 20% | 20% | — | 0% (too slow on Jetson, CoT exhausts tokens)[20] |
| SmallThinker-3B | 20% | 20% | — | 0% (reasoning model, excessive CoT generation)[22] |

### Models That Cannot Be Fixed with Templates

Five models remain at 20% for reasons beyond template compatibility:

- **Qwen2.5-Coder-7B:** Coding-specialized model, not trained for function calling.[15]
- **Ministral-3B:** Mistral's native tool-call format (`[TOOL_CALLS]`) doesn't map to any ChatML-based template the autoparser can detect.[23] The model hallucinates weather data instead of calling tools.
- **DeepSeek-R1 (1.5B/7B):** Reasoning models that generate long chain-of-thought about using tools but never emit structured tool calls.[20] The 1.5B model says "I should probably use the get_weather tool" in prose but doesn't output a call. The 7B model is too slow for practical testing on the Jetson (each request exceeds 120s).
- **SmallThinker-3B:** Reasoning model that generates excessive thinking blocks, timing out even single requests.[22]
- **Hammer2.1-3B:** Now scores 53.3% with the Hermes3 template — it emits tool calls but the arguments don't always match exactly (6/16 simple, 5/8 multiple). The model outputs tool calls in code-fenced JSON, and the Hermes3 template partially works but some calls are truncated or have mismatched arguments.[9]

## Model Catalog

### New Models (from SmartEst74 Jetson benchmarks research)

1. **xLAM-2-1b-fc-r** — A 1B Large Action Model by Salesforce, built on the Qwen 2.5 architecture and trained with the APIGen-MT framework, which generates high-quality multi-turn training data via simulated agent-human interactions, achieving state-of-the-art function-calling performance on BFCL and τ-bench.[4][5]

2. **Arch-Agent-1.5B** — A 1.5B function-calling and agent-optimized model by Katanemo, fine-tuned from Qwen2.5-Coder-1.5B-Instruct for multi-turn and multi-step agentic workflows with intelligent tool selection and adaptive planning.[11][12]

3. **Ternary-Bonsai-8B** — An 8B model by PrismML using a fully end-to-end 1.58-bit ternary weight architecture where every weight is constrained to {-1, 0, +1} with group-wise FP16 scale factors, achieving ~7.5× memory reduction (2.18 GB vs 16.38 GB FP16) while matching full-precision models in its parameter class; based on Qwen3-8B.[7][8]

4. **Hammer2.1-3b** — A 3B function-calling specialist by MadeAgents, fine-tuned from Qwen2.5-Coder-3B-Instruct using function masking techniques, supporting multi-step and multi-turn function calling with enhanced irrelevant-information inspection.[9]

5. **xLAM-2-3b-fc-r** — A 3B Large Action Model by Salesforce, built on the Qwen 2.5 architecture and trained with the APIGen-MT framework for multi-turn conversation and tool usage, achieving top-1 performance on the BFCL leaderboard while preserving the base model's general capabilities.[4][5]

6. **Nanbeige4-3B-Thinking** — A 3B reasoning-enhanced model by Nanbeige, pretrained on 23T tokens with a novel Fine-Grained Warmup-Stable-Decay (FG-WSD) scheduler and post-trained via Dual Preference Distillation from their flagship reasoning model plus multi-stage reinforcement learning, surpassing Qwen3-14B on average across math, science, and tool-use benchmarks.[13][14]

7. **xLAM-2-8b-fc-r** — An 8B Large Action Model by Salesforce, built on the Llama 3.1/3.2 architecture with 128K context and trained with the APIGen-MT framework for multi-turn conversation and function calling, achieving state-of-the-art agentic performance on BFCL and τ-bench.[4][6]

### Zoo Models (tool-calling capable models from existing Jetson model zoo)

8. **Qwen2.5-3B** — A 3B dense decoder-only transformer by Qwen/Alibaba featuring Grouped Query Attention, SwiGLU activation, and RoPE positional encoding, pretrained on ~18T tokens and designed for mobile and edge applications with a 32K context window.[15]

9. **Qwen2.5-Coder-7B** *(labeled "3b" in test suite, actually 7B)* — A 7B code-specialized model by Qwen/Alibaba, built on the Qwen2.5 architecture and continued-pretrained on 5.5T tokens of code-heavy data, supporting fill-in-the-middle completion, 128K context, and 92+ programming languages.[15]

10. **Qwen3.5-2B** — A 2B natively multimodal model by Qwen/Alibaba using a hybrid Gated DeltaNet + Gated Attention architecture (3:1 ratio of linear attention to full attention layers), trained with early fusion on multimodal tokens and multi-token prediction, offering 262K native context and support for 201 languages.[16]

11/12. **Hermes3-3B (Q5/Q4)** — A full-parameter fine-tune of Llama-3.2-3B by Nous Research, focused on user alignment with powerful steering controls, reliable function calling via XML-tagged tool-call format, and structured JSON output capabilities, distributed in Q4_K_M and Q5_K_M GGUF quantizations for efficient local inference.[17]

13. **Granite 4.1-3B** — A 3B dense decoder-only transformer by IBM (GQA, RoPE, SwiGLU, RMSNorm), trained from scratch on ~15T tokens via a five-phase pipeline including long-context extension to 512K, refined with multi-stage GRPO/DAPO reinforcement learning for strong instruction following and tool calling.[18]

14. **Granite 4.0-3B** — A 3B model by IBM using a hybrid Mamba-2/transformer architecture (9:1 ratio of state-space to attention layers) designed for low-latency local deployment and fast function calling within agentic workflows, delivering >70% lower memory usage and 2× faster inference than comparable dense transformers in long-context scenarios.[18]

15. **Granite 4.2-3B** — A 3B dense reasoning model by IBM with native chain-of-thought thinking capabilities inside `<think>` tags, offering flexible thinking/non-thinking modes and reasoning-augmented tool calling where the model plans which tools to invoke before making calls.[18]

16. **Granite 3.2-2B** — A 2B instruction-tuned model by IBM built on Granite 3.1, enhanced with toggleable chain-of-thought reasoning via Thought Preference Optimization (TPO) reinforcement learning, supporting function calling, RAG, and multilingual dialog with controllable thinking that preserves general performance and safety.[19]

17. **DeepSeek-R1-7B** — A 7B reasoning model by DeepSeek, distilled from the RL-trained DeepSeek-R1 (optimized via GRPO with rule-based rewards) into the Qwen2.5-Math-7B backbone through SFT on ~800K curated reasoning traces, transferring advanced chain-of-thought reasoning in math, code, and STEM.[20]

18. **DeepSeek-R1-1.5B** — A 1.5B compact reasoning model by DeepSeek, distilled from DeepSeek-R1 into the Qwen2.5-Math-1.5B backbone via SFT on ~800K reasoning samples, demonstrating that large-model reasoning patterns can be effectively transferred to very small models rather than discovered through RL on small models directly.[20][21]

19. **SmallThinker-3B** — A 3B reasoning model by PowerInfer, fine-tuned from Qwen2.5-3B-Instruct in two phases using long chain-of-thought datasets (QWQ-LONGCOT-500K and LONGCOT-Refine-500K), optimized for edge deployment and as a speculative draft model for larger reasoning models like QwQ-32B, achieving up to 70% inference speedup.[22]

20. **Ministral-3B** — A 3B dense model by Mistral from the Ministral 3 family, derived via Cascade Distillation (iterative pruning and continued training with distillation from Mistral Small 3.1) and designed for edge deployment with native vision understanding, function calling, 256K context, and Apache 2.0 licensing.[23][24]

21. **Llama 3.2-3B** — A 3.21B auto-regressive transformer by Meta, pretrained on up to 9T tokens with knowledge distillation from Llama 3.1 8B/70B (using their logits as token-level targets) and aligned via SFT, rejection sampling, and DPO, optimized for multilingual dialogue and agentic retrieval tasks on edge devices with 128K context.[25]

22. **Qwen3.5-9B** — A 9B dense natively multimodal model by Qwen/Alibaba using a hybrid Gated DeltaNet + Gated Attention architecture (3:1 ratio) with 262K native context extensible to ~1M via YaRN, trained with multi-token prediction and large-scale RL, outperforming the 3× larger Qwen3-30B on most benchmarks including GPQA, IFEval, and LongBench.[16]

## Test Harness

The test harness (`scripts/bfcl_test.py`) implements 30 BFCL-style test cases across three categories. Each test sends an OpenAI-compatible chat completion request with function definitions in the `tools` parameter and evaluates the response by comparing predicted tool calls (name + arguments) against ground-truth expected calls using simplified AST matching.

### Running a Single Model

```bash
# Launch llama-server with tool calling enabled
GGML_CUDA_ENABLE_UNIFIED_MEMORY=1 ~/llama.cpp/build/bin/llama-server \
  -m models/<model>.gguf \
  --host 127.0.0.1 --port 8090 \
  -ngl 99 -c 8192 -ctk q8_0 -ctv q8_0 -b 512 -ub 512 -fa on \
  --jinja -np 1 -t 6 --temp 0.0 --top-k 1 --repeat-penalty 1.0 --fit off

# Run tests
python3 scripts/bfcl_test.py --host 127.0.0.1 --port 8090 --model <name> --output results/<name>.json
```

### Running with Custom Template (for Qwen2.5-based models without built-in tool-call markers)

```bash
GGML_CUDA_ENABLE_UNIFIED_MEMORY=1 ~/llama.cpp/build/bin/llama-server \
  -m models/<model>.gguf \
  --host 127.0.0.1 --port 8090 \
  -ngl 99 -c 8192 -ctk q8_0 -ctv q8_0 -b 512 -ub 512 -fa on \
  --jinja --chat-template-file templates/xlam2-qwen25-tool-use.jinja \
  -np 1 -t 6 --temp 0.0 --top-k 1 --repeat-penalty 1.0 --fit off
```

### Automated Full Run (kills and reloads server between each model)

```bash
python3 scripts/run_all_bfcl.py
```

## Key Findings

1. **IBM Granite 4.0-3B is the overall champion at 96.7%.** The hybrid Mamba-2/transformer architecture (9:1 ratio) achieved perfect 16/16 on simple tests and 87.5% on multiple, the highest score of any model tested.[18] Three Granite variants (4.0, 4.1, 4.2) all scored 93.3% or above, demonstrating IBM's consistent function-calling optimization across versions.

2. **Ternary-Bonsai-8B remains a standout.** A 1.58-bit ternary model (2.18 GB TQ2_0 or 4.61 GB Q4_0-lossless) tied for 5th at 93.3%, matching full-precision 3B models despite using only {-1, 0, +1} weights.[7][8]

3. **Template compatibility is the biggest barrier.** 8 of 22 models scored 20% (irrelevance only) because their GGUF chat templates don't include the XML markers llama.cpp's autoparser needs.[26] The custom Qwen2.5 tool-use template fixed 3 of 5 tested models, boosting scores by 63–73 percentage points. Hermes3, Ministral, and DeepSeek-R1 also need model-specific templates.

4. **Model size doesn't determine function-calling ability.** The 1B xLAM-2 model (93.3% after template fix) outperformed the 3B version (83.3%), and the 1.5B Arch-Agent (90%) matched the 8B xLAM-2 (90%). Salesforce's APIGen-MT training methodology appears more important than raw parameter count.[4]

5. **Reasoning models struggle with function calling on edge hardware.** DeepSeek-R1 (1.5B and 7B) both scored 20% — their long chain-of-thought generation consumes the token budget before tool calls are emitted.[20] Qwen3.5-9B (50%) also showed this pattern with 0% on multiple-call tests.

6. **Llama 3.2-3B has an irrelevance problem.** It was the only model to fail irrelevance tests (1/6, 16.7%) — it called tools when it shouldn't have, indicating over-eager function calling.[25]

7. **All other models passed irrelevance tests.** 21 of 22 models scored 100% on hallucination detection, correctly declining to call functions when no tool was relevant.

## Project Structure

```
bfcl-jetson-test/
├── scripts/
│   ├── bfcl_test.py           # 30 BFCL-style test cases (Simple 16, Multiple 8, Irrelevance 6)
│   ├── launch_model.sh         # Single-model llama-server launcher with MTP
│   ├── run_all_bfcl.py         # Automated runner: kills/reloads server between models
│   └── retest_templates.py     # Retest script for template-fixed models
├── templates/
│   ├── xlam2-qwen25-tool-use.jinja  # Qwen2.5 tool-use template for xLAM/Hammer/Arch-Agent
│   └── qwen25-tool-use.jinja        # Generic Qwen2.5 tool-use template
├── results/                    # JSON results per model + run logs
├── docs/
│   ├── bfcl_v4_research.md     # BFCL v4 methodology research
│   └── model_summaries.md      # One-sentence model descriptions
├── models/                     # Downloaded GGUF model files
├── prompts/                    # Test prompt definitions
└── README.md                   # This file
```

## Sources

[1] Berkeley Function Calling Leaderboard (BFCL) V4 — https://gorilla.cs.berkeley.edu/leaderboard.html
[2] Patil et al., "The Berkeley Function Calling Leaderboard (BFCL)", ICML 2025 — https://proceedings.mlr.press/v267/patil25a.html
[3] BFCL GitHub README — https://github.com/ShishirPatil/gorilla/blob/main/berkeley-function-call-leaderboard/README.md
[4] Prabhakar & Liu et al., "APIGen-MT: Agentic Pipeline for Multi-Turn Data Generation", arXiv:2504.03601 — https://arxiv.org/pdf/2504.03601v4
[5] Salesforce xLAM-2-3b-fc-r GGUF Model Card — https://huggingface.co/Salesforce/xLAM-2-3b-fc-r-gguf
[6] Salesforce Llama-xLAM-2-8b-fc-r Model Card — https://huggingface.co/Salesforce/Llama-xLAM-2-8b-fc-r
[7] PrismML Ternary-Bonsai-8B GGUF Model Card — https://huggingface.co/prism-ml/Ternary-Bonsai-8B-gguf
[8] PrismML Ternary-Bonsai-8B MLX Model Card — https://huggingface.co/prism-ml/Ternary-Bonsai-8B-mlx-2bit
[9] MadeAgents Hammer2.1-3b Model Card — https://huggingface.co/MadeAgents/Hammer2.1-3b
[10] MadeAgents Hammer2.1-7b Model Card — https://huggingface.co/MadeAgents/Hammer2.1-7b
[11] Katanemo Arch-Agent-1.5B Model Card — https://huggingface.co/katanemo/Arch-Agent-1.5B
[12] Katanemo Arch-Agent-1.5B GGUF Model Card — https://huggingface.co/katanemo/Arch-Agent-1.5B.gguf
[13] Nanbeige4-3B Technical Report, arXiv:2512.06266 — https://arxiv.org/pdf/2512.06266
[14] Nanbeige4-3B-Thinking Model Card — https://huggingface.co/Nanbeige/Nanbeige4-3B-Thinking-2510
[15] Qwen2.5 Technical Report, arXiv:2412.15115 — https://arxiv.org/pdf/2412.15115v2
[16] Qwen3.5-9B Model Card — https://huggingface.co/Qwen/Qwen3.5-9B
[17] Nous Research Hermes-3-Llama-3.2-3B GGUF Model Card — https://huggingface.co/NousResearch/Hermes-3-Llama-3.2-3B-GGUF
[18] IBM Granite 4.0 Documentation — https://ibm.com/granite/docs/models/granite4-0
[19] IBM Granite 3.2 Announcement — https://theoutpost.ai/news-story/ibm-unveils-granite-3-2-a-new-era-of-efficient-and-flexible-enterprise-ai-12519
[20] DeepSeek-R1 Paper, arXiv:2501.12948 — https://arxiv.org/pdf/2501.12948v2
[21] DeepSeek-R1-Distill-Qwen-1.5B Model Card — https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B
[22] PowerInfer SmallThinker-3B Model Card — https://huggingface.co/PowerInfer/SmallThinker-3B-Preview
[23] Ministral 3 Technical Report, arXiv:2601.08584 — https://arxiv.org/html/2601.08584v1
[24] Mistral Ministral Announcement — https://mistral.ai/news/ministraux/
[25] Llama 3.2 Overview — https://aiwiki.ai/wiki/llama_3_2
[26] llama.cpp PR #11616: tool-call chatml + jinja support — https://github.com/ggml-org/llama.cpp/pull/11616
[27] vLLM Tool Calling Documentation — https://docs.vllm.ai/en/v0.9.0/features/tool_calling.html