# BFCL Test Suite — Model Summaries

## New Models

1. **xLAM-2-1b-fc-r**: A 1B Large Action Model by Salesforce, built on the Qwen 2.5 architecture and trained with the novel APIGen-MT framework (which generates high-quality multi-turn training data via simulated agent-human interactions), achieving state-of-the-art function-calling performance on BFCL and τ-bench that outperforms frontier models like GPT-4o.

2. **Arch-Agent-1.5B**: A 1.5B function-calling and agent-optimized model by Katanemo, fine-tuned from Qwen2.5-Coder-1.5B-Instruct and specifically designed for multi-turn and multi-step agentic workflows with intelligent tool selection, adaptive planning, and seamless external API integration.

3. **Ternary-Bonsai-8B**: An 8B model by PrismML using a fully end-to-end 1.58-bit ternary weight architecture where every weight is constrained to {-1, 0, +1} (with group-wise FP16 scale factors), achieving a ~9× memory reduction (~1.75 GB vs. ~16.4 GB for FP16) while matching or exceeding full-precision models in its parameter class.

4. **Hammer2.1-3b**: A 3B function-calling specialist by MadeAgents, fine-tuned from Qwen2.5-Coder-3B-Instruct using function masking techniques, supporting both multi-step and multi-turn function calling with enhanced irrelevant-information inspection to avoid unnecessary tool calls.

5. **xLAM-2-3b-fc-r**: A 3B Large Action Model by Salesforce, built on the Qwen 2.5 architecture and trained with the APIGen-MT framework for multi-turn conversation and tool usage, achieving top-1 performance on the BFCL leaderboard while preserving the base model's general capabilities.

6. **Nanbeige4-3B-Thinking**: A 3B reasoning-enhanced model by Nanbeige, pretrained on 23T tokens with a novel Fine-Grained Warmup-Stable-Decay (FG-WSD) scheduler and post-trained via Dual Preference Distillation from their flagship reasoning model plus multi-stage reinforcement learning, surpassing Qwen3-14B on average across math, science, and tool-use benchmarks.

7. **xLAM-2-8b-fc-r**: An 8B Large Action Model by Salesforce, built on the Llama 3.1/3.2 architecture with 128K context and trained with the APIGen-MT framework for multi-turn conversation and function calling, achieving state-of-the-art agentic performance on BFCL and τ-bench.

## Zoo Models

8. **qwen2.5-3b**: A 3B dense decoder-only transformer by Qwen/Alibaba featuring Grouped Query Attention, SwiGLU activation, and RoPE positional encoding, pretrained on ~18T tokens and specifically designed for mobile and edge applications with a 32K context window.

9. **qwen2.5-coder-7b** *(labeled "3b" in test suite, actually 7B)*: A 7B code-specialized model by Qwen/Alibaba, built on the Qwen2.5 architecture and continued-pretrained on 5.5T tokens of code-heavy data, supporting fill-in-the-middle completion, 128K context, and 92+ programming languages with performance competitive with GPT-4o on coding benchmarks.

10. **qwen3.5-2b**: A 2B natively multimodal model by Qwen/Alibaba using a hybrid Gated DeltaNet + Gated Attention architecture (3:1 ratio of linear attention to full attention layers), trained with early fusion on multimodal tokens and multi-token prediction, offering 262K native context and support for 201 languages.

11/12. **hermes3-3b-q5 / hermes3-3b-q4**: A full-parameter fine-tune of Llama-3.2-3B by Nous Research, focused on user alignment with powerful steering controls, reliable function calling via XML-tagged tool-call format, and structured JSON output capabilities, distributed in Q4_K_M and Q5_K_M GGUF quantizations for efficient local inference.

13. **granite4.1-3b**: A 3B dense decoder-only transformer by IBM (GQA, RoPE, SwiGLU, RMSNorm), trained from scratch on ~15T tokens via a five-phase pipeline including long-context extension to 512K, sharing the same architecture and weights as Granite 4.0 3B Micro and refined with multi-stage GRPO/DAPO reinforcement learning for strong instruction following and tool calling.

14. **granite4-3b**: A 3B model by IBM using a hybrid Mamba-2/transformer architecture (9:1 ratio of state-space to attention layers) designed for low-latency local deployment and fast function calling within agentic workflows, delivering >70% lower memory usage and 2× faster inference than comparable dense transformers in long-context scenarios.

15. **granite4.2-3b**: A 3B dense reasoning model by IBM with native chain-of-thought "thinking" capabilities inside `<think>` tags, offering flexible thinking/non-thinking/low-effort modes and reasoning-augmented tool calling where the model plans which tools to invoke before making calls, purpose-built for enterprise agentic workflows.

16. **granite3.2-2b**: A 2B instruction-tuned model by IBM built on Granite 3.1, enhanced with toggleable chain-of-thought reasoning via Thought Preference Optimization (TPO) reinforcement learning, supporting function calling, RAG, and multilingual dialog with controllable thinking that preserves general performance and safety.

17. **deepseek-r1-7b**: A 7B reasoning model by DeepSeek, distilled from the RL-trained DeepSeek-R1 (optimized via GRPO with rule-based rewards) into the Qwen2.5-Math-7B backbone through SFT on ~800K curated reasoning traces, transferring advanced chain-of-thought reasoning in math, code, and STEM without performing direct RL on the student model.

18. **deepseek-r1-1.5b**: A 1.5B compact reasoning model by DeepSeek, distilled from DeepSeek-R1 into the Qwen2.5-Math-1.5B backbone via SFT on ~800K reasoning samples, demonstrating that large-model reasoning patterns can be effectively transferred to very small models rather than discovered through RL on small models directly.

19. **smallthinker-3b**: A 3B reasoning model by PowerInfer, fine-tuned from Qwen2.5-3B-Instruct in two phases using long chain-of-thought datasets (QWQ-LONGCOT-500K and LONGCOT-Refine-500K), optimized for edge deployment and as a speculative draft model for larger reasoning models like QwQ-32B, achieving up to 70% inference speedup.

20. **ministral-3b**: A 3B dense model by Mistral from the Ministral 3 family, derived via Cascade Distillation (iterative pruning and continued training with distillation) and designed for edge deployment with native vision understanding, function calling, 256K context, and Apache 2.0 licensing.

21. **llama3.2-3b**: A 3.21B auto-regressive transformer by Meta, pretrained on up to 9T tokens with knowledge distillation from Llama 3.1 8B/70B (using their logits as token-level targets) and aligned via SFT, rejection sampling, and DPO, optimized for multilingual dialogue and agentic retrieval tasks on edge devices with 128K context.

22. **qwen3.5-9b**: A 9B dense natively multimodal model by Qwen/Alibaba using a hybrid Gated DeltaNet + Gated Attention architecture (3:1 ratio) with 262K native context extensible to ~1M via YaRN, trained with multi-token prediction and large-scale RL, outperforming the 3× larger Qwen3-30B on most benchmarks including GPQA, IFEval, and LongBench.