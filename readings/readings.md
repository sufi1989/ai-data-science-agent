# Claude Prompt Engineering Study Guide

| Section | Priority | Should Study? | Why It Matters for Your System |
|--------|----------|---------------|--------------------------------|
| Overview | Low | Optional | General intro, not critical for implementation |
| Prompting best practices | High | Yes | Core foundation for designing planner, coder, reviewer prompts |
| Prompting Claude Fable 5 | Low | No | Model-specific, not relevant for your local LLM setup |
| Prompting Claude Opus 4.8 | Low | No | Model-specific, same reasoning as above |
| Console prompting tools | Low | No | Only useful if using Anthropic console directly |
| Test and evaluate | High | Yes | Helps you define success criteria and validate pipeline outputs |
| Define success and build evaluations | High | Yes | Critical for making your system reliable and measurable |
| Using the Evaluation Tool in Console | Medium | Optional | Useful conceptually, but tool itself not required |
| Reducing latency | Low | No | Performance optimization, not your current bottleneck |
| Strengthen guardrails | High | Yes | Prevents coder hallucination (e.g., fake dataframe issue) |
| Reduce hallucinations | High | Yes | Directly fixes incorrect or fabricated outputs |
| Increase output consistency | High | Yes | Ensures structured, repeatable outputs across runs |
| Mitigate jailbreaks | Low | No | More relevant for public-facing systems |
| Reduce prompt leak | Low | No | Security-focused, not needed for local pipeline |
| Reference | Medium | Optional | Good for lookup, not required reading |
| Glossary | Low | Optional | Only if you need terminology clarification |


# Hugging Face Course Study Guide (Focused for Your Pipeline)

| Section | Priority | Should Study? | Why It Matters for Your System |
|--------|----------|---------------|--------------------------------|
| Transformer models (Chapter 1) | Medium | Yes (skim) | Helps you understand how LLMs work conceptually (attention, tokens, limitations) |
| Using Transformers (Chapter 2) | Medium | Optional | Useful if you plan to run or test models locally via HF |
| Fine-tuning a pretrained model (Chapter 3) | Low | No (for now) | Not needed unless you plan to train your own models |
| Sharing models and tokenizers (Chapter 4) | Low | No | Not relevant to your current pipeline |
| The Datasets library (Chapter 5) | High | Yes | Very useful for dataset handling, profiling, slicing, and pipeline inputs |
| The Tokenizers library (Chapter 6) | Medium | Optional | Helps understand tokenization, but not critical right now |
| Classical NLP tasks (Chapter 7) | Medium | Optional | Good for understanding capabilities, not directly needed |
| How to ask for help (Chapter 8) | Low | Optional | Useful for debugging, not core learning |
| Building and sharing demos (Chapter 9) | Low | No | Only useful if you want to build UI apps |
| Curate high-quality datasets (Chapter 10) | High | Yes | Important for clean data input and evaluation (fits your pipeline well) |
| Fine-tune Large Language Models (Chapter 11) | Low | No (for now) | Advanced topic, only needed if you move into training models |