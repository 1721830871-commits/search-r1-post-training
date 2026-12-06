# Sources and licenses

The training and evaluation code carries the Apache License 2.0 supplied with the original project. The project implements its own small local loop for the interactive retrieval protocol described by Jin et al. in [Search-R1](https://arxiv.org/abs/2503.09516). The [authors' reference repository](https://github.com/PeterGriffinJin/Search-R1/tree/598e61bd1d36895726d28a8d06b3a15bed19f5d3) is a separate Apache-2.0 project.

The included training and development questions and evidence paragraphs adapt short public biographical facts from Wikipedia. Those data and their condition variants are provided under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Each row of `data/corpus.jsonl` records a title and original article URL. The article history identifies its contributors. `data/source_observations.jsonl` maps these sources to evidence IDs. The source text was paraphrased, paired into two-hop questions and partitioned into training and development splits. The resulting annotations are project-generated.

The published audit statistics refer to an independently constructed local evaluation derived from [MuSiQue-Ans](https://github.com/StonyBrookNLP/musique) (Trivedi et al., [TACL 2022](https://aclanthology.org/2022.tacl-1.31/), data under CC BY 4.0). Rows in `results/audit_outcomes.jsonl` contain numbered condition-level outcomes, without original questions, answers, evidence passages, or generated responses.

The optional base checkpoint, [HuggingFaceTB/SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac), is separately distributed under Apache-2.0. Obtain it from its publisher for model-based training. No model weights are included here.
