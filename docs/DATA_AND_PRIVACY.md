# Dataset acquisition, safe publication and privacy boundaries

- Download original public benchmark datasets using each notebook's documented pinned source and checksum; do not redistribute protected third-party texts by copying a notebook's raw cache into this repository.
- No raw crisis-language posts or clinical interview transcripts are included. Generated query-level research exports may contain public text, user source IDs or non-protected label references and should be vetted before public release.
- A recipient with only a few local labels is simulated using publishing/source partitions. They are not independent institutions.
- Record-level idealized Laplace guarantees apply **only** to specific clipped label-derived donor release vectors under fixed public bins and known record counts. They do not protect source membership, user text or the full RAG pipeline.
- The multi-budget privacy/cold-start study's research transcript conservatively composes to epsilon<=77.5 for each donor source if all draws overlap; a one-time epsilon=4 mechanism does not certify the whole transcript.
- An institutional deployment would need membership/privacy threat-model analysis, fresh controlled consent where required, secure operations, accounting across subsequent releases and independent qualitative safety assessment. No new human validation is requested or performed in this project.

## Model/source references added in the final revision

MiniLM: https://arxiv.org/abs/2002.10957 and https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2 . Qwen2.5: https://arxiv.org/abs/2412.15115 and https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct . Amod provider: https://huggingface.co/datasets/Amod/mental_health_counseling_conversations (DOI 10.57967/hf/1581; access conditions apply). These external sources are cited rather than bundled or relicensed.
