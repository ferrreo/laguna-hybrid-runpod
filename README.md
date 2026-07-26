# Laguna Hybrid RunPod

AMD64/SM120 image for `0xSero/Laguna-S-2.1-Hybrid-2.75bpw`, derived from
`vllm/vllm-openai:v0.25.1`, model author's pinned EXL3 runtime overlay, and a
minimal RunPod Serverless handler.

Model weights download at startup into `/runpod-volume`; image contains no
Hugging Face credentials or model weights.
