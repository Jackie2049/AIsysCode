# --- train code ---

# Megatron-LM
cd train-code
git clone https://github.com/NVIDIA/Megatron-LM.git

# grouped_gemm
cd train-code
git clone https://github.com/fanshiqing/grouped_gemm.git

# --- RL code ---

# verl
cd train-code
git clone https://github.com/volcengine/verl.git
cd verl
git checkout v0.7.0

# --- infer code ---

# vLLM
cd vllm-repo
git clone https://github.com/vllm-project/vllm.git
git clone https://github.com/vllm-project/vllm-ascend.git

# SGLang
cd sglang-repo
git clone https://github.com/sgl-project/sglang.git

# --- model code ---

# transformers
cd transformers
git clone https://github.com/huggingface/transformers.git