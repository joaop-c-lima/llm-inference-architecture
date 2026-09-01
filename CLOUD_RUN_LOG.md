# Cloud Run Log

Registro passo a passo da execução na máquina alugada (RunPod).

## Ambiente

- Provedor: RunPod
- GPU: A40 (48GB VRAM), $0.44/hr
- Template: Runpod Pytorch 2.8.0 (`runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`)
- Pod: `left_turquoise_mollusk` (ID `lxitmuqn85243b`)

## Passos

### 1. Conexão SSH

Chave existente reutilizada (`~/.ssh/id_ed25519`, a mesma do GitHub). Conectado via proxy SSH do RunPod:

```bash
ssh lxitmuqn85243b-6441126d@ssh.runpod.io -i ~/.ssh/id_ed25519
```

Primeira conexão pediu confirmação de host key (esperado, TOFU) — aceito com `yes`. Conexão estabelecida com sucesso.

### 2. Sessão persistente (tmux)

```bash
tmux new -s pipeline
```

Confirmado pela barra de status:
```
[pipeline]0:bash*                                 "e0c0f32a09d1" 00:41 31-Aug-26
```

### 3. Clonar o repositório

```bash
git clone https://github.com/joaop-c-lima/llm-inference-architecture.git
cd llm-inference-architecture
```

43 objetos, 475.39 KiB, sem erro.

### 4. Confirmar torch/CUDA pré-instalados

```bash
python -c "import torch; print(torch.__version__)"
nvcc --version
```

```
torch: 2.8.0+cu128
nvcc: release 12.8, V12.8.93
```

**Alinhados** — ao contrário do laptop (nvcc 12.0 vs. torch exigindo >=2.11/cu13), aqui nvcc e torch batem na mesma versão CUDA (12.8). Kernels compilados (Marlin/GEMM/gptq_triton) devem funcionar sem precisar do fallback lento (`torch_awq`/`gptq_torch`) usado no laptop.

### 5. Instalar dependências restantes

```bash
grep -Ev "^torch(vision)?==" requirements.txt | pip install -r /dev/stdin
```

Instalado sem erro (transformers, accelerate, bitsandbytes, autoawq, gptqmodel, llama-cpp-python, datasets, huggingface_hub, sentencepiece, gguf + transitivas). `torch`/`torchvision` não aparecem na lista de instalados — confirma que o alinhamento com `nvcc` 12.8 não foi mexido.

### 6. Login no Hugging Face

```bash
hf auth login
```

Login bem-sucedido via token colado (permissão `fineGrained`, salvo como `pod`).

### 7. Sanity check no modelo pequeno (validar ambiente)

`transformers` importa `torchao` de cara; a versão instalada (0.18.0) exige API do torch mais nova que a 2.8.0 do pod (`ImportError: cannot import name 'ScalingType'`). Corrigido removendo o pacote (nenhum dos 5 métodos usa):
```bash
pip uninstall -y torchao
```

```bash
python sanity_check.py --model qwen1.5b --method fp16
```

Rodou sem erro. Saída com acentuação quebrada no terminal (`análise` → `an_lise`) — locale do pod, não afeta o texto gerado de fato (Python não lançou `UnicodeEncodeError`, é só exibição). Conteúdo estruturalmente coerente (cabeçalhos, listas, explicação tecnicamente correta) — **aprovado**.

### 8. Sanity check no modelo alvo (14B)

```bash
python sanity_check.py --model qwen14b --method fp16
```

Baixou (~28GB) e carregou em FP16 na A40 (48GB) sem OOM. Saída tecnicamente coerente (complexidades O(n)/O(n²)/O(1) corretas para os 3 algoritmos de ordenação) — **aprovado**. Confirma a hipótese central: o 14B cabe em FP16 numa GPU de 48GB (não caberia em 12GB, que é o cenário do trabalho).

### 9. Sanity check bnb/NF4 no 14B

```bash
python sanity_check.py --model qwen14b --method bnb_nf4
```

Funcionou.

### 10. Quantizar AWQ (14B)

```bash
python quantize/quantize_awq.py --model qwen14b
```

Concluído: `Saved AWQ checkpoint to models/qwen14b-awq` (48/48 blocos, ~21min17s).

### 11. Sanity check AWQ (14B)

```bash
python sanity_check.py --model qwen14b --method awq
```

Funcionou.

### 12. Quantizar GPTQ (14B)

```bash
python quantize/quantize_gptq.py --model qwen14b
```

Concluído (após recuperação de pod: resize de disco pra 120GB de Volume disk, reconexão SSH, reinstalação de dependências, tmux recriado — repo e cache HF sobreviveram em `/workspace`, checkpoint AWQ intacto).

### 13. Sanity check GPTQ (14B)

```bash
python sanity_check.py --model qwen14b --method gptq
```

Primeira tentativa falhou: `ImportError: Loading a GPTQ quantized model requires optimum` — mesma pegadinha do laptop (dependência oculta do Transformers pro GPTQ, só checada em runtime, nunca esteve no `requirements.txt`). Corrigido:
```bash
pip install optimum
```
`requirements.txt` atualizado no repositório pra incluir `optimum`, evitando repetir isso em futuras recuperações de pod.

Rodou com sucesso após `pip install optimum` — **aprovado**.

### 14. Build do llama.cpp (para GGUF)

Antes do build: descoberto que o resize do disco (50GB → 120GB de Volume disk) também disparou uma nova migração de container (hostname mudou de novo). O repositório havia sido re-clonado na raiz efêmera do container em vez de `/workspace` durante a recuperação anterior — AWQ e GPTQ funcionaram porque foram **re-quantizados** depois da migração (reaproveitando o cache HF de `/workspace/.cache`, que é independente de onde o repo está), mas os checkpoints ficaram de novo no lugar errado.

Corrigido movendo o repositório pro lugar persistente, sem perder os checkpoints já gerados:
```bash
mv /llm-inference-architecture /workspace/llm-inference-architecture
cd /workspace/llm-inference-architecture
```

```bash
git clone https://github.com/ggerganov/llama.cpp third_party/llama.cpp
cmake -S third_party/llama.cpp -B third_party/llama.cpp/build -DGGML_CUDA=on
cmake --build third_party/llama.cpp/build -j 8
```

`[100%] Built target llama-app` — build concluído sem erro.

### 15. Converter e quantizar GGUF (14B)

```bash
python3 third_party/llama.cpp/convert_hf_to_gguf.py --outfile models/qwen14b-fp16.gguf "$(python3 -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen2.5-14B-Instruct'))")"
```

`Model successfully exported to models/qwen14b-fp16.gguf` — conversão concluída.

```bash
third_party/llama.cpp/build/bin/llama-quantize models/qwen14b-fp16.gguf models/qwen14b-q4_k_m.gguf Q4_K_M
```

Concluído: 28173.21 MiB (16 BPW) → 8566.04 MiB (4.87 BPW), ~12min56s.

### 16. Sanity check GGUF (14B)

```bash
python sanity_check.py --model qwen14b --method gguf_q4_k_m
```

Primeira tentativa: ~7min30s por prompt (0.22 tok/s) — velocidade de CPU, não de GPU. Causa: reinstalamos `llama-cpp-python` no pod via `requirements.txt` sem o `CMAKE_ARGS="-DGGML_CUDA=on"` usado no laptop, então instalou sem suporte CUDA.

Corrigido:
```bash
CMAKE_ARGS="-DGGML_CUDA=on" pip install llama-cpp-python --force-reinstall --no-cache-dir
```

Depois disso, saída coerente (complexidades do Bubble Sort corretas) — **aprovado**.

Reconfirmação final: todos os 5 métodos rodados em sequência (`fp16`, `bnb_nf4`, `awq`, `gptq`, `gguf_q4_k_m`) sem nenhum download novo — todos aprovados.

### 17. Protocolo completo (N=30, 3 execuções)

```bash
python run_all.py --model qwen14b
```

Parâmetros: N_WARMUP=5, N_REPS=30, MAX_NEW_TOKENS=100, N_EXECUTIONS=3 — 5 métodos × 3 execuções = 15 rodadas completas.

_Em andamento._
