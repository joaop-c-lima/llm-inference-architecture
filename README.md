# O Modelo Não Cabe na Memória

Pipeline experimental para quantizar o Qwen2.5 e fazê-lo rodar dentro de um orçamento de VRAM limitado, sem degradar drasticamente a qualidade — com dados empíricos que justificam a escolha do método.

## Descrição do problema

Um LLM em FP16 ocupa aproximadamente `nº de parâmetros × 2 bytes` de memória só para os pesos. O Qwen2.5-14B precisa de ~28GB, o Qwen2.5-32B de ~64GB — nenhum dos dois cabe numa GPU de 12GB, o cenário alvo deste trabalho. Mesmo o Qwen2.5-1.5B (usado aqui como modelo de validação), que precisa de ~3.1GB só de pesos, já não sobra margem para o KV-cache numa GPU de 6GB (a usada para desenvolver e validar este pipeline) — carregá-lo em FP16 puro já produz `CUDA out of memory`.

Memória total de inferência = **pesos + KV-cache** (cresce com o tamanho do contexto e do batch) **+ overhead** de ativações/framework. Reduzir só o tamanho do checkpoint em disco não resolve o problema — é preciso reduzir a precisão numérica dos pesos (e, para alguns métodos, das ativações) para que o modelo caiba de fato em VRAM durante a execução.

## Fundamentação teórica

**Quantização** é o mapeamento de valores contínuos/alta precisão (tipicamente FP32 ou FP16) para um conjunto discreto menor (INT8, INT4, NF4...), aplicado aos pesos do modelo e, em alguns métodos, também às ativações. Isso reduz o consumo de memória proporcionalmente aos bits usados (ex. INT4 usa 1/4 do espaço do FP16) e pode acelerar a inferência, já que menos dados precisam trafegar entre a VRAM e as unidades de computação — geração token-a-token com batch pequeno costuma ser limitada por *memory bandwidth*, não por poder de cômputo, então mover menos bytes ajuda mesmo com o custo extra de desempacotar os valores quantizados.

O trade-off é qualidade: reduzir a precisão introduz erro de quantização, que se acumula pelas camadas da rede. Diferentes algoritmos usam estratégias diferentes para minimizar esse erro — calibração com dados representativos, quantização por grupo (*group size*) em vez de por tensor inteiro, ou tratamento especial para pesos/ativações que têm mais impacto no resultado final.

## Algoritmos de quantização usados

Todos os quatro métodos abaixo têm suporte oficial confirmado pela documentação do Qwen2.5. GGUF via llama.cpp (k-quants) foi deixado fora do escopo deste pipeline por decisão do grupo.

### bitsandbytes / NF4

Quantização **on-the-fly**: não existe checkpoint quantizado salvo em disco — os pesos são convertidos para 4-bit (formato NormalFloat4, do QLoRA) no momento do carregamento, e desempacotados de volta para FP16 nas multiplicações. É o método mais simples de usar (não precisa de corpus de calibração nem de script de quantização separado) e o único que não gera artefato intermediário.

### AWQ (Activation-aware Weight Quantization)

Recomendação principal da própria documentação do Qwen para este modelo. Calibra a quantização considerando quais pesos têm mais impacto nas ativações de maior magnitude, preservando-os com mais precisão. Exige um corpus de calibração (`data/calibration_prompts.txt`) e gera um checkpoint quantizado salvo em disco antes de poder ser usado para inferência.

**Pegadinha encontrada**: o corpus de calibração é concatenado e cortado em blocos de `max_calib_seq_len` tokens (padrão 512) — um corpus curto produz zero blocos e `torch.cat(): expected a non-empty list`. Corrigido usando `max_calib_seq_len=128`.

### GPTQ

Também suportado oficialmente. Usa uma aproximação da matriz Hessiana para decidir a ordem/magnitude dos ajustes de quantização por camada. Sempre rodado em **W4A16** (pesos em 4-bit, ativações em 16-bit) — testar W4A4 é conhecido por colapsar a perplexidade em modelos Qwen2.5 pequenos.

### GGUF Q4_K_M (llama.cpp)

Ao contrário dos outros três (todos via Transformers), roda por fora do ecossistema PyTorch inteiramente, usando o motor de inferência do llama.cpp via bindings Python (`llama-cpp-python`). Não é quantização uniforme: usa "k-quants" — bits por tensor variam por importância (a maioria das camadas em 4-bit, algumas em 6-bit, como `attn_v`/`ffn_down`), o que empiricamente teve o melhor equilíbrio qualidade/velocidade entre os quatro métodos testados.

## Métricas e protocolo de avaliação

| Categoria | Métrica | Como é medida |
|---|---|---|
| Memória | VRAM de pico (carregamento e geração) | `nvidia-smi --query-gpu=memory.used` — funciona igual para qualquer backend, ao contrário do contador interno do PyTorch |
| Latência | TTFT (tempo até o primeiro token), tokens/s em regime estável | Streaming token-a-token, TTFT medido separado do restante da geração |
| Qualidade intrínseca | Perplexidade | Janela deslizante sobre o WikiText-2 (`data/eval_corpus.txt`), nunca reaproveitando os prompts de calibração ou latência |
| Qualidade extrínseca | Acurácia downstream | Subconjunto fixo do MMLU (5 matérias × 20 perguntas, 5-shot), pontuado por log-probabilidade das letras A/B/C/D |

Cada execução completa roda em processo separado (`run_experiment.py` chamado via subprocess por `run_all.py`) — necessário porque a VRAM de um backend não é liberada de forma confiável só saindo de uma função Python. O protocolo pede N=30 repetições de latência por prompt e 3 execuções completas independentes por (modelo, método), capturando variância de sistema entre execuções.

### Resultados de validação (Qwen2.5-1.5B-Instruct, N=5, execução única)

Números de uma checagem rápida do pipeline, não do protocolo completo (N=30 × 3 execuções) — servem para confirmar que os métodos funcionam e para uma primeira leitura de tendência, não como resultado final.

| Métrica | FP16 | bnb/NF4 | AWQ | GPTQ | GGUF Q4_K_M |
|---|---|---|---|---|---|
| VRAM (carregamento) | 3.09 GB | 1.24 GB | 1.15 GB | 1.15 GB | 1.44 GB |
| Latência mediana (100 tokens) | 2065 ms | 1823 ms | 27.6 s | 6.9 s | 725 ms |
| Tokens/s mediano | 49.0 | 56.0 | 3.7 | 14.6 | 139.5 |
| Perplexidade (WikiText-2) | 9.19 | 9.95 | 10.10 | 11.08 | 9.64 |
| Acurácia MMLU | 56% | 49% | 53% | 47% | 55% |

A latência do AWQ é um artefato específico do hardware de desenvolvimento (desalinhamento entre `nvcc` e a versão de `torch` exigida pelo `transformers` instalado forçou o fallback `torch_awq`, sem kernel CUDA dedicado) — não é característica do método em geral.

## Estrutura de pastas e arquivos

```
├── config.py                    registry de modelos/métodos, hiperparâmetros do protocolo
├── backend.py                   interface unificada de carregamento (Transformers + llama-cpp-python)
├── manifest.py                  grava manifesto JSON por execução (commit, versões, GPU, hiperparâmetros)
├── results.py                   ExperimentResult / ResultStore (schema dos CSVs de resultado)
├── run_experiment.py            roda as 4 métricas para um (modelo, método, execução)
├── run_all.py                   orquestrador — chama run_experiment.py por método × execução
│
├── quantize/
│   ├── quantize_awq.py          quantiza e salva checkpoint AWQ
│   └── quantize_gptq.py         quantiza e salva checkpoint GPTQ
│
├── prepare/
│   ├── prepare_eval_corpus.py   gera data/eval_corpus.txt (WikiText-2)
│   └── prepare_mmlu_subset.py   gera data/mmlu_subset.jsonl
│
├── data/
│   ├── calibration_prompts.txt  corpus de calibração (só AWQ/GPTQ)
│   ├── latency_prompts.txt      prompts fixos para medição de latência
│   ├── eval_corpus.txt          corpus de perplexidade
│   └── mmlu_subset.jsonl        subconjunto fixo do MMLU
│
├── results/                     um CSV por (método, modelo, execução)
├── manifests/                   um JSON por execução
├── models/                      checkpoints quantizados (gerado localmente, não versionado)
└── third_party/llama.cpp/       clone + build do llama.cpp (gerado localmente, não versionado)
```

## Arquitetura do código

O design segue um padrão orquestrador → interface → experimento:

- **`config.py`** é o registro central — chave curta de modelo → repo HF, lista de métodos, hiperparâmetros do protocolo. `run_all.py` e `run_experiment.py` leem daqui, nunca duplicam essas constantes.
- **`backend.py`** é a interface que esconde as diferenças entre métodos. `load_model_and_tokenizer(model_path, method)` devolve sempre um par `(model, tokenizer)` com o mesmo contrato — `.generate()`, chamável com `.loss`/`.logits`, `tokenizer(...)`/`.decode()` — não importa se por trás é Transformers (fp16/bnb/awq/gptq) ou llama-cpp-python (gguf). Para GGUF, isso significa um adaptador (`_GGUFModelAdapter`/`_GGUFTokenizerAdapter`) que imita a API do Transformers o suficiente para o resto do pipeline não precisar saber a diferença.
- **`run_experiment.py`** é o experimento em si: carrega via `backend.py`, mede as 4 métricas, salva CSV bruto (uma linha por medição) e um manifesto de reprodutibilidade.
- **`run_all.py`** é o orquestrador: para um modelo escolhido explicitamente (nunca todos os modelos registrados de uma vez — evita rodar o 32B sem querer numa instância paga), itera método × execução e lança `run_experiment.py` como processo novo a cada vez.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`torch`/`torchvision` no `requirements.txt` estão pinados numa versão específica — antes de instalar, confirme que ela tem build compatível com o CUDA toolkit (`nvcc --version`) da máquina. Se precisar de outra versão de CUDA, use `--index-url https://download.pytorch.org/whl/cuXXX` na instalação do torch.

Autenticação no Hugging Face (evita rate limit):
```bash
hf auth login
```

### GGUF (opcional, só se for usar o método `gguf_q4_k_m`)

`pip install -r requirements.txt` instala o `llama-cpp-python` **sem suporte a CUDA** — cai silenciosamente pra CPU, ~30x mais lento e sem erro nenhum avisando. Reinstale com:
```bash
CMAKE_ARGS="-DGGML_CUDA=on" pip install llama-cpp-python --force-reinstall --no-cache-dir
```

```bash
git clone https://github.com/ggerganov/llama.cpp third_party/llama.cpp
cmake -S third_party/llama.cpp -B third_party/llama.cpp/build -DGGML_CUDA=on
cmake --build third_party/llama.cpp/build -j 6

python3 third_party/llama.cpp/convert_hf_to_gguf.py --outfile models/<chave>-fp16.gguf <caminho_ou_repo_do_modelo>
third_party/llama.cpp/build/bin/llama-quantize models/<chave>-fp16.gguf models/<chave>-q4_k_m.gguf Q4_K_M
```

## Como rodar

**1. Gerar os corpora fixos** (uma vez, precisa de internet):
```bash
python3 prepare/prepare_eval_corpus.py
python3 prepare/prepare_mmlu_subset.py
```

**2. Quantizar** (uma vez por modelo, para os métodos que precisam de checkpoint em disco):
```bash
python3 quantize/quantize_awq.py --model qwen1.5b
python3 quantize/quantize_gptq.py --model qwen1.5b
```
(`fp16` e `bnb_nf4` não precisam desse passo — carregam direto do repositório HF.)

**3. Rodar um experimento isolado**:
```bash
python3 run_experiment.py --model qwen1.5b --method bnb_nf4 --run 1
```

**4. Rodar o protocolo completo** (todos os métodos, `N_EXECUTIONS` vezes cada, para um modelo):
```bash
python3 run_all.py --model qwen1.5b
```

Resultados em `results/{método}_{modelo}_run{N}.csv`, manifesto correspondente em `manifests/{método}_{modelo}_run{N}.json`.
