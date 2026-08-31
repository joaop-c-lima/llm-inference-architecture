# Cloud Environment Notes

No laptop, o `nvcc` (toolkit CUDA do sistema, travado em 12.0) ficou desalinhado com a versão de `torch` que o `transformers`/`gptqmodel` instalados exigiam (>=2.11). Isso quebrou a compilação JIT dos kernels rápidos (Marlin, GEMM) de AWQ e GPTQ, forçando o fallback `torch_awq` — cerca de 15x mais lento que os outros métodos.

Antes de instalar `autoawq`/`gptqmodel` na instância alugada:

1. Checar `nvcc --version` e `python -c "import torch; print(torch.__version__)"` — anotar os dois.
2. Instalar `torch`/`torchvision` primeiro, pinados numa versão + `--index-url` cuXXX compatível com esse `nvcc`, antes de instalar `autoawq`/`gptqmodel`.
3. Só depois instalar o resto (`autoawq`, `gptqmodel`, `bitsandbytes`, `llama-cpp-python`).
4. Reconferir `python -c "import torch; print(torch.__version__)"` depois de instalar tudo — se mudou sozinho, alguma lib puxou upgrade de torch sem avisar (foi exatamente isso que aconteceu no laptop).
5. Se `nvcc` e `torch` baterem, os kernels compilados (Marlin/GEMM/gptq_triton) devem funcionar sem precisar do fallback lento — vale tentar `backend="gemm"` (AWQ) e o padrão `auto` (GPTQ) antes de recair pro fallback `torch_awq`/`gptq_torch`.
