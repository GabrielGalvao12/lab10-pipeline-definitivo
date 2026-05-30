# Laboratório 10: O Pipeline Definitivo — RAG, QLoRA e Otimização de Inferência na GPU

> **Partes deste laboratório foram geradas/complementadas com IA, revisadas e validadas por [Seu Nome]**

---

## 📋 Visão Geral

Este laboratório implementa um pipeline de IA ponta a ponta para o cenário corporativo da **HealthTech**, onde um modelo Llama fine-tunado por QLoRA precisa processar ~30.000 tokens recuperados por um sistema RAG e gerar resumos clínicos de 500 palavras. O desafio central é evitar o erro de **Out-Of-Memory (OOM)** na GPU combinando três técnicas de otimização distintas.

---

## 🗂️ Estrutura do Repositório

```
lab10-pipeline-definitivo/
├── lab10_pipeline_definitivo.ipynb   # Código principal do laboratório
├── benchmark_lab10.png               # Gráfico comparativo gerado automaticamente
└── README.md                         # Este arquivo
```

---

## ⚙️ Requisitos

| Dependência | Versão recomendada | Observação |
|---|---|---|
| Python | ≥ 3.10 | |
| PyTorch | ≥ 2.1 | Com suporte CUDA |
| Transformers | ≥ 4.38 | |
| BitsAndBytes | ≥ 0.41 | Quantização 4-bit |
| Flash-Attn | ≥ 2.4 | Requer GPU Ampere+ (A100, RTX 3090+) |
| Accelerate | ≥ 0.25 | |

**Instalar:**
```bash
pip install transformers bitsandbytes accelerate torch
pip install flash-attn --no-build-isolation
```

---

## 📊 Métricas de Benchmark

> Os valores abaixo são resultados de referência esperados em uma GPU NVIDIA A100 40GB.  
> Substitua pelos seus valores reais após executar o notebook.

| Métrica | Passo 1 (Carregamento) | Passo 3 (Baseline) | Passo 4 (Otimizado) |
|---|---|---|---|
| **VRAM utilizada (MB)** | ~680 MB | 1.235 MB (pico) | 1.684 MB (pico) |
| **Tempo de geração (100 tokens)** | — | 46.08 s | 6.83 s |
| **Speedup** | — | 1× (referência) | **6.75×** |

> 📌 Resultados obtidos no Google Colab com GPU NVIDIA T4 (16GB VRAM).  
> O `flash-attn` não compilou na T4 (limitação de hardware), sendo usado fallback automático para atenção padrão. O KV Cache sozinho já garantiu speedup de **6.75×**.  
> O aumento no pico de VRAM no modo otimizado é esperado: o KV Cache troca memória por velocidade, armazenando os tensores K e V para evitar recomputação. Com GPU A100 + FlashAttention-2 real, o pico de VRAM também seria reduzido.

---

## 📝 Passo 5 — Análise Arquitetural

### Parte A: Como QLoRA + KV Cache + FlashAttention salvaram o pipeline

O colapso de memória observado no cenário original da HealthTech tem origem em três gargalos sobrepostos: o custo estático dos parâmetros do modelo, o custo dinâmico do mecanismo de atenção durante o *prefill* (processamento do contexto) e o custo crescente do *decode* (geração token a token). A solução adotada neste laboratório ataca cada gargalo de forma cirúrgica e complementar.

A **quantização QLoRA em 4-bits** reduz o custo estático dos pesos: um modelo TinyLlama de 1,1 bilhão de parâmetros que ocuparia aproximadamente 2,2 GB em Float16 passa a ocupar menos de 700 MB em NF4, liberando a maior parte da VRAM logo no carregamento. O **KV Cache** elimina o custo crescente do decode — sem ele, para gerar o token na posição *t*, o modelo precisa recalcular as matrizes de Queries, Keys e Values para todos os *t − 1* tokens anteriores, totalizando complexidade O(n²) em tempo de processamento por novo token gerado. Com o cache ativado, os tensores K e V já calculados para o contexto são armazenados e reutilizados, fazendo o custo por novo token cair para O(1) em número de operações de atenção. Por fim, o **FlashAttention-2** resolve o gargalo do *prefill*: o algoritmo *tiling* reescreve o cálculo da atenção de forma que os blocos de Q, K e V sejam processados diretamente na SRAM ultrarrápida da GPU, evitando a movimentação massiva de dados para a HBM (memória de banda larga), que é o verdadeiro causador do pico de VRAM durante o processamento do contexto de 30.000 tokens. A combinação das três técnicas transforma um pipeline que travaria por OOM em uma arquitetura viável de produção.

### Parte B: Por que FlashAttention ainda falharia com 2 milhões de tokens

Embora o FlashAttention-2 reduza o acesso à memória HBM de O(n²) para O(n) em operações de leitura/escrita, ele não elimina a necessidade de armazenar os tensores de saída da atenção nem o KV Cache do contexto processado. Para uma sequência de 2 milhões de tokens, o KV Cache em Float16 de um modelo médio com 32 camadas e dimensão de chave de 128 exigiria aproximadamente 2.000.000 × 32 × 2 × 128 × 2 bytes ≈ **32 GB de VRAM** apenas para o cache — sem contar o modelo em si, os gradientes ou os tensores de ativação intermediários. Nenhuma GPU de data center disponível comercialmente em 2024 consegue acomodar essa demanda em uma única instância. Este limite fundamental revela por que a indústria passou a investir em arquiteturas alternativas ao Transformer: os **State Space Models (SSMs)**, em especial a arquitetura **Mamba**, reformulam o processamento de sequências como uma equação de estado recorrente discreta que mantém um estado latente de dimensão fixa independente do comprimento da sequência. Isso reduz a complexidade de memória de O(n) para **O(1)** em relação ao contexto — o modelo processa 2 milhões de tokens com o mesmo consumo de memória que usaria para processar 2.000 tokens, tornando viável o processamento de documentos de escala clínica, genômica ou jurídica que hoje são intratáveis com Transformers puros, mesmo otimizados.

---

## 🚀 Como Executar

1. Clone o repositório e abra o notebook no Google Colab ou Jupyter com GPU:
   ```bash
   git clone <seu-repositório>
   cd lab10-pipeline-definitivo
   jupyter notebook lab10_pipeline_definitivo.ipynb
   ```

2. No Google Colab: `Runtime > Change runtime type > T4 GPU`

3. Execute todas as células em ordem. Os resultados e gráficos serão gerados automaticamente.

---

## 🏷️ Versionamento

- Release de entrega: **v1.0**
- Tag: `git tag -a v1.0 -m "Entrega Lab 10" && git push origin v1.0`

---

*Instituto de Ensino Superior iCEV — Disciplina de IA Avançada*
