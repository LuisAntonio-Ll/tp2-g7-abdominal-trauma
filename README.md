# TP2 — Transferência de Aprendizado, Aumento de Dados e Explicabilidade (G7)

**Disciplina:** Tópicos Especiais em Sistemas de Informação
**Professor:** Décio Gonçalves de Aguiar Neto
**Grupo G7:** Luis Antônio Pereira Rabelo · Francisco Ruan da Silva Queiroz · Carlos Daniel da Silva Ribeiro · Maria Isabelle da Silva Queiros
**Desafio RSNA atribuído:** [2023 — Abdominal Trauma Detection](https://www.kaggle.com/competitions/rsna-2023-abdominal-trauma-detection)
**Continuação de:** TP1 (baseline clássico) — repositório `tp1-g7-abdominal-trauma`

## Objetivo

Avaliar, sob protocolo controlado, se modelos pré-treinados superam o pipeline clássico do TP1 na detecção
de lesões traumáticas abdominais em TC, isolando um fator por vez (no espírito de Menegola et al., 2017):

- **Pré-treino / arquitetura:** ResNet50 supervisionada (ImageNet) · ViT-S/14 DINOv2 (autossupervisionado) · RadImageNet-ResNet50 (imagens médicas)
- **Regime:** extrator congelado + classificador linear × ajuste fino completo
- **Receita de ajuste fino:** LR constante × aquecimento + cosseno × cosseno + descongelamento gradual
- **Aumento de dados:** política principal × nenhuma × alternativa
- **Explicabilidade:** Grad-CAM e oclusão, teste de sanidade por randomização, métrica quantitativa com as segmentações e testes de atalho

## Resultados principais

**Teste oficial do Kaggle** (submissão tardia; log-loss ponderada oficial, menor = melhor; prints em `Outputs/prints_kaggle/`):

| Modelo | Private | Public |
|---|---|---|
| RadImageNet-ResNet50 FT cosseno + gradual (ensemble 3 sementes, calibrado na validação) | **0,66673** | **0,69396** |
| TP1 clássico, 5 cortes (ensemble 3 sementes, mesma calibração) | 0,68526 | 0,69544 |
| Baseline trivial (prevalência do treino) | 0,98646 | 1,02020 |

**Teste interno** (473 pacientes; AUC média dos 5 órgãos; média ± dp de 3 sementes; IC95 por bootstrap de pacientes):
tabela completa em `Outputs/Parte 6 reprodutibilidade/` (`tabela_principal_artigo.csv`) e testes pareados com Holm em
`testes_pareados.csv`, na mesma pasta. Destaques: modelo final 0,668 ± 0,005 [0,634; 0,706];
TP1 0,502–0,542; todos os modelos profundos superam o TP1 (+0,15 a +0,17, p_Holm < 0,001).

## Estrutura do repositório

```
.
├── README.md
├── requirements.txt
├── formulacao_problema.md        # perguntas de pesquisa, fatores, protocolo
├── fichamento.md                 # referências do TP2 e o que cada uma sustenta
├── CONTRIBUICAO.md               # tabela de contribuição (Anexo A) — preencher e assinar
├── Notebooks/
│   ├── 01_baselines_e_congelados.ipynb                     # trivial, TP1 (todos os cortes), ResNet50 e DINOv2 congelados
│   ├── 02_tp1_retreinado.ipynb                             # TP1 clássico retreinado (5 cortes e todos os cortes), 3 sementes
│   ├── 03_radimagenet_congelado.ipynb                      # RadImageNet congelado
│   ├── 04a_resnet_ft_constante_semente0.ipynb              # ajuste fino, LR constante (semente 0)
│   ├── 04b_resnet_ft_constante_sementes1e2.ipynb           # idem, sementes 1 e 2
│   ├── 05_resnet_ft_cosseno.ipynb
│   ├── 06_resnet_ft_cosseno_gradual.ipynb                  # receita escolhida na validação
│   ├── 07a_aumento_nenhum.ipynb                            # ablação de aumento
│   ├── 07b_aumento_alternativo.ipynb                       # ablação de aumento
│   ├── 08_dinov2_ft_cosseno_llrd.ipynb
│   ├── 09_radimagenet_ft_cosseno_gradual_MODELO_FINAL.ipynb
│   ├── 10a_xai_v5_congelado.ipynb                          # XAI: ResNet50 congelado (+ DINOv2 amostra reduzida)
│   ├── 10b_xai_v6_modelos_completos.ipynb                  # XAI: ResNet FT gradual e DINOv2 FT (todos os dados)
│   ├── 11_reprodutibilidade_tabelas_testes_figuras.ipynb   # regenera TODAS as tabelas, testes e figuras (CPU, ~25 min)
│   ├── 12_regeneracao_pesos_e_submissao_kaggle.ipynb       # regenera a partir dos PESOS + calibração + submissão
│   ├── 13_submissao_kaggle_tp1.ipynb
│   ├── 14_submissao_kaggle_trivial.ipynb
│   └── anteriores/                                         # versões preliminares (amostra reduzida de cortes) — suplementar
├── Outputs/                  # uma pasta por notebook do Kaggle, com o nome dele (só arquivos leves; pesos por link)
│   ├── Parte 1 – congelamento (baselines e congelados)/
│   ├── Parte 2b – TP1 retreinado/
│   ├── Parte 3c/ · 3C – Sementes 1 e 2/ · 3a – completo/ · 3b completo gradual/
│   ├── 3b aumento none completo/ · 3b aumento alt completo/ · 3a dino completo/ · 4 RADNET fine tunning/
│   ├── Parte 4 frozen/
│   ├── Parte 5 (XAI v3v5)/ · Parte 5 – xai modelos completos v6/
│   ├── Parte 6 reprodutibilidade/   # TODAS as tabelas, testes pareados, estratificada, erro e figuras do artigo
│   ├── Parte 7 submissão kaggle/    # verificação dos pesos, calibração, submission.csv do modelo final
│   ├── 8 – submissão tp1/ · baseline trivial/
│   ├── Parte 2 – fine tuning/ · Parte 3a – ablações/ · Parte 3a – ablações dino/ · Parte 3b – aumento final/ · Parte 4 ft/   # preliminares (suplementar)
│   └── prints_kaggle/               # print das submissões tardias (Private/Public Score)
└── .gitignore                       # bloqueia pesos (*.pt) e predições (*.npz) — ficam no Kaggle
```

**Correspondência entre notebooks do repositório e pastas de `Outputs/` (nome do notebook no Kaggle):**

| Notebook (repositório) | Pasta em `Outputs/` |
|---|---|
| 01 | Parte 1 – congelamento (baselines e congelados) |
| 02 | Parte 2b – TP1 retreinado |
| 03 | Parte 4 frozen |
| 04a / 04b | Parte 3c / 3C – Sementes 1 e 2 |
| 05 | 3a – completo |
| 06 | 3b completo gradual |
| 07a / 07b | 3b aumento none completo / 3b aumento alt completo |
| 08 | 3a dino completo |
| 09 | 4 RADNET fine tunning |
| 10a / 10b | Parte 5 (XAI v3v5) / Parte 5 – xai modelos completos v6 |
| 11 | Parte 6 reprodutibilidade |
| 12 / 13 / 14 | Parte 7 submissão kaggle / 8 – submissão tp1 / baseline trivial |
| `anteriores/` | Parte 2 – fine tuning, Parte 3a – ablações, Parte 3a – ablações dino, Parte 3b – aumento final, Parte 4 ft |

## Dados

Os dados **não estão neste repositório** (política do Kaggle e do enunciado).

- Fonte: [RSNA 2023 Abdominal Trauma Detection — Kaggle](https://www.kaggle.com/competitions/rsna-2023-abdominal-trauma-detection) (é preciso aceitar os termos da competição).
- Usamos **todo** o conjunto oficial rotulado: 3.147 pacientes de `train_2024.csv`, todas as séries e todos os cortes
  (1.500.653 cortes; nenhum arquivo ilegível). Obs.: o artigo do conjunto (RATIC) descreve 4.274 exames no total,
  incluindo o teste oculto; os rótulos públicos cobrem 3.147 pacientes.
- Partição por paciente, estratificada por `any_injury`, `SEED = 42`: treino 2.202 / validação 472 / teste interno 473
  (`split_full.csv`, em `Outputs/Parte 6 reprodutibilidade/`). Todo notebook recalcula a partição e confere as contagens.

## Pesos treinados (por link)

Os checkpoints ficam na aba **Output** de cada notebook do Kaggle (pasta `ckpt/`, arquivos `<config>__s{0,1,2}.pt`);
as predições por paciente ficam em `preds/<config>__s{0,1,2}.npz`. Os notebooks são públicos.

| Modelo (config) | Notebook no Kaggle (aba Output) | Conta Kaggle |
|---|---|---|
| RadImageNet FT cosseno + gradual — **modelo final** (`radimagenet__ft_cosine_gradual_full`) | https://www.kaggle.com/code/mariaisabellee/4-radnet-fine-tunning | mariaisabellee |
| ResNet50 FT cosseno + gradual (`resnet50__ft_cosine_gradual_full`) | https://www.kaggle.com/code/mariaisabellee/3b-completo-gradual | mariaisabellee |
| ResNet50 FT cosseno (`resnet50__ft_cosine_full`) | https://www.kaggle.com/code/mariaisabellee/3a-completo | mariaisabellee |
| ResNet50 FT sem aumento (`resnet50__ft_cosine_gradual_full_aug-none`) | https://www.kaggle.com/code/mariaisabellee/3b-aumento-none-completo | mariaisabellee |
| ResNet50 FT aumento alternativo (`resnet50__ft_cosine_gradual_full_aug-alt`) | https://www.kaggle.com/code/luisll00p/3b-aumento-alt-completo | luisll00p |
| DINOv2-S FT cosseno + LLRD (`dinov2s__ft_cosine_llrd_full`) | https://www.kaggle.com/code/mariaisabellee/3a-dino-completo | mariaisabellee |
| ResNet50 FT LR constante, semente 0 (`resnet50__ft_const_full`) | https://www.kaggle.com/code/luisll00p/parte-3c-tp2-abdominal-trauma | luisll00p |
| ResNet50 FT LR constante, sementes 1 e 2 | https://www.kaggle.com/code/mariaisabellee/3c-sementes-1-e-2 | mariaisabellee |
| ResNet50 e DINOv2-S congelados, trivial, TP1 | https://www.kaggle.com/code/luisll00p/parte-1-tp2-abdominal-trauma-congelamento | luisll00p |
| RadImageNet congelado | https://www.kaggle.com/code/luisll00p/parte-4-frozen-tp-2-abdominal-trauma | luisll00p |
| TP1 retreinado (5 cortes / todos os cortes) | https://www.kaggle.com/code/luisll00p/parte-2b-tp2-abdominal-trauma-tp1-retreinado | luisll00p |
| XAI v5 / v6 | v5: https://www.kaggle.com/code/luisll00p/parte-5-tp2-abdominal-trauma · v6: https://www.kaggle.com/code/luisll00p/parte-5-xai-modelos-completos-v6 | luisll00p |
| Reprodutibilidade (notebook 11) | https://www.kaggle.com/code/luisll00p/parte-6-reprodutibilidade | luisll00p |
| Submissão do modelo final (12) | https://www.kaggle.com/code/luisll00p/parte-7-submiss-o-kaggle | luisll00p |
| Submissão do TP1 (13) | https://www.kaggle.com/code/luisll00p/8-submiss-o-tp1 | luisll00p |
| Submissão do trivial (14) | https://www.kaggle.com/code/luisll00p/baseline-trivial | luisll00p |
| Preliminares com amostra reduzida (`Notebooks/anteriores/`, suplementar) | ajuste fino: https://www.kaggle.com/code/luisll00p/parte-2-tp2-abdominal-trauma-fine-tunning · ablações ResNet: https://www.kaggle.com/code/luisll00p/parte-3a-tp2-abdominal-trauma-abla-es · ablações DINOv2: https://www.kaggle.com/code/luisll00p/parte-3a-tp2-abdominal-trauma-abla-es-dino · aumento: https://www.kaggle.com/code/luisll00p/parte-3b-tp2-abdominal-trauma-aumento-final · RadImageNet FT: https://www.kaggle.com/code/luisll00p/parte-4-ft-tp-2-abdominal-trauma | luisll00p |

> **Aviso sobre os cabeçalhos dos notebooks no Kaggle.** Os notebooks de passada completa (04a, 04b, 05, 06, 07a, 07b,
> 08 e 09) são cópias do **mesmo código configurável**; muda só a célula de configuração (`CONFIG` e `SEEDS`). Por isso,
> nas versões **executadas no Kaggle** (links acima), a primeira célula de texto de vários deles ficou com o mesmo título
> genérico ("TP2 G7 - Notebook 3c CONFIGURAVEL ..."), que não corresponde à etapa. O que identifica o experimento de cada
> notebook é o valor de `CONFIG` (por exemplo, `CONFIG = "resnet50__ft_cosine_gradual_full_aug-alt"`), que aparece no
> log e no nome dos arquivos de saída (`ckpt/<CONFIG>__s0.pt`, `tabela_<CONFIG>_s0-1-2.csv`). Nos `.ipynb` deste
> repositório o título já foi corrigido; o código é idêntico ao executado.

| Notebook (repositório) | `CONFIG` |
|---|---|
| 04a / 04b | `resnet50__ft_const_full` |
| 05 | `resnet50__ft_cosine_full` |
| 06 | `resnet50__ft_cosine_gradual_full` |
| 07a | `resnet50__ft_cosine_gradual_full_aug-none` |
| 07b | `resnet50__ft_cosine_gradual_full_aug-alt` |
| 08 | `dinov2s__ft_cosine_llrd_full` |
| 09 | `radimagenet__ft_cosine_gradual_full` |

## Como rodar (Kaggle)

Todos os notebooks rodam no Kaggle com a competição `rsna-2023-abdominal-trauma-detection` como input
(`/kaggle/input/competitions/rsna-2023-abdominal-trauma-detection`). Para usar um `.ipynb` deste repositório:
**Create → New Notebook → File → Import Notebook**, adicione a competição em **Add Input** e siga a primeira célula.

1. **Treinos (01–09)** — GPU T4. Cada notebook de treino tem `DEBUG = True` no topo: rode assim primeiro
   (poucos minutos, confere o pipeline) e depois `DEBUG = False` + **Save Version**. Cada notebook de 3 sementes
   leva ≈ 6,5–7,5 h na T4 (treino ≈ 2–2,4 h por semente + inferência ≈ 45–55 min). Internet ligada (pesos do
   `timm` / Hugging Face). O 01 usa a saída do notebook do marco 25/11 só para ler o `split_full.csv`.
2. **XAI (10a, 10b)** — GPU T4; inputs: competição + os notebooks de treino cujos checkpoints são explicados.
3. **Reprodutibilidade (11)** — **CPU**, ≈ 25 min. Inputs: competição + todos os notebooks de treino e de XAI.
   Regenera, **sem retreinar**, todas as tabelas, testes pareados, análises e figuras do artigo a partir das
   predições salvas (`Outputs/Parte 6 reprodutibilidade/`). Notebooks não anexados são avisados e ficam de fora.
4. **Pesos → predições e submissão (12)** — GPU T4, **Internet OFF**; inputs: competição + notebook do modelo final.
   Recalcula do zero, a partir dos pesos, as predições do teste interno e confere com as salvas
   (resultado: AUC idêntica nas 3 sementes, diferença máxima de probabilidade ≈ 1e-7), calibra na validação e gera
   `submission.csv`. Para submeter: versão salva → Output → **Submit to Competition**.
5. **Baselines no Kaggle (13, 14)** — CPU, Internet OFF, input só a competição.

## Protocolo e reprodutibilidade

- Sementes: partição `SEED = 42`; cada configuração com sementes 0, 1 e 2 (média ± desvio).
- Orçamento: reduziu-se o número de épocas, **nunca os dados** — uma passada completa pelos 1.051.889 cortes de
  treino (8 partes), parte escolhida numa subamostra fixa da validação; mesmo orçamento em todas as configurações.
- Seleção (época, receita, modelo final, limiar, calibração) **apenas na validação**; teste interno só para relatar.
- IC95 por bootstrap de pacientes (B = 1.000); comparações por bootstrap pareado com correção de Holm por família.
- Os notebooks em `Notebooks/anteriores/` usaram amostra reduzida de cortes (8 cortes/paciente/época); ficam como
  experimentos preliminares e **não** são usados como resultado no artigo.
- Custo: GPU NVIDIA T4 (Kaggle). ResNet50 23,5 M parâmetros; DINOv2-S 21,6 M.

## Uso de IA generativa

Declarado conforme o enunciado: o grupo utilizou IA generativa (Claude, Anthropic) para apoio na escrita e revisão
do código dos notebooks, no planejamento estatístico e na organização do material do artigo. Todos os resultados
foram executados pelo grupo no Kaggle, e o conteúdo foi revisado e validado pelo grupo.
