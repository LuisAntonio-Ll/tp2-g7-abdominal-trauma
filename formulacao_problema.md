# Formulação do problema — TP2 (G7, RSNA 2023 Abdominal Trauma Detection)

Este documento acompanha o artigo *"Transferência de Aprendizado, Aumento de Dados e Interpretabilidade na Detecção de
Trauma Abdominal em TC (RSNA 2023)"*. A numeração das referências é a mesma do artigo.

## Tarefa

**Entrada:** todas as séries de TC abdominal/pélvica (DICOM) de um paciente adulto, do conjunto RATIC do desafio RSNA
2023 [2], [3]. Cada corte axial é convertido para HU (*slope* e *intercept*) e representado por três janelas como canais:
abdome (40, 400), fígado (80, 200) e larga (−600, 1500). Em seguida é redimensionado para 224 × 224 e normalizado com a
estatística do ImageNet.

**Saída:** por paciente, 5 alvos (13 probabilidades):
- `bowel` e `extravasation`: saudável ou lesão;
- `kidney`, `liver` e `spleen`: saudável, baixo grau ou alto grau.

A anotação segue o RATIC [2]. Na submissão ao Kaggle, essas 13 colunas por paciente são avaliadas pela log-loss
ponderada oficial da competição [3] (menor é melhor).

**Unidade de amostra e agregação:** estratégia 2D, com um corte por vez. A predição do paciente é a média dos logits de
todos os cortes de todas as suas séries. A cabeça linear tem 13 saídas, com uma softmax por órgão.

## Dados e partição

- Foi usado o conjunto oficial completo: **3.147 pacientes rotulados, 4.711 séries e 1.500.653 cortes**, sem arquivos
  ilegíveis.
- A divisão é **por paciente**, estratificada por `any_injury` (semente 42), e nenhum corte do mesmo paciente aparece em
  dois conjuntos:

| Conjunto | Pacientes | Cortes |
|---|---|---|
| Treino | 2.202 | 1.051.889 |
| Validação | 472 | 222.283 |
| Teste interno | 473 | 226.481 |

- O teste oficial não tem rótulos públicos. Por isso, o **resultado oficial é a submissão tardia no Kaggle** (pontuação
  privada, com comprovante no repositório), e as comparações controladas usam o teste interno.

## Perguntas de pesquisa

1. **P1:** Modelos pré-treinados adaptados à tarefa superam o melhor pipeline clássico do TP1?
2. **P2:** O ajuste fino é necessário, ou um extrator congelado com classificador linear basta (CNN supervisionada e ViT
   DINOv2)?
3. **P3:** Os pré-treinos supervisionado (ImageNet) e autossupervisionado (DINOv2), e as famílias CNN e ViT, transferem
   de modo diferente?
4. **P4:** Um pré-treino em imagens médicas (RadImageNet) supera o pré-treino geral?
5. **P5:** Quanto pesam a estratégia de ajuste fino (constante, cosseno, descongelamento gradual) e o aumento de dados
   (principal, nenhum, alternativo)?
6. **P6:** As regiões que sustentam as predições são clinicamente plausíveis?

## Fatores e controles

O desenho isola um fator da transferência de aprendizado por vez, seguindo Menegola et al. [1], sob o mesmo protocolo e
o mesmo orçamento.

| Fator | Níveis | Mantido fixo |
|---|---|---|
| Pré-treino / arquitetura | ResNet50 ImageNet [4] · DINOv2 ViT-S/14 [5], [6] · RadImageNet-ResNet50 [7] | dados, partição, pré-processamento, orçamento |
| Regime | extrator congelado + classificador linear · ajuste fino completo | idem |
| Receita (ResNet50, LR 1e-4) | LR constante · *warmup* linear + decaimento cosseno [10] · cosseno + descongelamento gradual [9] | aumento principal |
| Aumento de dados | principal · nenhum · alternativo | receita escolhida na validação (gradual) |

Detalhes que fazem parte do desenho:
- **DINOv2:** usou cosseno com decaimento da LR por camada (fator 0,7; LR 2e-5), porque com LR constante não treinou em
  teste preliminar.
- **Escolha da receita do ResNet:** feita pela AUC de validação (gradual 0,674; constante 0,665; cosseno 0,658). A
  receita escolhida foi reutilizada nas ablações de aumento e no modelo médico.
- **LP-FT [12]:** não foi avaliada.
- **Aumento principal:** rotação ±10°, translação de 5%, escala 0,9–1,1 e brilho ±10%.
- **Aumento alternativo:** rotação ±15°, translação de 10%, escala 0,8–1,2, brilho ±20% e apagamento aleatório
  (p = 0,25; 2–10% da área).
- **Sem espelhamento horizontal**, porque trocaria fígado e baço, e **sem contraste forte**, que poderia apagar o
  extravasamento.
- **Desbalanceamento:** tratado pela entropia cruzada ponderada pelo inverso da frequência da classe, com AdamW [11] e
  precisão mista.
- **Orçamento:** reduziu-se o número de épocas, nunca os dados. Cada execução faz uma passada completa pelos 1.051.889
  cortes de treino, dividida em 8 partes, e a parte (época) é escolhida numa subamostra fixa da validação. O orçamento é
  igual em todas as configurações (GPU NVIDIA T4 do Kaggle).

## Avaliação

- **Oficial:** submissão tardia no Kaggle (teste oculto, log-loss ponderada da competição).
  - A submissão usa a média das 3 sementes (fator separado) e calibração por temperatura e viés por órgão [18], ajustada
    na validação.
  - Também foram submetidos ao Kaggle, com a mesma calibração, o baseline trivial (prevalência do treino) e o TP1.
- **Complementar (comparações controladas):** teste interno de 473 pacientes.
  - Métrica principal: AUC média dos 5 órgãos (um-contra-todos nos órgãos de 3 classes).
  - Métrica complementar: acurácia balanceada.
  - Sementes 0, 1 e 2, com média ± desvio, e IC95% por bootstrap de pacientes (B = 1.000) [20].
  - Comparações por bootstrap pareado, com correção de Holm [19] dentro de cada família: F1 receitas; F2 aumento;
    F3 pré-treino e arquitetura; F4 ajuste fino × congelado; F5 versus TP1.
  - As AUC são sem calibração.
- **Seleção:** época, hiperparâmetros, limiar, variante, modelo final e calibração foram escolhidos **apenas na
  validação**.
- **Baselines do TP1** (trivial e clássico): retreinados no mesmo treino e avaliados nos mesmos conjuntos, interno e
  Kaggle.
- **Explicabilidade:**
  - Métodos: Grad-CAM [13] (no ViT, no penúltimo bloco) e oclusão [14] (janela 32 × 32, passo 16).
  - Modelos: a melhor CNN ajustada, o melhor ViT ajustado e um modelo congelado (semente 0).
  - Escolha dos exemplos: VP, FP, FN e VN de maior confiança por órgão, por critério definido antes de ver os mapas.
  - Enriquecimento dentro do órgão em 52 pacientes com segmentação (1 = acaso).
  - Teste de sanidade por randomização de pesos [15].
  - Testes de atalhos [16], [17]: remoção do fundo e ablação de janelas.

## Respostas (resumo do artigo)

| Pergunta | Resposta |
|---|---|
| P1 | **Sim.** Os modelos pré-treinados superaram o TP1 em AUC (+0,154 a +0,168; p_Holm < 0,001). No Kaggle (privado), a log-loss do modelo final foi 0,667, contra 0,685 do TP1 calibrado e 0,986 do trivial. |
| P2 / P4 | O ajuste fino só ajudou o RadImageNet (+0,058; IC [0,009; 0,109]; p_Holm = 0,054; tendência). O modelo médico ajustado não diferiu do ResNet ImageNet (+0,025; p_Holm = 0,456). |
| P3 | Não foi detectada diferença entre DINOv2 e ResNet ajustados (+0,004; p_Holm = 0,776). |
| P5 | Não foi detectada diferença entre receitas (p_Holm ≥ 0,81). Sem aumento, o modelo memoriza e a AUC tende a cair (−0,033; p_Holm = 0,108). |
| P6 | Os mapas **não** localizaram os órgãos de forma robusta. Há indícios de atalhos e de um sinal global de gravidade: a correlação entre os escores dos órgãos é 0,37, contra 0,10 entre os rótulos. |

## Referências

[1] A. Menegola, M. Fornaciali, R. Pires, F. V. Bittencourt, S. Avila, E. Valle, "Knowledge transfer for melanoma screening with deep learning," in *Proc. IEEE ISBI*, 2017, pp. 297–300.
[2] J. D. Rudie et al., "The RSNA Abdominal Traumatic Injury CT (RATIC) dataset," *Radiology: Artificial Intelligence*, vol. 6, no. 6, e240101, 2024.
[3] S. Hermans et al., "RSNA 2023 Abdominal Trauma AI Challenge: Review and outcomes," *Radiology: Artificial Intelligence*, vol. 7, no. 1, e240334, 2025.
[4] K. He, X. Zhang, S. Ren, J. Sun, "Deep residual learning for image recognition," in *Proc. CVPR*, 2016.
[5] A. Dosovitskiy et al., "An image is worth 16x16 words: Transformers for image recognition at scale," in *Proc. ICLR*, 2021.
[6] M. Oquab et al., "DINOv2: Learning robust visual features without supervision," *Trans. Mach. Learn. Res.*, 2024.
[7] X. Mei et al., "RadImageNet: An open radiologic deep learning research dataset for effective transfer learning," *Radiology: Artificial Intelligence*, vol. 4, no. 5, e210315, 2022.
[9] J. Howard, S. Ruder, "Universal language model fine-tuning for text classification," in *Proc. ACL*, 2018.
[10] I. Loshchilov, F. Hutter, "SGDR: Stochastic gradient descent with warm restarts," in *Proc. ICLR*, 2017.
[11] I. Loshchilov, F. Hutter, "Decoupled weight decay regularization," in *Proc. ICLR*, 2019.
[12] A. Kumar, A. Raghunathan, R. Jones, T. Ma, P. Liang, "Fine-tuning can distort pretrained features and underperform out-of-distribution," in *Proc. ICLR*, 2022.
[13] R. R. Selvaraju et al., "Grad-CAM: Visual explanations from deep networks via gradient-based localization," in *Proc. ICCV*, 2017.
[14] M. D. Zeiler and R. Fergus, "Visualizing and understanding convolutional networks," in *Proc. ECCV*, 2014.
[15] J. Adebayo et al., "Sanity checks for saliency maps," in *Proc. NeurIPS*, 2018.
[16] A. J. DeGrave, J. D. Janizek, S.-I. Lee, "AI for radiographic COVID-19 detection selects shortcuts over signal," *Nature Machine Intelligence*, vol. 3, pp. 610–619, 2021.
[17] J. R. Zech et al., "Variable generalization performance of a deep learning model to detect pneumonia in chest radiographs: A cross-sectional study," *PLOS Medicine*, vol. 15, no. 11, e1002683, 2018.
[18] C. Guo, G. Pleiss, Y. Sun, K. Q. Weinberger, "On calibration of modern neural networks," in *Proc. ICML*, 2017.
[19] S. Holm, "A simple sequentially rejective multiple test procedure," *Scand. J. Statist.*, vol. 6, no. 2, pp. 65–70, 1979.
[20] B. Efron, R. J. Tibshirani, *An Introduction to the Bootstrap*. Chapman & Hall, 1993.

A referência [8] (Raghu et al.) é citada apenas nos trabalhos relacionados do artigo. A lista completa está em
`fichamento.md`.
