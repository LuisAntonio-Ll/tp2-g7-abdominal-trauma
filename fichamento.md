# Fichamento — TP2 (G7, RSNA 2023 Abdominal Trauma Detection)

São as 20 referências do artigo *"Transferência de Aprendizado, Aumento de Dados e Interpretabilidade na Detecção de
Trauma Abdominal em TC (RSNA 2023)"*, com a mesma numeração. Para cada uma: do que trata, onde entra no trabalho e como
se relaciona com os nossos resultados. O fichamento detalhado dos artigos do desafio usados no TP1 está no repositório do
TP1.

## Desenho experimental e dados

**[1] A. Menegola, M. Fornaciali, R. Pires, F. V. Bittencourt, S. Avila, E. Valle, "Knowledge transfer for melanoma
screening with deep learning," Proc. IEEE ISBI, 2017, pp. 297–300.**
- *Do que trata:* para melanoma, mede o efeito da origem da transferência, do ajuste fino e da profundidade da rede,
  isolando um fator por vez.
- *Uso no TP2:* é o modelo do desenho experimental (Introdução; Fatores e controles). Seguimos a mesma ideia de mudar
  um fator por vez sob o mesmo protocolo e orçamento.
- *Relação com os resultados:* acrescentamos 3 sementes, IC95% por bootstrap e testes pareados com Holm. Com isso, várias
  diferenças que pareceriam reais numa única execução aparecem como não significativas.

**[2] J. D. Rudie et al., "The RSNA Abdominal Traumatic Injury CT (RATIC) dataset," Radiology: Artificial Intelligence,
vol. 6, no. 6, e240101, 2024.**
- *Do que trata:* descreve o conjunto RATIC (TC de trauma de vários centros), a anotação e os graus de lesão.
- *Uso no TP2:* origem dos dados e definição dos 5 alvos e das 13 saídas (Introdução; Dados e Métodos).

**[3] S. Hermans et al., "RSNA 2023 Abdominal Trauma AI Challenge: Review and outcomes," Radiology: Artificial
Intelligence, vol. 7, no. 1, e240334, 2025.**
- *Do que trata:* resultados do desafio, métrica oficial (log-loss ponderada) e estratégias das melhores soluções
  (2,5D/3D, segmentação de órgãos).
- *Uso no TP2:* métrica da submissão ao Kaggle e base dos trabalhos futuros da Conclusão (2,5D/3D, segmentação).

## Arquiteturas e pré-treinos

**[4] K. He, X. Zhang, S. Ren, J. Sun, "Deep residual learning for image recognition," Proc. CVPR, 2016.**
- *Do que trata:* redes residuais (ResNet).
- *Uso no TP2:* ResNet50 supervisionada no ImageNet (23,5 M de parâmetros), a CNN de referência, como extrator
  congelado e com ajuste fino.
- *Relação com os resultados:* congelada, teve AUC de 0,656. Ajustada, a melhor receita (gradual) teve 0,643, sem
  diferença significativa.

**[5] A. Dosovitskiy et al., "An image is worth 16x16 words: Transformers for image recognition at scale," Proc. ICLR,
2021.**
- *Do que trata:* o Vision Transformer (ViT).
- *Uso no TP2:* base da família ViT comparada com a CNN (P3).

**[6] M. Oquab et al., "DINOv2: Learning robust visual features without supervision," Trans. Mach. Learn. Res., 2024.**
- *Do que trata:* pré-treino autossupervisionado de ViTs em grande escala.
- *Uso no TP2:* DINOv2 ViT-S/14 (21,6 M de parâmetros, com embeddings de posição interpolados), representando o
  pré-treino autossupervisionado.
- *Relação com os resultados:* congelado, teve a maior AUC de validação (0,701) e de teste (0,670). Ajustado (0,648),
  não diferiu da ResNet (+0,004; p_Holm = 0,776).

**[7] X. Mei et al., "RadImageNet: An open radiologic deep learning research dataset for effective transfer learning,"
Radiology: Artificial Intelligence, vol. 4, no. 5, e210315, 2022.**
- *Do que trata:* pré-treino em imagens radiológicas (TC, RM, US) de uma única instituição.
- *Uso no TP2:* RadImageNet-ResNet50 (P4). O artigo também nos permite declarar que não há vazamento: os exames são de
  uma única instituição e anteriores ao RSNA 2023.
- *Relação com os resultados:* é o único pré-treino que ganhou com ajuste fino (+0,058; IC [0,009; 0,109]; p_Holm =
  0,054). Foi o modelo final (teste 0,668; Kaggle 0,667). Sobre o ResNet ImageNet, mostrou tendência favorável, mas não
  significativa (+0,025; p_Holm = 0,456).

**[8] M. Raghu, C. Zhang, J. Kleinberg, S. Bengio, "Transfusion: Understanding transfer learning for medical imaging,"
Proc. NeurIPS, 2019.**
- *Do que trata:* questiona o ganho da transferência de ImageNet em imagens médicas.
- *Uso no TP2:* trabalhos relacionados. Motiva P2 e P4.
- *Relação com os resultados:* é coerente com o que encontramos. Um pré-treino geral congelado já é tão bom quanto
  ajustado, e o pré-treino médico não foi significativamente melhor.

## Ajuste fino e otimização

**[9] J. Howard, S. Ruder, "Universal language model fine-tuning for text classification," Proc. ACL, 2018.**
- *Do que trata:* ULMFiT, com descongelamento gradual das camadas.
- *Uso no TP2:* receita "cosseno + descongelamento gradual" (treina primeiro a cabeça e libera um grupo de camadas por
  parte, do topo para a base).
- *Relação com os resultados:* teve a maior AUC de validação (0,674) e o menor desvio entre sementes (0,003), mas sem
  diferença significativa entre receitas (p_Holm ≥ 0,81).

**[10] I. Loshchilov, F. Hutter, "SGDR: Stochastic gradient descent with warm restarts," Proc. ICLR, 2017.**
- *Do que trata:* decaimento cosseno da taxa de aprendizado.
- *Uso no TP2:* receita "warmup linear + cosseno", que também é a base da receita gradual e da do DINOv2.

**[11] I. Loshchilov, F. Hutter, "Decoupled weight decay regularization," Proc. ICLR, 2019.**
- *Do que trata:* o otimizador AdamW.
- *Uso no TP2:* otimizador de todos os treinos.

**[12] A. Kumar, A. Raghunathan, R. Jones, T. Ma, P. Liang, "Fine-tuning can distort pretrained features and
underperform out-of-distribution," Proc. ICLR, 2022.**
- *Do que trata:* mostra que o ajuste fino completo pode distorcer as features pré-treinadas, e propõe o LP-FT.
- *Uso no TP2:* contexto para P2 e limitação declarada (o LP-FT não foi avaliado).
- *Relação com os resultados:* é consistente com o ajuste fino não superar o extrator congelado na ResNet (−0,014) nem no
  DINOv2 (−0,024).

## Explicabilidade e atalhos

**[13] R. R. Selvaraju et al., "Grad-CAM: Visual explanations from deep networks via gradient-based localization," Proc.
ICCV, 2017.**
- *Do que trata:* mapas de relevância baseados em gradientes.
- *Uso no TP2:* Grad-CAM na CNN e no ViT (no penúltimo bloco), na Fig. 1 (P6).
- *Relação com os resultados:* o enriquecimento dentro do órgão ficou perto do acaso (ResNet FT 1,13 / 0,89 / 0,97 em
  rim, fígado e baço; DINOv2 FT ≤ 1,08).

**[14] M. D. Zeiler, R. Fergus, "Visualizing and understanding convolutional networks," Proc. ECCV, 2014.**
- *Do que trata:* visualização de CNNs e sensibilidade à oclusão.
- *Uso no TP2:* explicabilidade por oclusão (janela 32 × 32, passo 16), na Fig. 1.
- *Relação com os resultados:* só a oclusão da ResNet no baço ficou acima do prior (1,51), e pesos aleatórios já dão
  1,21. Grad-CAM e oclusão discordaram no baço (−0,54; p_Holm = 0,006).

**[15] J. Adebayo et al., "Sanity checks for saliency maps," Proc. NeurIPS, 2018.**
- *Do que trata:* propõe testes para ver se um mapa de saliência depende de fato do modelo.
- *Uso no TP2:* teste de sanidade por randomização de pesos.
- *Relação com os resultados:* passou (Spearman entre o mapa original e o randomizado de −0,05 a 0,17). Ou seja, os mapas
  dependem do modelo, mesmo sem localizar o órgão.

**[16] A. J. DeGrave, J. D. Janizek, S.-I. Lee, "AI for radiographic COVID-19 detection selects shortcuts over signal,"
Nature Machine Intelligence, vol. 3, pp. 610–619, 2021.**
- *Do que trata:* modelos médicos que aprendem atalhos em vez do achado clínico.
- *Uso no TP2:* trabalhos relacionados e motivação dos testes de atalho (remoção de fundo e ablação de janelas).
- *Relação com os resultados:* encontramos indícios de atalhos. A correlação entre o mapa original e o sem fundo foi de
  0,49 (ResNet) e 0,31 (DINOv2), e o DINOv2 depende da janela larga.

**[17] J. R. Zech et al., "Variable generalization performance of a deep learning model to detect pneumonia in chest
radiographs: A cross-sectional study," PLOS Medicine, vol. 15, no. 11, e1002683, 2018.**
- *Do que trata:* generalização ruim entre hospitais e uso de sinais não clínicos.
- *Uso no TP2:* trabalhos relacionados, sobre atalhos.
- *Relação com os resultados:* apoia a leitura do "sinal global de gravidade": a correlação entre os escores dos órgãos é
  0,37, contra 0,10 entre os rótulos.

## Calibração e estatística

**[18] C. Guo, G. Pleiss, Y. Sun, K. Q. Weinberger, "On calibration of modern neural networks," Proc. ICML, 2017.**
- *Do que trata:* redes modernas são mal calibradas, e o artigo propõe o *temperature scaling*.
- *Uso no TP2:* calibração por temperatura e viés por órgão, ajustada na validação, para a submissão ao Kaggle.
- *Relação com os resultados:*
  - No modelo final, a log-loss no teste interno caiu de 0,6725 para 0,590.
  - No TP1, caiu de 0,995 para 0,615, sem ganho de AUC. Isso mostra que a log-loss premia a aproximação da prevalência, e
    não a separação entre classes.

**[19] S. Holm, "A simple sequentially rejective multiple test procedure," Scand. J. Statist., vol. 6, no. 2, pp. 65–70,
1979.**
- *Do que trata:* correção para comparações múltiplas.
- *Uso no TP2:* correção dentro de cada família de testes (F1 a F5, Tabela II).
- *Relação com os resultados:* após Holm, só a família F5 (versus TP1) é significativa.

**[20] B. Efron, R. J. Tibshirani, An Introduction to the Bootstrap. Chapman & Hall, 1993.**
- *Do que trata:* reamostragem bootstrap para intervalos de confiança.
- *Uso no TP2:* IC95% por bootstrap de pacientes (B = 1.000) e testes pareados por bootstrap (Tabelas I e II).
