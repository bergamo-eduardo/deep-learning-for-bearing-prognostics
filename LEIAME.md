# Aplicação de Redes Neurais Convolucionais na Estimativa da Vida Útil Remanescente de Rolamentos de Esferas

Repositório oficial do código-fonte desenvolvido para o Trabalho de Conclusão de Curso (TCC) em **Bacharelado em Engenharia Mecânica** pelo **Instituto Federal de Educação, Ciência e Tecnologia de São Paulo (IFSP – Campus São Paulo)**.

- **Autor:** Eduardo Kanadani Bergamo
- **Orientador:** Prof. Dr. Pedro Fernando Poveda
- **Coorientador:** Prof. Dr. Mauro Machado de Oliveira
- **Ano:** 2026

---

## 1. Visão Geral

Este projeto implementa e avalia uma arquitetura híbrida de aprendizado profundo (**1D CNN-LSTM**) com fusão tardia de variáveis de processo para estimar a vida útil remanescente (*Remaining Useful Life* – RUL) de rolamentos de esferas submetidos a condições operacionais (*Operating Conditions* – OC) variáveis no tempo.

O pipeline opera diretamente sobre séries temporais de aceleração no domínio do tempo (dispensando extração manual de atributos espectrais), integra as variáveis mecânicas medidas na bancada após a camada recorrente e adota validação cruzada *Leave-One-Run-Out* (LORO) com isolamento estatístico entre as partições de treinamento e validação.

---

## 2. Conjunto de Dados Experimental

Os experimentos utilizam o conjunto de dados público de degradação *run-to-failure* disponibilizado por **Aimiyekagbon (2024)** (Universidade de Paderborn, Alemanha), disponível no [Zenodo](https://doi.org/10.5281/zenodo.10868257).

- **Componente ensaiado:** rolamento rígido de esferas **61806-2RS** (montado sem defeito prévio).
- **Regimes operacionais:** variação aleatória da velocidade de rotação (1500 rpm a 3600 rpm), pré-carga estática e carga dinâmica sobreposta com perfil senoidal a 2 Hz (`B01` a `B06`) ou ruído branco gaussiano limitado a 200 Hz (`B07` a `B17`).
- **Aquisição:** registros síncronos de 1,6 s com intervalo aproximado de 12 s; taxas nativas de vibração de **128 kHz** (`B01` a `B09`) e **64 kHz** (`B10` a `B17`).
- **Sensores utilizados na modelagem:**
  - Dois acelerômetros piezoelétricos horizontais PCB Piezotronics 603C01 (`accHorizRear_A` e `accHorizFrontal_C`, sensibilidade nominal de 100 mV/g).
  - Três variáveis de processo reais (não *setpoints*): velocidade média de rotação (`meanAbs_speed / rpm`), pré-carga estática média (`meanAbs_statLoad / N`) e pico de carga dinâmica (`peak_dynLoad / N`).
  - As medições térmicas dos termômetros Pt100 (`T1`, `T2` e temperatura ambiente) são mantidas apenas na base de análise exploratória (EDA), não compondo o vetor de entrada da rede neural, em alinhamento ao Cenário 3 de Javanmardi et al. (2024).
- **Partição de modelagem (14 ensaios, 9.082 ciclos pós-transição):**
  - **Incluídos (critério de falha documentado):** 10 ensaios encerrados pelo limiar vibratório de 6 g a 10 g (`B02`, `B04`, `B06`, `B09`, `B10`, `B11`, `B12`, `B13`, `B14` e `B17`) e 4 encerrados pelo limiar térmico de 110 °C (`B03`, `B07`, `B08` e `B15`).
  - **Excluídos:** `B01` (sem critério prévio de parada), `B05` (interrompido manualmente antes do desarme automático) e `B16` (sem registro de critério de parada na documentação oficial).

---

## 3. Pipeline de Pré-processamento (`src/preprocessing.py`)

O módulo `preprocessing.py` executa o condicionamento digital dos sinais e bifurca o fluxo conforme a finalidade analítica:

1. **Sincronização temporal:** leitura dos metadados (`*_operatingConditions.csv` e `*_meanTemperatures.csv`) via Pandas com `merge_asof(direction='backward')` e ordenação numérica dos arquivos `.mat` (`MXXXX`).
2. **Recorte pós-transição e alvo de RUL:** filtragem dos ciclos a partir dos índices de tempo de transição (`TRANSITION_TIMES`) reportados na Tabela 3 de Javanmardi et al. (2024), definindo a RUL normalizada pós-transição em $[0, 1]$ (serializada como `y_pct`) e a RUL física auxiliar em segundos (`y_s`).
3. **Condicionamento DSP:** conversão de tensão para aceleração (`10,0 g/V`), subamostragem digital com filtro passa-baixas FIR anti-aliasing (`scipy.signal.decimate(..., ftype='fir')`) e remoção do componente contínuo (`scipy.signal.detrend(..., type='constant')`).
4. **Rotas de saída:**
   - **Rota EDA (`preprocess_to_parquet_eda`):** decimação em cascata para **4 kHz** (fatores 8×4 para 128 kHz e 8×2 para 64 kHz) e consolidação *out-of-core* via Polars (`scan_parquet` / `sink_parquet`) em `eda_BXX_4kHz.parquet`.
   - **Rota CNN-LSTM (`preprocess_to_npz`):** uniformização em **32 kHz** (fator $q=4$ para 128 kHz e $q=2$ para 64 kHz), particionamento em janelas disjuntas de **4096 amostras (128 ms)** e agrupamento via `sliding_window_view` em sequências de **10 janelas consecutivas (1,28 s)**. Os dados são exportados de forma desacoplada em `tensor_chunk_XXXXX.npz` contendo `X_vib` `(N_seq, 10, 2, 4096)`, `X_op` `(N_seq, 3)`, `y_pct`, `y_s` (`float32`), `file_idx` (`int32`) e `op_feature_names`.
5. **Isolamento estatístico (`calcular_estatisticas_treino`):** cálculo incremental em precisão de 64 bits da média e do desvio padrão das três variáveis de processo exclusivamente sobre os 13 ensaios de treinamento de cada rodada LORO, gravado em `metadata_normalization.json` (`schema_version = 2`).

---

## 4. Arquitetura do Modelo (`src/model.py`)

A classe `BearingTensorDataset` realiza o carregamento sob demanda (*lazy-load*) dos arquivos `.npz` com cache por *worker*. Em tempo de execução, os canais de aceleração têm a média local subtraída e são escalonados pelo fator fixo de `10,0 g` (preservando a progressão de amplitude do desgaste), enquanto as três variáveis de processo recebem padronização Z-score global com $\epsilon = 10^{-8}$.

A rede neural `FusionDegradationModel` combina um extrator convolucional unidimensional, uma camada recorrente LSTM e fusão tardia das variáveis operacionais:

| Bloco | Camada / Operação | Parâmetros | Dimensão de Saída |
| :--- | :--- | :--- | :--- |
| **Entradas** | `X_vib`, `X_op` | — | `(B, 10, 2, 4096)`, `(B, 3)` |
| **Pré-CNN** | `Reshape` | Combinação de lote e sequência | `(B * 10, 2, 4096)` |
| **Extrator CNN 1D** | `Conv1d + BatchNorm1d + ReLU` | `in=2, out=32, kernel=3, padding=1` | `(B * 10, 32, 4096)` |
| **Extrator CNN 1D** | `MaxPool1d` | `kernel=2, stride=2` | `(B * 10, 32, 2048)` |
| **Extrator CNN 1D** | `Conv1d + BatchNorm1d + ReLU` | `in=32, out=64, kernel=3, padding=1` | `(B * 10, 64, 2048)` |
| **Extrator CNN 1D** | `AdaptiveAvgPool1d + Squeeze(-1)` | `output_size=1` | `(B * 10, 64)` |
| **Pré-LSTM** | `Reshape` | Reconstituição temporal | `(B, 10, 64)` |
| **Recorrente** | `LSTM` + fatiamento temporal ($h_{10}$) | `input_size=64, hidden_size=64, num_layers=1` | `(B, 64)` |
| **Fusão Tardia** | `torch.cat` | Concatenação de $h_{10}$ e $x_{\mathrm{op,norm}}$ | `(B, 67)` |
| **Regressor** | `Linear + ReLU + Dropout` | `67 -> 64`, `p=0.3` | `(B, 64)` |
| **Saída** | `Linear + Squeeze(-1)` | `64 -> 1` (saída contínua em $\mathbb{R}$) | `(B,)` |

A 32 kHz, o extrator convolucional possui campo receptivo efetivo de 8 amostras (0,25 ms), atuando na captura da energia e morfologia de impulsos locais de alta frequência agregados por janela de 128 ms, enquanto a camada LSTM modela a evolução intraciclo ao longo de 1,28 s.

---

## 5. Treinamento e Validação LORO (`src/train.py`)

O protocolo de validação cruzada *Leave-One-Run-Out* (LORO) isola 1 rolamento para validação e utiliza os 13 remanescentes para treinamento em cada rodada, reinicializando os pesos da rede e recomputando as estatísticas de normalização a cada iteração.

**Configuração consolidada (`TrainConfig`):**
- **Função de custo:** `nn.L1Loss` (MAE sobre a RUL normalizada em $[0, 1]$)
- **Otimizador:** `Adam` (`lr=1e-3`, `weight_decay=1e-4`)
- **Estabilização:** recorte de norma L2 global dos gradientes (`max_grad_norm=1.0`) e `ReduceLROnPlateau` (`factor=0.5`, `patience=4`, `min_lr=1e-5`)
- **Treinamento:** `batch_size=64`, até `50` épocas, parada antecipada (`Early Stopping`) com `patience=15`, `num_workers=4`, `pin_memory=True` e `seed=1`

Ao final de cada rodada, os pesos do menor erro de validação (`best_model.pt`) são restaurados para inferência em ordem cronológica (`shuffle=False`), gerando predições em nível de sequência e agregadas pela média aritmética por ciclo de medição (`validation_predictions_by_cycle.csv`) na escala percentual $[0, 100]\%$.

---

## 6. Resumo dos Resultados (Validação LORO, `seed = 1`)

A tabela abaixo sintetiza o Erro Médio Absoluto por ciclo ($\mathrm{MAE}_{\mathrm{ciclo},k}$, em pontos percentuais) obtido pela arquitetura CNN-LSTM nos 14 ensaios em comparação aos resultados de referência do **Cenário 3** de Javanmardi et al. (2024) para *Gradient Boosting* (GB) e *Random Forest* (RF), calculados sobre os mesmos ensaios:

| Métrica / Recorte | CNN-LSTM (este trabalho) | GB – Cenário 3 (Javanmardi et al., 2024) | RF – Cenário 3 (Javanmardi et al., 2024) |
| :--- | :---: | :---: | :---: |
| **Média global (14 ensaios)** | **21,70 p.p.** | 22,64 p.p. | 22,86 p.p. |
| **Média excluindo *outlier* B04 (13 ensaios)** | **19,26 p.p.** | 23,23 p.p. | 23,54 p.p. |
| **Mediana (14 ensaios)** | 19,83 p.p. | 22,96 p.p. | 22,88 p.p. |
| **Desvio padrão (14 / 13 ensaios)** | 10,45 / 5,31 p.p. | — | — |
| **Ensaios com menor MAE que o *baseline*** | — | 9 de 14 | 11 de 14 |

> **Nota metodológica de comparabilidade:** a interpretação direta frente a Javanmardi et al. (2024) considera quatro diferenças de protocolo: (i) treinamento com 13 ensaios por rodada em vez de 16 (exclusão de `B01`, `B05` e `B16`); (ii) uso simultâneo dos acelerômetros horizontais A e C em vez do canal A isolado; (iii) adoção dos índices de tempo de transição da Tabela 3 da referência como recorte fixo no pré-processamento; e (iv) avaliação da CNN-LSTM com semente única (`seed = 1`), enquanto GB e RF correspondem à média de 10 sementes aleatórias.

---

## 7. Estrutura do Repositório

```text
deep-learning-for-bearing-prognostics/
├── notebooks/                  # Notebooks de análise exploratória (EDA) e geração de gráficos
├── src/
│   ├── preprocessing.py        # Sincronização, DSP (4 kHz EDA / 32 kHz CNN-LSTM) e estatísticas de treino
│   ├── model.py                # BearingTensorDataset (lazy-load) e FusionDegradationModel (CNN-LSTM)
│   └── train.py                # Orquestração da validação cruzada LORO, treinamento e avaliação por ciclo
├── project_setup.py            # Inicialização da estrutura local de diretórios
├── requirements.txt            # Dependências do ambiente Python
├── LICENSE                     # Licença MIT
└── README.md                   # Documentação do projeto
```

*(Os diretórios `data/` e `results/` não são versionados no Git devido ao volume dos sinais brutos e tensores intermediários. Cada rodada LORO grava seus artefatos em `results/bearings_<lista>/seed_<seed>/val_BXX/`, incluindo `train_config.json`, `metadata_normalization.json`, `best_model.pt`, `training_history.csv`, `validation_predictions.csv`, `validation_predictions_by_cycle.csv`, além dos consolidados `loro_summary_seed_<seed>.csv` e `loro_summary_multiseed.csv`.)*

---

## 8. Ambiente de Execução e Uso

### Hardware e Software de Referência

* **Sistema operacional e hardware:** Windows 11, AMD Ryzen 5 3500X, 16 GB RAM, NVIDIA GeForce GTX 1060 (6 GB VRAM, driver NVIDIA 582.66).
* **Stack principal:** Python `3.14.3`, PyTorch `2.11.0` (CUDA `12.6`, cuDNN `9.10.2`), SciPy `1.17.1`, NumPy `2.4.2`, Pandas `3.0.2`, Polars `1.40.0`, PyArrow `24.0.0`, tqdm `4.67.3`, Matplotlib `3.10.8` e Seaborn `0.13.2`.

### Instalação e Execução

1. Clone o repositório e instale as dependências:

```bash
git clone [https://github.com/bergamo-eduardo/deep-learning-for-bearing-prognostics.git](https://github.com/bergamo-eduardo/deep-learning-for-bearing-prognostics.git)
cd deep-learning-for-bearing-prognostics
pip install -r requirements.txt
```

2. Estruture os diretórios locais e baixe o conjunto de dados de Aimiyekagbon (2024) no diretório de dados brutos configurado no projeto:

```bash
python project_setup.py
```

3. Execute o pré-processamento para gerar os tensores em 32 kHz (ou a base tabular de EDA em 4 kHz) via `src/preprocessing.py`.
4. Execute a validação cruzada LORO completa ou para ensaios específicos:

```bash
# Validação LORO completa nos 14 ensaios (semente padrão = 1)
python src/train.py --val ALL --seeds 1

# Execução isolada para um subconjunto de ensaios
python src/train.py --val B08,B10 --seeds 1
```

---

## 9. Referências Principais

* **AIMIYEKAGBON, O. K.** *Run-to-failure data set of ball bearings subjected to time-varying load and speed conditions*. Zenodo, 2024. DOI: [10.5281/zenodo.10868257](https://doi.org/10.5281/zenodo.10868257).
* **JAVANMARDI, A. et al.** Remaining Useful Lifetime Estimation of Bearings Operating under Time-Varying Conditions. *Proceedings of the PHM Society European Conference*, v. 8, n. 1, 4101, 2024. DOI: [10.36001/phme.2024.v8i1.4101](https://doi.org/10.36001/phme.2024.v8i1.4101).

---

## Licença

Este projeto é distribuído sob a licença **MIT**. Consulte o arquivo [LICENSE](LICENSE) para mais detalhes.