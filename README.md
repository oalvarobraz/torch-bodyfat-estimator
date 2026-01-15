# 🏋️ Torch BodyFat Estimator: Sistema End-to-End de Estimativa de Gordura Corporal

> **Status:** Concluído ✅  
> **Modelo:** Neural Network (MLP - PyTorch)  
> **MAE (Erro Médio Absoluto):** ~2.6%  
> **Stack Completo:** Deep Learning + Backend API + Mobile App

O **Torch BodyFat Estimator** é um sistema completo End-to-End que utiliza **Deep Learning** para estimar gordura corporal com alta precisão, usando apenas medidas simples de fita métrica. O projeto integra **Data Science (NHANES)**, **Backend API (FastAPI)** e **Mobile App (Flutter)** em uma arquitetura de microsserviços moderna.

Diferente de balanças de bioimpedância (que erram por hidratação) ou adipômetros (que exigem técnico treinado), este modelo democratiza a avaliação física de precisão, tornando-a acessível através de um aplicativo mobile.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python&logoColor=ffdd54)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=for-the-badge&logo=fastapi)
![Flutter](https://img.shields.io/badge/Flutter-02569B?style=for-the-badge&logo=flutter&logoColor=white)

---

## 🗂️ Estrutura do Projeto

```text
torch-bodyfat-estimator/
│
├── data/
│   ├── raw/                     # Dados brutos do NHANES
│   └── processed/               # Dados limpos e normalizados
│       └── reference_raw.csv
│
├── models/
│   └── bodyfat_best_model.pth   # Modelo treinado
|
├── notebooks/
│   └── 01_nhanes_eda.ipynb      # EDA dataset
│
├── src/
│   ├── train.py                 # Script de treinamento
│   ├── model.py                 # Arquitetura da rede neural
│   ├── dataset.py               # Arquitetura do dataset
│   ├── inference.py             # Script de inferencia
│   └── api.py                   # Backend FastAPI
│
├── app_mobile/                  # Aplicativo Flutter
│   ├── lib/
│   │   └── main.dart            # Código principal do app
│   ├── pubspec.yaml             # Dependências Flutter
│   └── android/                 # Configurações Android
│
├── requirements.txt             # Dependências Python
│
└── README.md                    # Este arquivo
```

---

## 🛠️ Tecnologias Utilizadas

### 🔹 Machine Learning & Data Science

- **PyTorch:** Framework de Deep Learning
- **Scikit-learn:** StandardScaler para normalização
- **Pandas:** Manipulação e análise de dados
- **NumPy:** Operações numéricas

### 🔹 Backend

- **FastAPI:** Framework web assíncrono de alta performance
- **Uvicorn:** Servidor ASGI
- **Pydantic:** Validação de dados

### 🔹 Mobile

- **Flutter:** Framework para desenvolvimento mobile nativo
- **Dart:** Linguagem de programação
- **HTTP:** Cliente para comunicação com a API

### 🔹 Ferramentas

- **Git:** Controle de versão
- **Android Studio:** SDK e emulador Android

---

## 🧠 Sobre o Projeto

### 🔹 Motivação

A avaliação precisa da composição corporal é fundamental para saúde e fitness, mas métodos tradicionais têm limitações:

**Problemas dos Métodos Tradicionais:**
- ⚠️ **Balanças de Bioimpedância:** Imprecisas devido a variações de hidratação
- ⚠️ **Adipômetros (Plicômetros):** Requerem técnico treinado e são inconsistentes
- ⚠️ **DEXA Scan:** Padrão ouro, mas caro e inacessível (~R$ 500/exame)

**Nossa Solução:**
- ✅ **Medidas Simples:** Apenas fita métrica
- ✅ **Alta Precisão:** MAE de ~2.6% (comparável a adipômetros profissionais)
- ✅ **Acessível:** Aplicativo mobile gratuito
- ✅ **Baseado em Dados Reais:** Treinado com exames DEXA do NHANES

### 🔹 Dataset: NHANES

O modelo foi treinado com dados reais do **NHANES (National Health and Nutrition Examination Survey)**, programa do governo dos EUA que coleta dados de saúde da população.

**Características:**
- 📊 **Fonte:** National Center for Health Statistics
- 🏥 **Ground Truth:** Exames de DEXA Scan (Raio-X de dupla energia)
- 👥 **Diversidade:** Amostra representativa da população americana
- ✅ **Qualidade:** Dados coletados por profissionais treinados

**Features Utilizadas:**
1. 📏 **Peso** (kg)
2. 📐 **Altura** (cm)
3. 📊 **Circunferência da Cintura** (cm)
4. 💪 **Circunferência do Braço** (cm)
5. 🎂 **Idade** (anos)
6. 👤 **Gênero** (binário)

---

## 🏗️ Arquitetura do Sistema

O projeto segue uma **arquitetura moderna de microsserviços**:

```
┌─────────────────────────────────────────────────────────────┐
│                     MOBILE APP (Flutter)                    │
│              Interface de Usuário Nativa Android            │
└───────────────────────────┬─────────────────────────────────┘
                            │
                    HTTP POST /predict
                            │
┌───────────────────────────▼─────────────────────────────────┐
│                   BACKEND API (FastAPI)                     │
│              REST API Assíncrona - Uvicorn                  │
└───────────────────────────┬─────────────────────────────────┘
                            │
                  Load Model & Scaler
                            │
┌───────────────────────────▼─────────────────────────────────┐
│                    CORE AI (PyTorch)                        │
│          Rede Neural Feedforward (MLP) Treinada             │
└───────────────────────────┬─────────────────────────────────┘
                            │
                [Bodyfat % Prediction]
                            │
┌───────────────────────────▼─────────────────────────────────┐
│                DATA PIPELINE (Pandas + Sklearn)             │
│     Limpeza, Normalização (StandardScaler), Validação      │
└───────────────────────────┬─────────────────────────────────┘
                            │
                    [Training Data]
                            │
┌───────────────────────────▼─────────────────────────────────┐
│                   NHANES DATASET                            │
│        DEXA Scan (Ground Truth) + Medidas Corporais         │
└─────────────────────────────────────────────────────────────┘
```

---

## 📊 Performance do Modelo

O modelo final atingiu os seguintes resultados no **conjunto de validação (20% dos dados)**:

| Métrica | Valor | Interpretação |
|---------|-------|---------------|
| **MAE (Erro Médio Absoluto)** | **~2.6%** | Erro médio de 2.6 pontos percentuais |
| **Comparação** | Adipômetro Manual | Supera precisão em mãos não treinadas |
| **Dataset de Treino** | ~80% | ~6.000 amostras |
| **Dataset de Validação** | ~20% | ~1.500 amostras |

**Interpretação:**
- ✅ **MAE de 2.6%** significa que, em média, o modelo erra menos de 3 pontos percentuais
- ✅ Para alguém com 20% de gordura real, o modelo prevê entre 17.4% e 22.6%
- ✅ **Comparável a adipômetros profissionais** (MAE típico de 3-4%)
- ✅ **Superior a balanças de bioimpedância** domésticas (MAE de 5-8%)

**Exemplo Prático:**
```
Entrada:
- Peso: 75 kg
- Altura: 175 cm
- Cintura: 85 cm
- Braço: 32 cm
- Idade: 30 anos
- Gênero: Masculino

Predição: 18.5% de gordura corporal
DEXA Real: 19.2%
Erro: 0.7% (excelente!)
```

---

## ⚙️ Como Executar

### 🔹 Pré-requisitos

- **Python 3.8+**
- **Flutter SDK**
- **Dispositivo Android** (físico ou emulador)

---

### 🔹 1. Backend (API & Modelo)

**Clone o repositório:**

```bash
git clone https://github.com/seu-usuario/torch-bodyfat-estimator.git
cd torch-bodyfat-estimator
```

**Crie e ative o ambiente virtual:**

```bash
# Criar ambiente virtual
python -m venv venv

# Ativar (Linux/Mac)
source venv/bin/activate

# Ativar (Windows)
venv\Scripts\activate
```

**Instale as dependências:**

```bash
pip install -r requirements.txt
```

**(Opcional) Retreinar o modelo:**

```bash
python -m src.train
```

**Inicie a API:**

```bash
# Habilitada para rede local (acessível no celular)
uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
```

A API estará disponível em: `http://<SEU_IP>:8000`

**Testar a API:**

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "weight": 75,
    "height": 175,
    "waist": 85,
    "arm": 32,
    "age": 30,
    "gender": 1
  }'
```

---

### 🔹 2. Mobile App (Flutter)

**Descubra o IP da sua máquina:**

```bash
# Linux/Mac
ifconfig | grep inet

# Windows
ipconfig
```

Anote seu IP local (ex: `192.168.1.15`)

**Configure o app:**

1. Abra `app_mobile/lib/main.dart`
2. Atualize a variável com seu IP:

```dart
Uri.parse('http://SEU_IP_LOCAL:8000/predict'),
```

**Execute o app:**

```bash
cd app_mobile

# Conecte seu celular via USB (Depuração USB ativa)
flutter devices  # Verificar se o celular foi detectado

# Rodar em modo release (mais rápido)
flutter run --release
```

---

## 🔧 Solução de Problemas Comuns

**Erro: Connection Refused / SocketException no Mobile**
1. Certifique-se de que o celular e o PC estão no **mesmo Wi-Fi**.
2. Verifique se o IP no `main.dart` está correto.
3. Inicie a API com `host 0.0.0.0`:
   ```bash
      uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
   ```
4. Se usar Android 9+, garanta que android:usesCleartextTraffic="true" está no AndroidManifest.xml.

---

## 📦 Dependências Principais

```text
# Machine Learning
torch>=2.0.0
scikit-learn>=1.3.0
pandas>=2.0.0
numpy>=1.24.0

# Backend
fastapi>=0.104.0
uvicorn[standard]>=0.24.0
pydantic>=2.0.0

# Utilities
python-dotenv>=1.0.0
```

**Flutter (pubspec.yaml):**
```yaml
dependencies:
  flutter:
    sdk: flutter
  http: ^1.1.0
  provider: ^6.0.0
```

---

## 🚀 Roadmap: Próximos Passos

### 🔹 1. Melhorias no Modelo

- [ ] Adicionar mais features (ex: circunferência de coxa)
- [ ] Experimentar arquiteturas mais profundas
- [ ] Ensemble com modelos de regressão clássicos

### 🔹 2. Expansão de Features

- [ ] Estimativa de massa muscular
- [ ] Cálculo de TMB (Taxa Metabólica Basal)
- [ ] Recomendações personalizadas de dieta/treino

### 🔹 3. Mobile Enhancements

- [ ] Versão iOS (Flutter já é cross-platform)
- [ ] Histórico de medições
- [ ] Gráficos de evolução temporal
- [ ] Modo offline (modelo embarcado)

### 🔹 4. Deploy em Produção

- [ ] Containerização com Docker
- [ ] Deploy na nuvem (AWS/GCP)
- [ ] CI/CD com GitHub Actions
- [ ] Monitoramento com Prometheus

---

## ✅ Principais Aprendizados

- **End-to-End ML:** Pipeline completo desde dados até app mobile
- **FastAPI:** Framework moderno para APIs de ML
- **Flutter:** Desenvolvimento mobile rápido e cross-platform
- **StandardScaler:** Crucial para performance de redes neurais
- **NHANES Dataset:** Importância de dados reais e de qualidade
- **Microsserviços:** Separação clara entre ML, backend e frontend

---

## 🎯 Conclusão

O **Torch BodyFat Estimator** demonstra com sucesso a construção de um **sistema completo de Machine Learning**, desde o treinamento do modelo até a entrega via aplicativo mobile.

**Conquistas:**
- ✅ Modelo com MAE de ~2.6% (comparável a métodos profissionais)
- ✅ API assíncrona de alta performance (FastAPI)
- ✅ Aplicativo mobile nativo (Flutter)
- ✅ Arquitetura de microsserviços escalável

**Impacto:**
- 🏋️ Democratiza avaliação física de precisão
- 📱 Acessível via smartphone
- 💰 Alternativa gratuita a exames caros
- 🎯 Base para serviços de saúde e fitness

Este projeto serve como **estudo de caso** de MLOps e desenvolvimento full-stack, demonstrando competências em **Data Science, Backend, Mobile e Deploy**.

---

## 📌 Autor

**Álvaro Braz**

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/alvaro-braz-cunha)

Projeto desenvolvido para fins de **estudo, pesquisa e portfólio profissional em Machine Learning, MLOps e Desenvolvimento Full-Stack**.

---

## 🙏 Agradecimentos

- **NHANES:** National Center for Health Statistics - Dados de alta qualidade
- **PyTorch Team:** Framework excepcional de Deep Learning
- **FastAPI:** Framework web moderno e eficiente
- **Flutter Team:** Desenvolvimento mobile simplificado
- **LLMs (Large Language Models):** Auxílio no desenvolvimento da interface mobile

> **Nota sobre IA Generativa:** A interface mobile foi desenvolvida com auxílio de LLMs, demonstrando o uso de **IA Generativa para aceleração de desenvolvimento Full Stack**.

---

## 📚 Referências

1. Centers for Disease Control and Prevention (CDC). National Health and Nutrition Examination Survey (NHANES). https://www.cdc.gov/nchs/nhanes/
2. DEXA Scan: The Gold Standard for Body Composition Assessment. Journal of Clinical Densitometry.
3. FastAPI Documentation. https://fastapi.tiangolo.com/
4. Flutter Documentation. https://flutter.dev/docs

---

## ⚠️ Disclaimer Médico

Este projeto é desenvolvido para fins **educacionais e demonstrativos**. Não substitui avaliação médica profissional. Para decisões relacionadas à saúde, sempre consulte um profissional qualificado.

**Limitações:**
- ⚠️ Modelo treinado em população americana (pode ter viés)
- ⚠️ Não validado clinicamente
- ⚠️ Medidas devem ser tomadas corretamente para resultados precisos