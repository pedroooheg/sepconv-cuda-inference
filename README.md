# Análise Experimental da Inferência SepConv em C++ com Ênfase em Eficiência Computacional e Uso de VRAM

Este repositório contém a implementação e os materiais computacionais desenvolvidos para o **Trabalho de Conclusão de Curso (TCC)** do curso de Bacharelado em Ciência da Computação do **Centro Universitário Senac — Campus Santo Amaro**.

O trabalho investiga experimentalmente a execução do modelo **SepConv (Separable Convolution)** para **Interpolação de Quadros de Vídeo (VFI — Video Frame Interpolation)**, com foco na análise de **latência de execução, desempenho computacional e utilização de memória de vídeo (VRAM)**.

A implementação desenvolvida utiliza **C++17, CUDA e ONNX Runtime**, buscando avaliar o comportamento da inferência em uma GPU de consumo com capacidade limitada de memória.

---

## 📚 Sobre o Trabalho

A interpolação de quadros de vídeo consiste na síntese de quadros intermediários a partir de quadros consecutivos de um vídeo. Essa técnica pode ser utilizada, por exemplo, para aumentar a taxa de quadros e melhorar a fluidez temporal de conteúdos audiovisuais.

Neste trabalho, é investigada a abordagem de **Convoluções Adaptativas Separáveis (SepConv)** proposta por Niklaus, Mai e Wang.

Diferentemente de abordagens baseadas diretamente em fluxo óptico denso, a SepConv trata a síntese do quadro intermediário como um processo de filtragem local adaptativa. Cada filtro bidimensional é representado por dois filtros unidimensionais, o que reduz de N² para 2N os coeficientes que a rede estima e mantém na memória por pixel (de 2.601 para 102, com N = 51). Como cada pixel tem o seu próprio par de filtros, a síntese continua combinando N² amostras por pixel: o ganho da separabilidade é de memória, e não de operações.

O objetivo desta pesquisa não é realizar treinamento ou desenvolver um novo modelo de aprendizado de máquina. O foco está na **implementação e análise experimental da etapa de inferência**.

---

## 🎯 Objetivo

O objetivo principal é analisar experimentalmente a inferência do modelo SepConv em uma implementação baseada em **C++ e CUDA**, avaliando seu comportamento em relação à eficiência computacional e ao uso de memória de vídeo.

A análise considera principalmente:

* **Latência de execução**;
* **Desempenho em FPS (Frames Per Second)**;
* **Consumo e pico de utilização de VRAM**;
* Comportamento da execução das convoluções na GPU;
* Qualidade dos quadros interpolados.

A implementação também permite comparar o comportamento da abordagem desenvolvida com a implementação original do modelo.

---

## 🧩 Abordagem da Implementação

A implementação separa o processo de inferência em componentes responsáveis por diferentes etapas do processamento.

```text
                 Quadros de entrada
                         │
                         ▼
                ┌─────────────────┐
                │     OpenCV      │
                │ Leitura do vídeo│
                └────────┬────────┘
                         │
                         ▼
                ┌─────────────────┐
                │ Preparação dos  │
                │      dados      │
                └────────┬────────┘
                         │
                  Host → Device
                         │
                         ▼
                ┌─────────────────┐
                │      GPU        │
                │      VRAM       │
                └────────┬────────┘
                         │
                         ▼
                ┌─────────────────┐
                │  ONNX Runtime   │
                │ CUDA Provider   │
                └────────┬────────┘
                         │
                         ▼
                ┌─────────────────┐
                │  CUDA Kernels   │
                │  SepConv        │
                └────────┬────────┘
                         │
                         ▼
                ┌─────────────────┐
                │ Quadro gerado   │
                │     t + 0.5     │
                └────────┬────────┘
                         │
                  Device → Host
                         │
                         ▼
                ┌─────────────────┐
                │     OpenCV      │
                │ Gravação vídeo  │
                └─────────────────┘
```

### Etapas principais

**1. Entrada dos dados**

Os quadros consecutivos do vídeo são lidos utilizando a API C++ do OpenCV.

**2. Preparação dos quadros**

Os dados dos quadros são organizados em memória para posterior transferência e processamento na GPU.

**3. Transferência para a GPU**

Os dados são transferidos da memória principal (RAM) para a memória da GPU (VRAM).

**4. Inferência do modelo**

O modelo convertido para o formato **ONNX** é executado utilizando o **ONNX Runtime com CUDA Execution Provider**.

**5. Aplicação da convolução separável**

Os resultados da inferência são utilizados pelos kernels CUDA responsáveis pela aplicação das operações de convolução separável na GPU.

**6. Geração do quadro intermediário**

A aplicação das filtragens produz o quadro intermediário correspondente ao instante temporal entre os dois quadros de entrada.

**7. Saída**

O quadro gerado é transferido para a memória principal e posteriormente utilizado para a composição do vídeo de saída.

---

## 🛠️ Tecnologias

| Tecnologia                  | Função no projeto                          |
| --------------------------- | ------------------------------------------ |
| **C++17**                   | Implementação principal                    |
| **CUDA C++**                | Processamento paralelo na GPU              |
| **ONNX Runtime**            | Execução do modelo neural                  |
| **CUDA Execution Provider** | Execução do modelo utilizando a GPU        |
| **OpenCV**                  | Leitura, processamento e gravação de vídeo |
| **NVML**                    | Monitoramento da utilização de VRAM        |
| **CUDA Events**             | Medição de tempos de execução na GPU       |
| **CMake**                   | Sistema de compilação                      |

---

## 💻 Ambiente Experimental

Os experimentos foram realizados em uma GPU NVIDIA de consumo com **8 GB de VRAM**.

### Hardware utilizado

* **GPU:** NVIDIA GeForce RTX 4060 Ti
* **VRAM:** 8 GB

O foco em uma GPU com 8 GB está relacionado ao escopo definido no TCC, que investiga o comportamento da inferência em um cenário de hardware comercial com capacidade de memória limitada.

| Componente | Versão |
| --- | --- |
| GPU | NVIDIA GeForce RTX 4060 Ti, 8 GB (8.188 MiB), compute capability 8.9 |
| CPU e memória | Intel Core i5-12400F, 16 GB |
| Sistema | Windows 11 Home; driver NVIDIA 610.47 na primeira bateria e 610.88 nas demais |
| Motor C++ | C++17, CUDA Toolkit 13.3, MSVC (Visual Studio 2022), CMake 4.4 |
| Inferência | ONNX Runtime 1.23.2 (GPU) com CUDA Execution Provider |
| Vídeo | OpenCV 4.13 |
| Baseline | Python 3.10.11, PyTorch 2.11 (CUDA 12.8) |
| Métricas | scikit-image 0.25 (PSNR e SSIM), FFmpeg 9.0 com libvmaf (VMAF) |

As condições da GPU no início de cada bateria (memória ocupada, temperatura e clock) ficam registradas no `ambiente.txt` de cada pasta de resultados.

---

## 📦 Modelo Utilizado

O projeto utiliza como base o modelo pré-treinado desenvolvido por:

**Simon Niklaus, Long Mai e Oliver Wang**

O trabalho original é:

> Niklaus, S.; Mai, L.; Wang, O. *Revisiting Adaptive Convolutions for Video Frame Interpolation*. Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV), 2021, p. 1099–1109.

### Repositório original

https://github.com/sniklaus/revisiting-sepconv

O modelo e os trabalhos dos autores originais são utilizados como referência para a implementação experimental apresentada neste repositório.

---

## 🔄 Modelo ONNX

Para permitir a execução através da API C++ do ONNX Runtime, o modelo originalmente disponibilizado em formato compatível com PyTorch é utilizado como base para a conversão para **ONNX**.

O modelo original disponibiliza, entre outros arquivos, os pesos utilizados na rede:

```text
network-paper.pytorch
```

A exportação é feita por `implementacao/exportacao_onnx/export_onnx.py`, que gera `modelos/sepconv_paper.onnx` (+ `.onnx.data`). O script `validar_onnx.py`, na mesma pasta, compara as saídas do ONNX com as do PyTorch, com TF32 desligado nos dois lados e entradas aleatórias de semente fixa, e grava o resultado em `resultados/validacao_onnx/validacao_onnx.csv`:

| Resolução | Erro absoluto máximo | Maior valor dos filtros | Erro relativo |
| --- | --- | --- | --- |
| 448 × 256 | 1,7 × 10⁻³ | 3,25 × 10³ | 5,3 × 10⁻⁷ |
| 960 × 540 | 1,0 × 10⁻² | 3,57 × 10³ | 2,8 × 10⁻⁶ |
| 1280 × 720 | 7,4 × 10⁻³ | 4,13 × 10³ | 1,8 × 10⁻⁶ |
| 1920 × 1080 | 7,8 × 10⁻³ | 4,29 × 10³ | 1,8 × 10⁻⁶ |
| 1920 × 1088 | 9,5 × 10⁻³ | 4,34 × 10³ | 2,2 × 10⁻⁶ |
| 2560 × 1440 | 8,4 × 10⁻³ | 4,68 × 10³ | 1,8 × 10⁻⁶ |
| 3840 × 2160 | não validado | | |

Os erros relativos, da ordem de 10⁻⁶, correspondem ao arredondamento do FP32. A tabela do TCC traz uma execução anterior, sem semente fixa, com valores da mesma ordem. Em 2160p, a rede em PyTorch com o quadro inteiro não cabe nos 8 GB da GPU (falta de memória ao alocar os filtros), e o ONNX Runtime com o quadro inteiro também falha nessa resolução, como mostra a primeira bateria; por isso, a comparação direta dos filtros não é possível no hardware do trabalho. Nessa resolução, a equivalência foi verificada pelo resultado final: com o processamento em blocos, os quadros sintetizados pelo motor têm o mesmo PSNR, SSIM e VMAF que os da implementação original.

> O `Decode` original recorta tensores com um `if` em Python dependente do tamanho da imagem. No export esse recorte ficava fixo, e o ONNX só funcionava em 1080×1920. O `export_onnx.py` substitui o recorte por um *slice* equivalente, válido para qualquer resolução. A versão antiga está em `modelos/onnx_antigo_so_1080p/`.

> Os arquivos de pesos e modelos originais devem ser utilizados de acordo com as condições de licença e distribuição estabelecidas pelos respectivos autores.

---

## ⚙️ Pré-requisitos

Para compilar e executar o projeto, são necessários:

* GPU NVIDIA compatível com CUDA;
* NVIDIA CUDA Toolkit;
* compilador compatível com C++17;
* CMake;
* OpenCV para C++;
* ONNX Runtime para C++;
* ONNX Runtime com suporte ao CUDA Execution Provider.

### Versões

As versões usadas nos experimentos estão na tabela da seção **Ambiente Experimental**. As dependências Python dos scripts de `implementacao/` estão fixadas em `implementacao/requirements.txt`:

```powershell
python -m venv venv
venv\Scripts\python.exe -m pip install -r implementacao\requirements.txt
```

O `original/requirements.txt` é o do repositório de Niklaus e foi mantido sem alterações.

---

## 🚀 Compilação

O motor fica em `implementacao/motor_cpp/`. O `CMakePresets.json` já define o gerador (Visual Studio 2022) e o toolset CUDA 13.3:

```bash
cd implementacao/motor_cpp
cmake --preset release
cmake --build --preset release
```

Os executáveis são gerados em `implementacao/motor_cpp/build/Release/`.

> O ONNX Runtime 1.23 (GPU) depende das DLLs do CUDA 12 e do cuDNN 9. Por padrão o motor usa as que acompanham o PyTorch em `venv/Lib/site-packages/torch/lib`; outro diretório pode ser indicado pela variável de ambiente `SEPCONV_CUDA_DLL_DIR`.

---

## ▶️ Execução

A partir da raiz do projeto:

```powershell
.\implementacao\motor_cpp\build\Release\sepconv_engine.exe `
    --model modelos\sepconv_paper.onnx `
    --one original\images\one.png `
    --two original\images\two.png `
    --out resultados\validacao_cpp\cpp_one_two.png `
    --runs 20 --warmup 5
```

Opções do CUDA Execution Provider podem ser repassadas com `--ort-option chave=valor`.

Processamento em blocos (v2): `--bloco 512 --margem 96`, com o modelo `modelos\sepconv_blocos.onnx` (gerado por `export_onnx.py --blocos`). A margem de 96 px foi definida pelo estudo em `implementacao\tiling\estudo_margem.py`. Com `--bloco 0` (padrão), o motor processa o quadro inteiro, como na v1.

Alocador e meia precisão (v3): o motor usa por padrão o padrão de memória do ONNX Runtime desligado e a arena em potências de dois (`arena_extend_strategy=kNextPowerOfTwo`), configuração escolhida pelo estudo em `implementacao\alocador\estudo_alocador.py`. Para meia precisão, basta usar os modelos `modelos\sepconv_paper_fp16.onnx` ou `modelos\sepconv_blocos_fp16.onnx`, gerados por `implementacao\fp16\converter_fp16.py`; o motor identifica a precisão pela saída do modelo.

Baseline em Python e comparação de qualidade:

```powershell
venv\Scripts\python.exe implementacao\avaliacao\benchmark_python.py --one original\images\one.png --two original\images\two.png
venv\Scripts\python.exe implementacao\avaliacao\comparar_imagens.py resultados\validacao_cpp\python_one_two.png resultados\validacao_cpp\cpp_one_two.png
```

---

## 🎮 Testes com os vídeos do GTA VI

1. Gerar os vídeos de teste (trecho de 8 s a 10 s, sem cortes de cena, em 720p/1080p/1440p/2160p, sem perdas):
   `venv/Scripts/python.exe implementacao/utilitarios_video/preparar_testes.py`
2. Executar a bateria C++ × Python (desempenho, VRAM, PSNR/SSIM):
   `./implementacao/avaliacao/executar_testes_gta.ps1` (adicione `-Incluir4K` para o 2160p)
3. Os resultados ficam em `resultados/testes_gta/<data_hora>/`: `desempenho.csv`, `qualidade.csv` (PSNR, SSIM e VMAF apenas dos quadros sintetizados), `quadros/` (métricas por quadro), `resumo.md`, `log.txt` e os vídeos em `saidas/`.
4. Os gráficos (PDF + PNG) e a tabela LaTeX são gerados automaticamente em `graficos/`. Para refazê-los:
   `venv/Scripts/python.exe implementacao/avaliacao/gerar_graficos.py resultados/testes_gta/<data_hora>`
5. A bateria com as quatro combinações de implementação e precisão (Python e C++, FP32 e FP16) é executada por `./implementacao/avaliacao/executar_testes_python_fp16.ps1`, e a fidelidade no Middlebury e no Vimeo-90K por `implementacao/avaliacao/avaliar_conjuntos.py`.

> O VMAF exige o FFmpeg com `libvmaf` no PATH.

---

## 📊 Avaliação Experimental

A avaliação do projeto está estruturada em três aspectos principais.

### Desempenho computacional

São analisados:

* tempo de execução;
* latência por quadro;
* FPS obtidos;
* comportamento da execução na GPU.

### Utilização de memória

A utilização da memória de vídeo é monitorada para avaliar:

* consumo de VRAM;
* pico de utilização;
* comportamento da memória durante a inferência.

O monitoramento é realizado utilizando a **NVIDIA Management Library (NVML)**.

### Qualidade da interpolação

A qualidade dos quadros sintetizados foi avaliada em relação aos quadros reais por:

* **PSNR (Peak Signal-to-Noise Ratio)**;
* **SSIM (Structural Similarity Index)**;
* **VMAF (Video Multimethod Assessment Fusion)**, no vídeo de teste.

A análise visual dos resultados foi usada para identificar artefatos, como:

* *ghosting*;
* desfoque;
* distorções;
* inconsistências em regiões com movimento.

---

## 🧪 Comparação Experimental

A implementação desenvolvida neste repositório foi comparada com a implementação original do modelo.

A comparação considera principalmente:

```text
                 Implementações
                       │
          ┌────────────┴────────────┐
          │                         │
          ▼                         ▼
    Implementação              Implementação
       original                   em C++
          │                         │
          └────────────┬────────────┘
                       │
                       ▼
              Avaliação experimental
                       │
          ┌────────────┼────────────┐
          │            │            │
          ▼            ▼            ▼
       Latência       FPS         VRAM
                       │
                       ▼
                 Qualidade
              PSNR / SSIM
```

Os resultados quantitativos estão na seção **Resultados**, abaixo, e no texto do TCC.

---

## 📁 Estrutura do Repositório

```text
.
├── README.md
├── original/                  Trabalho original (Niklaus) — código de referência
│   ├── run.py, sepconv.py     Rede e camada sepconv em PyTorch (baseline)
│   ├── benchmark.py, LICENSE, requirements.txt
│   ├── images/                Par de quadros de exemplo (one.png / two.png)
│   └── middlebury/            Benchmark Middlebury (com ground truth)
├── implementacao/             Implementação deste TCC
│   ├── motor_cpp/             Motor C++/CUDA (CMake, src/, include/)
│   ├── requirements.txt       Dependências Python com versões fixas
│   ├── exportacao_onnx/       Exportação PyTorch → ONNX e validação
│   ├── tiling/                Estudo da margem do processamento em blocos (v2)
│   ├── alocador/              Estudo das opções do alocador do ONNX Runtime (v3)
│   ├── fp16/                  Conversão dos modelos para meia precisão (v3)
│   ├── avaliacao/             Baterias de testes, baseline Python e métricas
│   ├── figuras/               Figuras dos fundamentos teóricos do texto
│   └── utilitarios_video/     Scripts de preparo e montagem de vídeos
├── modelos/                   Pesos .pytorch e modelos .onnx
├── dados/
│   └── videos/                Vídeos de entrada (GTA VI, Lucia, car-turn)
├── resultados/                Saídas geradas
│   ├── testes_gta/            Baterias de desempenho e fidelidade (v1, v2 e v3)
│   ├── testes_python_fp16/    Bateria das quatro combinações de implementação e precisão
│   ├── alocador/              Estudo do alocador
│   ├── tiling/                Estudo da margem
│   ├── conjuntos/             Middlebury e Vimeo-90K
│   ├── validacao_onnx/        Comparação das saídas ONNX × PyTorch por resolução
│   ├── validacao_cpp/         Saídas C++ × Python usadas na validação
│   ├── quadros_gta_838_957/   Quadros extraídos para análise
│   └── figuras_tcc/           Imagens usadas no texto do TCC
├── tcc/                       Aviso: o texto fica em github.com/pedroooheg/video-frame-interpolation
└── venv/                      Ambiente Python (não versionado)
```

> Em `original/run.py`, a única alteração em relação ao repositório de Niklaus é a desativação das asserções que limitavam a resolução de entrada a 1280×720.

---

## 📈 Resultados

Tempo médio por quadro interpolado e consumo de VRAM na terceira bateria, em que todas as condições foram medidas nas mesmas circunstâncias (interpolação 2×, trecho de 61 quadros do trailer do GTA VI):

| Resolução | Original (PyTorch, FP32) | Motor FP16, quadro inteiro | Motor FP16, blocos de 1024 |
| --- | --- | --- | --- |
| 720p | 175,3 ms · 2.149 MiB | **80,8 ms · 1.554 MiB** | 164,7 ms · 1.568 MiB |
| 1080p | 406,3 ms · 4.582 MiB | **183,0 ms · 3.049 MiB** | 401,0 ms · 2.855 MiB |
| 1440p | 1.345,8 ms · 7.204 MiB\* | **329,0 ms · 4.800 MiB** | 570,3 ms · 2.915 MiB |
| 2160p | 66.594,4 ms · 7.357 MiB\* | 9.502,7 ms · 7.370 MiB\* | **1.187,7 ms · 3.061 MiB** |

\* VRAM saturada: o excedente vai para a memória principal, e o tempo dispara. A VRAM é o consumo atribuído à implementação (pico menos a ocupação da GPU antes da execução).

* Em 1080p, o motor em FP16 levou 183,0 ms contra 406,3 ms da original (−55%), com 67% da sua VRAM, e atendeu aos três critérios da hipótese em 720p e 1080p.
* A primeira versão do motor (FP32, quadro inteiro) foi cerca de 24% mais rápida, mas consumiu cerca de 45% mais VRAM (6.648 MiB contra 4.585 MiB em 1080p).
* A fidelidade foi a mesma nas duas implementações: em 1080p, 34,10 dB de PSNR, SSIM de 0,9538 e VMAF de 77,4; no Middlebury, 37,22 dB; e em 200 trios do Vimeo-90K, 34,46 dB.

Os dados de cada tabela e figura do TCC estão nas pastas abaixo:

| Pasta | Conteúdo |
| --- | --- |
| `resultados/testes_gta/2026-10-12_18-41/` | Primeira versão do motor (FP32, quadro inteiro) |
| `resultados/testes_gta/2026-11-01_20-15/` | Segunda versão (blocos de 1024, 512 e 256) |
| `resultados/testes_gta/2026-11-01_22-09/` | Terceira versão (alocador ajustado e FP16) |
| `resultados/testes_python_fp16/2026-11-05_21-09/` | Quatro combinações de implementação e precisão |
| `resultados/alocador/estudo_alocador.csv` | Opções do alocador do ONNX Runtime |
| `resultados/tiling/estudo_margem.csv` | Escolha da margem dos blocos |
| `resultados/conjuntos/2026-11-01_22-37/` | Middlebury e Vimeo-90K |
| `resultados/validacao_onnx/validacao_onnx.csv` | Validação da exportação ONNX |

Em cada bateria, `desempenho.csv` traz o tempo e a VRAM, `qualidade.csv` as métricas de fidelidade, `ambiente.txt` as condições da GPU no início e `log.txt` a saída da execução.

---

## 📖 Referências

### Trabalho principal

NIKLAUS, Simon; MAI, Long; WANG, Oliver. **Revisiting Adaptive Convolutions for Video Frame Interpolation**. In: *Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)*. 2021. p. 1099–1109.

### Repositório original

Niklaus, Simon. **Revisiting Adaptive Convolutions for Video Frame Interpolation**.

https://github.com/sniklaus/revisiting-sepconv

---

## 🎓 Informações Acadêmicas

**Instituição:** Centro Universitário Senac — Campus Santo Amaro
**Curso:** Bacharelado em Ciência da Computação
**Autor:** Pedro Henrique Gomes
**Orientador:** Prof. Afonso César Lelis Brandão
**Ano:** 2026

### Título do TCC

**Análise Experimental da Inferência SepConv em C++ com Ênfase em Eficiência Computacional e Uso de VRAM**

---

## ⚠️ Status

Versão final do código e dos resultados do Trabalho de Conclusão de Curso II. O texto do trabalho está em https://github.com/pedroooheg/video-frame-interpolation.

Os resultados devem ser interpretados considerando as condições experimentais e as configurações de hardware e software descritas acima.

---
