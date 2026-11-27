"""
Valida o modelo ONNX exportado comparando suas saidas (kernels 1D) com as da
rede original em PyTorch, em diferentes resolucoes.

As entradas sao quadros aleatorios gerados com semente fixa. Em cada
resolucao, a rede em PyTorch e executada primeiro e sua memoria e liberada
antes da execucao no ONNX Runtime, para que as duas nao disputem a VRAM.
Uma falha por falta de memoria e registrada no resultado, sem interromper
as demais resolucoes.

O resultado e gravado em resultados/validacao_onnx/validacao_onnx.csv.

Uso (com o venv ativo):
    python implementacao/exportacao_onnx/validar_onnx.py
"""

import csv
import os
import sys

RAIZ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

sys.argv = sys.argv[:1]  # run.py faz getopt no import
sys.path.insert(0, os.path.join(RAIZ, "original"))

import numpy
import onnxruntime
import torch

from export_onnx import SepConvFeatureExtractor
from run import Network

ONNX_PATH = os.path.join(RAIZ, "modelos", "sepconv_paper.onnx")
SAIDA = os.path.join(RAIZ, "resultados", "validacao_onnx", "validacao_onnx.csv")
SEMENTE = 2026

RESOLUCOES = [
    (256, 448),    # Vimeo-90K
    (540, 960),
    (720, 1280),   # HD
    (1080, 1920),  # Full HD (resolucao usada no export)
    (1088, 1920),
    (1440, 2560),
    (2160, 3840),
]


def primeira_linha(erro):
    return str(erro).strip().splitlines()[0][:200]


def main():
    torch.set_grad_enabled(False)

    # TF32 desligado nos dois lados para comparar em FP32 puro.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    modelo_torch = SepConvFeatureExtractor(Network()).cuda().eval()

    sessao = onnxruntime.InferenceSession(
        ONNX_PATH,
        providers=[("CUDAExecutionProvider", {"use_tf32": 0}), "CPUExecutionProvider"],
    )
    print("Providers ativos:", sessao.get_providers())

    gerador = torch.Generator().manual_seed(SEMENTE)
    linhas = []

    for altura, largura in RESOLUCOES:
        um = torch.rand(1, 3, altura, largura, generator=gerador)
        dois = torch.rand(1, 3, altura, largura, generator=gerador)
        linha = {"altura": altura, "largura": largura}

        try:
            saidas_torch = [t.cpu().numpy() for t in modelo_torch(um.cuda(), dois.cuda())]
        except Exception as erro:
            linha["situacao"] = "falhou no PyTorch: " + primeira_linha(erro)
            print(f"{altura}x{largura}: {linha['situacao']}")
            linhas.append(linha)
            torch.cuda.empty_cache()
            continue

        torch.cuda.empty_cache()

        try:
            saidas_onnx = sessao.run(None, {
                "input_frame1": um.numpy(),
                "input_frame2": dois.numpy(),
            })
        except Exception as erro:
            linha["situacao"] = "falhou no ONNX Runtime: " + primeira_linha(erro)
            print(f"{altura}x{largura}: {linha['situacao']}")
            linhas.append(linha)
            continue

        erros = [
            float(numpy.abs(a - b).max()) if a.shape == b.shape else float("inf")
            for a, b in zip(saidas_onnx, saidas_torch)
        ]
        escala = max(float(numpy.abs(b).max()) for b in saidas_torch)

        linha.update({
            "erro_abs_max": f"{max(erros):.3e}",
            "maior_valor_filtros": f"{escala:.3e}",
            "erro_relativo": f"{max(erros) / escala:.3e}",
            "situacao": "ok",
        })
        print(
            f"{altura}x{largura}: shape={saidas_onnx[0].shape} "
            f"erro_max={max(erros):.2e} (valor_max={escala:.2e}, relativo={max(erros) / escala:.1e})"
        )
        linhas.append(linha)

    os.makedirs(os.path.dirname(SAIDA), exist_ok=True)

    with open(SAIDA, "w", newline="", encoding="utf-8") as arquivo:
        escritor = csv.DictWriter(
            arquivo,
            fieldnames=["altura", "largura", "erro_abs_max", "maior_valor_filtros", "erro_relativo", "situacao"],
        )
        escritor.writeheader()
        escritor.writerows(linhas)

    print("Resultado gravado em", os.path.relpath(SAIDA, RAIZ))


if __name__ == "__main__":
    main()
