# Reconhecimento de atividades humanas no HAPT

O projeto compara modelos para identificar seis atividades em gravações de acelerômetro e giroscópio do HAPT. A divisão por participante reserva pessoas distintas para treino, validação e teste.

## Ambiente

Na raiz do repositório, use `uv` com Python 3.14. O `uv.lock` fixa as versões para Linux x86-64. Escolha o perfil que corresponde ao dispositivo.

### CUDA

```bash
nvidia-smi
uv sync --locked --extra cuda --python 3.14
uv run --locked --extra cuda python scripts/verificar_gpu.py
```

O perfil CUDA foi conferido com PyTorch 2.15.0 para CUDA 13.2 e a RTX 3050 de 6 GB com driver 620.70.06. A verificação executa uma convolução temporal e sua retropropagação com AMP, seguindo a ideia do script da Unidade 1. Execute-a em um terminal com acesso à GPU. [PyTorch no uv](https://docs.astral.sh/uv/guides/integration/pytorch/) · [Pacotes PyTorch para CUDA 13.2](https://download.pytorch.org/whl/cu132/torch/)

### CPU

```bash
uv sync --locked --extra cpu --python 3.14
uv run --locked --extra cpu python -c "import torch; print((torch.eye(2) @ torch.eye(2)).tolist())"
```

O perfil CPU foi conferido com PyTorch 2.15.0 e uma multiplicação de matrizes. Os dois perfis usam NumPy 2.5.5 e scikit-learn 1.9.1. Para trocar de perfil, execute o `uv sync` correspondente.

## Dados e saídas

O projeto usa o HAPT v2.1, UCI ID 341. O cache local fica em `data/` e as saídas geradas em `outputs/`. O [guia de dados](docs/dados.md), acrescentado na etapa de auditoria, documenta a obtenção da base e a leitura dos resultados. [HAPT na UCI](https://doi.org/10.24432/C54G7M)
