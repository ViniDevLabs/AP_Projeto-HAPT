"""Executa uma convolução temporal e sua retropropagação com AMP na GPU."""

import sys

import torch


def main() -> None:
    print(f"Python {sys.version.split()[0]} · PyTorch {torch.__version__} · CUDA {torch.version.cuda}")
    if not torch.cuda.is_available():
        raise SystemExit("GPU indisponível neste processo. Confira o perfil cuda e execute nvidia-smi.")

    device = torch.device("cuda")
    properties = torch.cuda.get_device_properties(device)
    print(f"GPU {properties.name} · {properties.total_memory / 1024**3:.2f} GiB")
    signal = torch.randn(2, 6, 128, device=device)
    model = torch.nn.Conv1d(6, 8, kernel_size=3, padding=1).to(device)
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        output = model(signal)
        loss = output.float().square().mean()
    loss.backward()
    torch.cuda.synchronize(device)

    if output.shape != (2, 8, 128) or not all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all().item()
        for parameter in model.parameters()
    ):
        raise SystemExit("Convolução com AMP produziu uma saída ou gradiente inválido.")
    print(f"Convolução 1D e retropropagação com AMP verificadas · {tuple(output.shape)} · {output.dtype}")


if __name__ == "__main__":
    main()
