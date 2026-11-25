"""Comandos locais do projeto HAPT."""

import argparse
import tomllib
from pathlib import Path

from har.audit import audit_dataset
from har.data import HaptConfig, HaptError, obtain_dataset, resolve_dataset
from har.windows import prepare_windows


REPO_ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Obtenção, preparo e treinamento com a base HAPT")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "protocolo.toml")
    parser.add_argument("--data-root", type=Path, help="Pasta do HAPT já extraído")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("obter-dados", help="Reaproveita ou obtém o HAPT")
    audit = commands.add_parser("auditar", help="Verifica o HAPT e gera os manifestos")
    audit.add_argument("--saida", type=Path, default=REPO_ROOT / "outputs", help="Diretório de saídas")
    prepare = commands.add_parser("preparar", help="Gera as janelas e os parâmetros de normalização")
    prepare.add_argument("--saida", type=Path, default=REPO_ROOT / "outputs", help="Diretório de saídas")
    train = commands.add_parser("treinar", help="Treina o modelo e avalia a validação")
    train.add_argument("--modelo", choices=("rf", "cnn1d"), default="rf")
    train.add_argument("--variante", choices=("base",), default="base")
    train.add_argument("--semente", type=int, default=42)
    train.add_argument("--dispositivo", choices=("cpu", "cuda"), help="CPU para RF, CUDA por padrão para CNN 1D")
    train.add_argument("--referencia-rf", type=Path, help="Diretório da execução RF para comparar com a CNN 1D")
    train.add_argument("--saida", type=Path, default=REPO_ROOT / "outputs", help="Diretório de saídas")
    args = parser.parse_args(argv)

    try:
        with args.config.open("rb") as file:
            protocol = tomllib.load(file)
        if args.command == "treinar":
            if args.modelo == "rf":
                from har.train import train_random_forest

                if args.dispositivo == "cuda" or args.referencia_rf is not None:
                    raise HaptError("O RF usa CPU. --referencia-rf é uma opção da CNN 1D.")
                run, metrics = train_random_forest(protocol, args.saida, seed=args.semente)
            else:
                try:
                    from har.train_torch import train_cnn1d
                except ModuleNotFoundError as error:
                    if error.name != "torch":
                        raise
                    raise HaptError("Execute a CNN 1D com uv run --locked --extra cuda ou --extra cpu.") from error

                run, metrics = train_cnn1d(
                    protocol, args.saida, seed=args.semente, device_name=args.dispositivo or "cuda",
                    reference_rf=args.referencia_rf,
                )
            print(
                f"{args.modelo.upper()} {args.variante} · validação em {metrics['janelas']} janelas"
                f" · F1 macro {metrics['f1_macro']:.4f} · MCC {metrics['mcc']:.4f}."
            )
            print(f"Execução salva em {run.resolve()}.")
            return 0

        config = HaptConfig.from_protocol(protocol, REPO_ROOT)
        if args.command == "obter-dados":
            dataset = obtain_dataset(config, args.data_root)
            print(f"HAPT localizado em {dataset.root} ({dataset.origin}).")
            return 0

        dataset = resolve_dataset(config, args.data_root)
        if args.command == "preparar":
            summary = prepare_windows(dataset, protocol, args.saida)
            for name, split in summary["particoes"].items():
                print(f"{name}: {split['total']} janelas, {split['por_status']['atividade']} elegíveis.")
            print(f"Janelas e normalização salvas em {(args.saida / 'dados').resolve()}.")
            return 0

        summary = audit_dataset(dataset, protocol, args.saida)
        people = summary["participantes_por_particao"]
        print(
            f"Auditoria concluída. {summary['experimentos']} sessões,"
            f" {summary['amostras_brutas']} amostras e {summary['intervalos_anotados']} anotações."
        )
        print(f"Participantes: {people['treino']} treino, {people['validacao']} validação, {people['teste']} teste.")
        print(f"Arquivos gerados em {args.saida.resolve()}.")
        return 0
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Erro: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
