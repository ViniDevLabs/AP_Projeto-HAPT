"""Comandos locais do projeto HAPT."""

import argparse
import tomllib
from pathlib import Path

from har.audit import audit_dataset
from har.data import HaptConfig, obtain_dataset, resolve_dataset


REPO_ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Obtenção e auditoria da base HAPT")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "protocolo.toml")
    parser.add_argument("--data-root", type=Path, help="Pasta do HAPT já extraído")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("obter-dados", help="Reaproveita ou obtém o HAPT")
    audit = commands.add_parser("auditar", help="Verifica o HAPT e gera os manifestos")
    audit.add_argument("--saida", type=Path, default=REPO_ROOT / "outputs", help="Diretório de saídas")
    args = parser.parse_args(argv)

    try:
        with args.config.open("rb") as file:
            protocol = tomllib.load(file)
        config = HaptConfig.from_protocol(protocol, REPO_ROOT)
        if args.command == "obter-dados":
            dataset = obtain_dataset(config, args.data_root)
            print(f"HAPT localizado em {dataset.root} ({dataset.origin}).")
            return 0

        dataset = resolve_dataset(config, args.data_root)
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
