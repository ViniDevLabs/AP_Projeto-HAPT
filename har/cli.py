"""Comandos locais do projeto HAPT."""

import argparse
import hashlib
import tomllib
from pathlib import Path

from har.audit import audit_dataset
from har.data import HaptConfig, HaptError, obtain_dataset, resolve_dataset
from har.windows import prepare_windows

REPO_ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Obtenção, treinamento e avaliação com o HAPT")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "protocolo.toml")
    parser.add_argument("--data-root", type=Path, help="Pasta do HAPT já extraído")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("obter-dados", help="Reaproveita ou obtém o HAPT")
    audit = commands.add_parser("auditar", help="Verifica o HAPT e gera os manifestos")
    audit.add_argument("--saida", type=Path, default=REPO_ROOT / "outputs", help="Diretório de saídas")
    prepare = commands.add_parser("preparar", help="Gera as janelas e os parâmetros de normalização")
    prepare.add_argument("--saida", type=Path, default=REPO_ROOT / "outputs", help="Diretório de saídas")
    train = commands.add_parser("treinar", help="Treina o modelo e avalia a validação")
    train.add_argument("--modelo", choices=("rf", "cnn1d", "lstm", "bilstm", "gru", "transformer"), default="rf")
    train.add_argument("--variante", choices=("base",), default="base")
    train.add_argument("--semente", type=int, default=42)
    train.add_argument("--dispositivo", choices=("cpu", "cuda"), help="CPU para RF, CUDA por padrão para as redes")
    train.add_argument("--referencia-rf", type=Path, help="Diretório da execução RF para comparar com a rede")
    train.add_argument("--saida", type=Path, default=REPO_ROOT / "outputs", help="Diretório de saídas")
    freeze = commands.add_parser("congelar", help="Escolhe os candidatos com as métricas de validação")
    freeze.add_argument("--saida", type=Path, default=REPO_ROOT / "outputs", help="Diretório de saídas")
    freeze.add_argument(
        "--execucao", action="append",
        help="Nome da pasta de uma execução. Repita para cada execução a comparar.",
    )
    for name, help_text in (
        ("avaliar", "Avalia os candidatos congelados no teste oficial"),
        ("reproduzir", "Reproduz as sessões oficiais com o modelo da demonstração"),
        ("relatar", "Exporta o relatório do teste e da reprodução"),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--saida", type=Path, default=REPO_ROOT / "outputs", help="Diretório de saídas")
        command.add_argument("--selecao", type=Path, help="Seleção congelada. Padrão: selecao.json em --saida.")
        if name == "relatar":
            command.add_argument("--destino", type=Path, help="Pasta do relatório. Padrão: relatorio em --saida.")
            command.add_argument("--teste-dir", type=Path, help="Pasta da avaliação. Padrão: teste em --saida.")
            command.add_argument("--replay-dir", type=Path, help="Pasta da reprodução. Padrão: replay em --saida.")
    args = parser.parse_args(argv)

    try:
        config_bytes = args.config.read_bytes()
        protocol = tomllib.loads(config_bytes.decode("utf-8"))
        if args.command == "relatar":
            from har.report import export_report

            path = export_report(
                protocol, args.saida, args.selecao or args.saida / "selecao.json",
                hashlib.sha256(config_bytes).hexdigest(), args.destino or args.saida / "relatorio",
                test_dir=args.teste_dir, replay_dir=args.replay_dir,
            )
            print(f"Relatório e figuras salvos em {path.parent.resolve()}.")
            return 0

        if args.command == "avaliar":
            from har.official_test import evaluate_frozen_candidates

            path, summary = evaluate_frozen_candidates(
                protocol, args.saida, args.selecao or args.saida / "selecao.json",
                hashlib.sha256(config_bytes).hexdigest(),
            )
            print(f"Teste oficial · {summary['janelas']} janelas de {len(summary['participantes'])} participantes.")
            for row in summary["resultados"]:
                print(f"{row['modelo'].upper()} · F1 macro {row['f1_macro_teste']:.4f} · MCC {row['mcc_teste']:.4f}.")
            print(f"Avaliação salva em {path.resolve()}.")
            return 0

        if args.command == "congelar":
            from har.selection import freeze_candidates

            path, selection = freeze_candidates(
                protocol, args.saida, hashlib.sha256(config_bytes).hexdigest(), args.execucao,
            )
            family = selection["modelo_demonstracao"]
            print(
                f"Seleção salva em {path.resolve()} · {selection['validacao']['janelas']} janelas "
                f"de validação · demonstração com {selection['candidatos'][family]}."
            )
            return 0

        if args.command == "treinar":
            if args.modelo == "rf":
                from har.train import train_random_forest

                if args.dispositivo == "cuda" or args.referencia_rf is not None:
                    raise HaptError("O RF usa CPU. --referencia-rf é uma opção para o treino das redes.")
                run, metrics = train_random_forest(protocol, args.saida, seed=args.semente)
            else:
                from har.train_torch import train_network

                run, metrics = train_network(
                    protocol, args.saida, args.modelo, seed=args.semente, device_name=args.dispositivo or "cuda",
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
        if args.command == "reproduzir":
            from har.replay import replay_frozen_sessions

            path, summary = replay_frozen_sessions(
                dataset, protocol, args.saida, args.selecao or args.saida / "selecao.json",
                hashlib.sha256(config_bytes).hexdigest(),
            )
            print(
                f"{summary['execucao']} · {summary['sessoes']} sessões e {summary['janelas']} janelas"
                f" · reprodução salva em {path.resolve()}."
            )
            return 0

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
    except ModuleNotFoundError as error:
        if error.name != "torch":
            raise
        parser.exit(1, "Erro: execute com uv run --locked --extra cuda ou --extra cpu.\n")
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Erro: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
