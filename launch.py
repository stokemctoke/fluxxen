"""Start Fluxxen on your own or a rented GPU."""

import argparse
import os
import socket
from pathlib import Path

TOKEN_FILE = Path(__file__).parent / "hf_token.txt"


def check_port(host, port):
    """Stop before the slow model loading if the page couldn't open anyway."""
    with socket.socket() as sock:
        if os.name != "nt":  # on Windows this would allow a port that is in use
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
        except OSError:
            raise SystemExit(
                f"Can't use port {port}. Fluxxen may already be running: stop that copy first, "
                "as it is also using GPU memory.\n"
                f"If it's another program, choose a different port: --port {port + 1}"
            ) from None


def read_token():
    """Use the Hugging Face token in hf_token.txt, unless HF_TOKEN is already set."""
    if not os.getenv("HF_TOKEN") and TOKEN_FILE.exists():
        if token := TOKEN_FILE.read_text(encoding="utf-8-sig").strip():
            os.environ["HF_TOKEN"] = token


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--listen", action="store_true", help="let other devices on your network connect")
    parser.add_argument("--share", action="store_true", help="create a temporary public link")
    parser.add_argument(
        "--lowvram", action=argparse.BooleanOptionalAction, help="use less GPU memory, more slowly (default: automatic)"
    )
    parser.add_argument("--copy", choices=["Q8", "Q6", "Q5"], help="model copy, largest to smallest (default: automatic)")
    parser.add_argument("--open", action="store_true", help="open the page in your browser")
    parser.add_argument(
        "--password", default=os.getenv("FLUXXEN_PASSWORD"),
        help="ask for this password, with the user name fluxxen (or set FLUXXEN_PASSWORD, which keeps it out of sight)",
    )
    parser.add_argument("--models-dir", type=Path, help="folder for downloaded models (default: Hugging Face's own)")
    parser.add_argument("--dry-run", action="store_true", help="placeholder images, no GPU or downloads")
    args = parser.parse_args()

    if args.lowvram is not None:
        os.environ["FLUXXEN_LOWVRAM"] = "1" if args.lowvram else "0"
    if args.copy:
        os.environ["FLUXXEN_COPY"] = args.copy
    if args.dry_run:
        os.environ["FLUXXEN_DRY_RUN"] = "1"

    if args.models_dir:
        os.environ["HF_HUB_CACHE"] = str(args.models_dir.expanduser().resolve())
    read_token()

    host = "0.0.0.0" if args.listen else "127.0.0.1"
    check_port(host, args.port)

    from app import LAUNCH, demo  # loads the models, so the settings above must come first

    demo.launch(
        server_name=host,
        server_port=args.port,
        share=args.share,
        inbrowser=args.open,
        auth=("fluxxen", args.password) if args.password else None,
        **LAUNCH,
    )


if __name__ == "__main__":
    main()
