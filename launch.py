"""Start Fluxxen on your own or a rented GPU."""

import argparse
import os
import socket


def check_port(host, port):
    """Stop before the slow model loading if the page couldn't open anyway."""
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
        except OSError:
            raise SystemExit(
                f"Can't use port {port}. Fluxxen may already be running: stop that copy first, "
                "as it is also using GPU memory.\n"
                f"If it's another program, choose a different port: --port {port + 1}"
            ) from None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--listen", action="store_true", help="let other devices on your network connect")
    parser.add_argument("--share", action="store_true", help="create a temporary public link")
    parser.add_argument(
        "--lowvram", action=argparse.BooleanOptionalAction, help="use less GPU memory, more slowly (default: automatic)"
    )
    parser.add_argument("--copy", choices=["Q8", "Q6", "Q5"], help="model copy, largest to smallest (default: automatic)")
    parser.add_argument("--dry-run", action="store_true", help="placeholder images, no GPU or downloads")
    args = parser.parse_args()

    if args.lowvram is not None:
        os.environ["FLUXXEN_LOWVRAM"] = "1" if args.lowvram else "0"
    if args.copy:
        os.environ["FLUXXEN_COPY"] = args.copy
    if args.dry_run:
        os.environ["FLUXXEN_DRY_RUN"] = "1"

    host = "0.0.0.0" if args.listen else "127.0.0.1"
    check_port(host, args.port)

    from app import LAUNCH, demo  # loads the models, so the settings above must come first

    demo.launch(
        server_name=host,
        server_port=args.port,
        share=args.share,
        **LAUNCH,
    )


if __name__ == "__main__":
    main()
