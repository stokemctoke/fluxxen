"""Start Fluxxen on your own or a rented GPU."""

import argparse
import os


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--listen", action="store_true", help="let other devices on your network connect")
    parser.add_argument("--share", action="store_true", help="create a temporary public link")
    parser.add_argument("--lowvram", action="store_true", help="use less GPU memory, more slowly (automatic below 28 GB)")
    parser.add_argument("--dry-run", action="store_true", help="placeholder images, no GPU or downloads")
    args = parser.parse_args()

    if args.lowvram:
        os.environ["FLUXXEN_LOWVRAM"] = "1"
    if args.dry_run:
        os.environ["FLUXXEN_DRY_RUN"] = "1"

    from app import LAUNCH, demo  # loads the models, so the settings above must come first

    demo.launch(
        server_name="0.0.0.0" if args.listen else "127.0.0.1",
        server_port=args.port,
        share=args.share,
        **LAUNCH,
    )


if __name__ == "__main__":
    main()
