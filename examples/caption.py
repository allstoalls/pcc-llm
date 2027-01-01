"""Transcribe local speech and optionally burn subtitles into a new MP4."""

import argparse
from pathlib import Path

from pcc_llm.captions import caption


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--model", type=Path, help="folder with model.gguf and mmproj.gguf")
    parser.add_argument("--language", help="two-letter language code, otherwise detect")
    parser.add_argument("--burn", action="store_true", help="also render permanent subtitles")
    parser.add_argument("--font", type=Path, help="TrueType font for burned captions")
    args = parser.parse_args()
    for path in caption(args.input, args.model, language=args.language, burn=args.burn, font=args.font):
        if path:
            print(path)


if __name__ == "__main__":
    main()
