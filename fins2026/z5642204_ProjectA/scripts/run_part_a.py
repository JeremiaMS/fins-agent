"""Reproduce your Part A results. Run from the project root:

    python scripts/run_part_a.py
"""
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from src import data_access  # noqa: E402


def main():
    eq = data_access.load_equity_prices()
    cr = data_access.load_crypto_prices()
    news = data_access.load_news_headlines()
    print("equities:", eq.shape, "crypto:", cr.shape, "headlines:", news.shape)
    # TODO: Station 1 - cleaning + integrity checks (missing dates, duplicates, outliers)
    # TODO: Station 2 - returns/risk features + sentiment indices
    # TODO: save your figures and tables under results/


if __name__ == "__main__":
    main()
