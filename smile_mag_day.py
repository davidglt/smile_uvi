import argparse
import csv
import io
from datetime import date, datetime, timedelta
from pathlib import Path

import requests


BASE_URL = "https://emds.esac.esa.int/service"
TABLE = "smile.v_data_file_latest"


def adql_string(value):
    return "'" + value.replace("'", "''") + "'"


def main():
    parser = argparse.ArgumentParser(
        description="List daily SMILE MAG products and download a selected file."
    )
    parser.add_argument(
        "day", type=date.fromisoformat,
        help="UTC date in YYYY-MM-DD format.",
    )
    parser.add_argument(
        "--filename",
        help="Exact filename returned by the catalogue.",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("data"),
    )
    args = parser.parse_args()

    start = datetime.combine(args.day, datetime.min.time())
    end = start + timedelta(days=1)

    query = f"""
        SELECT
            filename, filepath, begin_time, end_time,
            processing_level_name, item_version, filesize
        FROM {TABLE}
        WHERE instrument_name = 'MAG'
          AND begin_time < {adql_string(end.isoformat())}
          AND end_time > {adql_string(start.isoformat())}
        ORDER BY begin_time, filename
    """

    with requests.Session() as session:
        response = session.get(
            f"{BASE_URL}/tap/sync",
            params={
                "REQUEST": "doQuery",
                "LANG": "ADQL",
                "FORMAT": "csv",
                "MAXREC": 10000,
                "QUERY": query,
            },
            timeout=(30, 180),
        )
        response.raise_for_status()

        reader = csv.DictReader(
            io.StringIO(response.text.lstrip("\ufeff"))
        )
        required = {
            "filename", "filepath", "begin_time",
            "end_time", "processing_level_name",
        }
        if not required.issubset(reader.fieldnames or []):
            raise RuntimeError(
                "Unexpected TAP response:\n" + response.text[:2000]
            )

        products = list(reader)
        if len(products) >= 10000:
            raise RuntimeError("Possible catalogue result truncation.")

        if not products:
            print("No accessible MAG products overlap this day.")
            return

        for index, product in enumerate(products, start=1):
            print(f'\n[{index}] {product["filename"]}')
            print(f'  Level: {product["processing_level_name"]}')
            print(
                f'  Coverage: {product["begin_time"]} '
                f'-> {product["end_time"]}'
            )
            print(f'  Version: {product["item_version"]}')
            print(f'  Size: {product["filesize"]} bytes')

        if not args.filename:
            print("\nTo download, run again with --filename EXACT_FILENAME")
            return

        matches = [
            product for product in products
            if product["filename"] == args.filename
        ]
        if len(matches) != 1:
            raise RuntimeError(
                "The filename must match exactly one listed product."
            )

        product = matches[0]
        filename = product["filename"]
        if (
            not filename
            or any(character in filename for character in "/\\:")
            or filename in {".", ".."}
        ):
            raise RuntimeError("Unsafe filename returned by the catalogue.")

        folder = args.output / args.day.isoformat() / "mag"
        folder.mkdir(parents=True, exist_ok=True)
        destination = folder / filename

        if destination.exists():
            raise RuntimeError(
                f"File already exists; not overwriting: {destination}"
            )

        download_query = f"""
            SELECT filepath, filename
            FROM {TABLE}
            WHERE filename = {adql_string(filename)}
              AND filepath = {adql_string(product["filepath"])}
        """

        temporary = destination.with_name(destination.name + ".part")
        downloaded = 0

        try:
            with session.get(
                f"{BASE_URL}/data",
                params={
                    "retrieval_type": "PRODUCT",
                    "QUERY": download_query,
                },
                stream=True,
                timeout=(30, 600),
            ) as download:
                download.raise_for_status()
                content_type = download.headers.get(
                    "Content-Type", ""
                ).lower()

                if any(
                    value in content_type
                    for value in ("text/html", "xml", "json")
                ):
                    raise RuntimeError(
                        "Unexpected download response:\n"
                        + download.text[:2000]
                    )

                with temporary.open("wb") as output:
                    for chunk in download.iter_content(1024 * 1024):
                        if chunk:
                            output.write(chunk)
                            downloaded += len(chunk)

            if downloaded == 0:
                raise RuntimeError("The downloaded file is empty.")

            size_text = (product.get("filesize") or "").strip()
            if size_text.isdigit() and downloaded != int(size_text):
                raise RuntimeError(
                    f"Size mismatch: expected {size_text} bytes, "
                    f"received {downloaded}."
                )

            temporary.replace(destination)

        finally:
            temporary.unlink(missing_ok=True)

        print(f"\nSaved: {destination.resolve()}")
        print(f"Downloaded bytes: {downloaded}")
        print("File structure and scientific contents have not been validated.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit("\nInterrupted.")
    except Exception as error:
        raise SystemExit(f"\nERROR: {error}")