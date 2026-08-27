import io
import pandas as pd


def load_dataset(uploaded_file, return_metadata=False):
    """
    Robust CSV/XLSX loader.

    CSV:
    - tries common encodings
    - tries common separators
    - optionally returns detected encoding/separator

    XLSX:
    - loads using pandas/openpyxl
    """

    filename = uploaded_file.name.lower()

    # ---------------- XLSX ----------------
    if filename.endswith(".xlsx"):
        df = pd.read_excel(uploaded_file)

        if return_metadata:
            return df, "XLSX / Unicode", "Excel workbook"

        return df

    # ---------------- CSV ----------------
    if not filename.endswith(".csv"):
        raise ValueError(
            "Unsupported file type. Please upload CSV or XLSX."
        )

    raw_bytes = uploaded_file.getvalue()

    # Order matters: try the most common encodings first.
    encodings = [
        "utf-8",
        "utf-8-sig",
        "cp1252",
        "latin1",
    ]

    separators = [
        ",",
        ";",
        "\t",
        "|",
    ]

    errors = []

    for encoding in encodings:

        for separator in separators:

            try:
                df = pd.read_csv(
                    io.BytesIO(raw_bytes),
                    encoding=encoding,
                    sep=separator,
                )

                # If comma produced only one column, it may be
                # the wrong separator. Continue testing.
                if (
                    separator == ","
                    and df.shape[1] == 1
                    and len(separators) > 1
                ):
                    continue

                if return_metadata:
                    return (
                        df,
                        encoding,
                        separator,
                    )

                return df

            except UnicodeDecodeError as e:

                errors.append(
                    f"{encoding} / {repr(separator)}: {e}"
                )

            except Exception as e:

                errors.append(
                    f"{encoding} / {repr(separator)}: {e}"
                )

    raise ValueError(
        "Could not decode or parse the CSV using "
        "common encodings and separators.\n\n"
        + "\n".join(errors[-10:])
    )