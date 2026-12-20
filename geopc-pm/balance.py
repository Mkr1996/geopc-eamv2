"""Check a supported Iris table format. Unknown formats fail closed."""

import sys
from pathlib import Path


def check(text, account, minutes):
    lines = [line.split() for line in text.splitlines() if line.strip()]
    header = next((r for r in lines if r[0].lower() == "project"), [])
    row = next((r for r in lines if r[0] == account), [])
    if not row:
        raise ValueError("The selected CPU project is absent from iris")

    def number(v):
        return float(v.replace(",", ""))

    cols = [k.lower() for k in header]
    if (
        len(row) < 5
        or len(cols) < 5
        or cols[1] not in ("charged(user)", "used(user)")
        or cols[2] != "allocated(user)"
        or cols[3] not in ("charged", "used")
        or cols[4] != "allocated"
    ):
        raise ValueError(
            "Unrecognized iris columns. Verify the CPU project and balances before submitting."
        )
    u, ua, p, pa = map(number, row[1:5])
    if not (ua - u >= minutes / 60 and pa - p >= minutes / 60):
        raise ValueError("Insufficient confirmed CPU node hours for requested limit")
    print(
        "CPU node hours remaining (user, project)", round(ua - u, 3), round(pa - p, 3)
    )


if __name__ == "__main__":
    check(Path(sys.argv[1]).read_text(), sys.argv[2], int(sys.argv[3]))
