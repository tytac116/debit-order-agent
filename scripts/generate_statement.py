"""Generate a small fake bank statement PDF for local node testing."""

from pathlib import Path

import fitz  # type: ignore[import-untyped]


OUTPUT_PATH = Path("data/fake_statement.pdf")


# Repeated debit rows give the extraction node realistic evidence for monthly recurrence.
STATEMENT_LINES = [
    "GoTyme Bank",
    "Statement period: 2026-03-01 to 2026-05-31",
    "Account holder: Test User",
    "Account number: ****1234",
    "Universal branch code: 678910",
    "",
    "Date        Description                         Debit      Credit",
    "2026-03-01  NETFLIX.COM 12345                   199.00",
    "2026-04-01  NETFLIX.COM 12345                   199.00",
    "2026-05-01  NETFLIX.COM 12345                   199.00",
    "2026-03-03  DISCOVERY INSURE PREMIUM            850.00",
    "2026-04-03  DISCOVERY INSURE PREMIUM            850.00",
    "2026-05-03  DISCOVERY INSURE PREMIUM            850.00",
    "2026-03-07  VIRGIN ACTIVE CLUB FEES             620.00",
    "2026-04-07  VIRGIN ACTIVE CLUB FEES             620.00",
    "2026-05-07  VIRGIN ACTIVE CLUB FEES             620.00",
    "2026-05-12  PICK N PAY CONSTANTIA                442.35",
    "2026-05-18  SALARY ACME PAYROLL                             35000.00",
]


def generate_fake_statement(output_path: Path = OUTPUT_PATH) -> Path:
    """Create a deterministic PDF fixture with recurring debit-order rows."""

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Generate the fixture with PyMuPDF so parsing tests exercise the same PDF stack.
    document = fitz.open()
    page = document.new_page()
    text = "\n".join(STATEMENT_LINES)
    page.insert_text((72, 72), text, fontsize=11, fontname="courier")
    document.save(output_path)
    document.close()

    return output_path


if __name__ == "__main__":
    path = generate_fake_statement()
    print(path)
