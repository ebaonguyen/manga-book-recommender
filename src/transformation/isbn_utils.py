def normalize_isbn(isbn):
    if not isbn:
        return None

    isbn = str(isbn).upper()
    isbn = isbn.replace("-", "").replace(" ", "")

    # Validate ISBN-10
    if len(isbn) == 10:
        digits = isbn[:9]

        if not digits.isdigit():
            return None

        if not (isbn[9].isdigit() or isbn[9] == "X"):
            return None

        values = [int(x) for x in digits]
        check = 10 if isbn[9] == "X" else int(isbn[9])

        if (sum((10 - i) * value for i, value in enumerate(values))
                + check) % 11 != 0:
            return None

        # Convert ISBN-10 to ISBN-13
        base = "978" + digits

        total = sum(
            int(digit) * (1 if i % 2 == 0 else 3)
            for i, digit in enumerate(base)
        )

        check_digit = (10 - total % 10) % 10

        return base + str(check_digit)

    # Validate ISBN-13
    if len(isbn) == 13 and isbn.isdigit():
        total = sum(
            int(digit) * (1 if i % 2 == 0 else 3)
            for i, digit in enumerate(isbn[:12])
        )

        check_digit = (10 - total % 10) % 10

        if check_digit == int(isbn[12]):
            return isbn

    return None


def normalize_isbn_list(isbns):
    normalized = set()

    for isbn in isbns or []:
        result = normalize_isbn(isbn)

        if result:
            normalized.add(result)

    return normalized