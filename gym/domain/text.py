def plural(count: int, forms: tuple[str, str, str]) -> str:
    """Russian plural: (1 подход, 2 подхода, 5 подходов)."""
    tail = count % 100
    if 11 <= tail <= 14:
        form = forms[2]
    elif count % 10 == 1:
        form = forms[0]
    elif 2 <= count % 10 <= 4:
        form = forms[1]
    else:
        form = forms[2]
    return f"{count} {form}"
