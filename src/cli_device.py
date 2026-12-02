"""Device details shared by the interactive diagnostics."""


def required_text(prompt: str) -> str:
    while True:
        value = input(prompt).strip()
        if value:
            return value
        print("To pole jest wymagane.")


def ask_device() -> tuple[str, str]:
    brand = required_text("Marka (np. Saeco): ")
    model = required_text("Model lub seria (wystarczy nazwa, np. Gran Aroma): ")
    return brand, model
