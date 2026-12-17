"""Reading the text files CONQUEST writes."""


def fortran_float(text):
    """A real number as Fortran prints it, with ``D`` or ``E`` exponents."""
    return float(text.replace('D', 'E').replace('d', 'e'))


def read_text(filepath):
    """Contents of a text file, whatever the locale and stray bytes in it."""
    with open(filepath, encoding='utf-8', errors='replace') as handle:
        return handle.read()
