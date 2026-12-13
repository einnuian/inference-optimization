"""Use the mirrored SGLang driver with at most four resident requests."""
from .paired_panel import main


if __name__ == "__main__":
    main(slots=True)
